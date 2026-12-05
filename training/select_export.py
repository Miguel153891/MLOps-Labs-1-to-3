
import json
from pathlib import Path

import mlflow
import mlflow.pytorch
import numpy as np
import onnxruntime as ort
import torch
from mlflow import MlflowClient

from training.config import (
    MODEL_NAME,
    RANDOM_SEED,
    configure_mlflow,
)
from training.dataset import (
    get_class_names,
    get_test_loader,
    set_seed,
)


OUTPUT_DIR = Path("models")
ONNX_PATH = OUTPUT_DIR / "model.onnx"
LABELS_PATH = OUTPUT_DIR / "labels.json"
METADATA_PATH = OUTPUT_DIR / "metadata.json"


def select_best_version(client):
    versions = client.search_model_versions(
        filter_string=f"name='{MODEL_NAME}'"
    )

    candidates = []

    for version in versions:
        run = client.get_run(version.run_id)
        accuracy = run.data.metrics.get("validation_accuracy")

        if accuracy is not None:
            candidates.append((version, accuracy))

    if not candidates:
        raise RuntimeError(
            "No registered models with validation accuracy were found."
        )

    return max(candidates, key=lambda item: item[1])


def evaluate_test_set(model):
    test_loader = get_test_loader()

    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return correct / total


def export_and_validate(model):
    model.eval()
    model.to("cpu")

    # Model input is RGB image data scaled to [0, 1].
    dummy_input = torch.rand(1, 3, 224, 224)

    torch.onnx.export(
        model,
        dummy_input,
        str(ONNX_PATH),
        input_names=["input"],
        output_names=["output"],
        opset_version=18,
        external_data=False,
        dynamo=False,
    )

    session = ort.InferenceSession(
        str(ONNX_PATH),
        providers=["CPUExecutionProvider"],
    )

    input_name = session.get_inputs()[0].name

    with torch.no_grad():
        pytorch_output = model(dummy_input).numpy()

    onnx_output = session.run(
        None,
        {input_name: dummy_input.numpy()},
    )[0]

    np.testing.assert_allclose(
        pytorch_output,
        onnx_output,
        rtol=1e-3,
        atol=1e-5,
    )

    print("ONNX validation successful.")
    print("ONNX providers:", session.get_providers())


def get_run_labels(run_id):
    artifact_path = mlflow.artifacts.download_artifacts(
        run_id=run_id,
        artifact_path="labels.json",
    )

    with open(artifact_path, "r", encoding="utf-8") as file:
        labels = json.load(file)

    # Support both the new dictionary format and older logged lists.
    if isinstance(labels, dict):
        labels = labels.get("classes")

    if not isinstance(labels, list) or len(labels) != 37:
        # Recover the official class order from the dataset annotations.
        labels = get_class_names()

    if len(labels) != 37:
        raise ValueError("The selected model must have 37 class labels.")

    return labels


def main():
    configure_mlflow()
    set_seed(RANDOM_SEED)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    client = MlflowClient()

    best_version, best_accuracy = select_best_version(client)

    print("Selected version:", best_version.version)
    print("Validation accuracy:", best_accuracy)
    print("Run ID:", best_version.run_id)

    model_uri = f"runs:/{best_version.run_id}/model"

    model = mlflow.pytorch.load_model(model_uri)
    model.to("cpu")
    model.eval()

    # Do not evaluate the official test partition a second time.
    selected_run = client.get_run(best_version.run_id)
    existing_test_accuracy = selected_run.data.metrics.get(
        "test_accuracy"
    )

    if existing_test_accuracy is None:
        test_accuracy = evaluate_test_set(model)

        client.log_metric(
            best_version.run_id,
            "test_accuracy",
            test_accuracy,
        )

        print("Test accuracy:", test_accuracy)
    else:
        test_accuracy = existing_test_accuracy
        print("Previously recorded test accuracy:", test_accuracy)
        print("Official test partition was not evaluated again.")

    # Export and verify ONNX.
    export_and_validate(model)

    # Retrieve class labels associated with the selected model.
    labels = get_run_labels(best_version.run_id)

    with LABELS_PATH.open("w", encoding="utf-8") as file:
        json.dump(labels, file, indent=4)

    # Assign the champion alias to the selected registered version.
    client.set_registered_model_alias(
        MODEL_NAME,
        "champion",
        best_version.version,
    )

    metadata = {
        "registered_model": MODEL_NAME,
        "version": best_version.version,
        "run_id": best_version.run_id,
        "validation_accuracy": best_accuracy,
        "test_accuracy": test_accuracy,
        "onnx_file": ONNX_PATH.name,
        "labels_file": LABELS_PATH.name,
    }

    with METADATA_PATH.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("Export complete.")
    print("Model:", ONNX_PATH)
    print("Labels:", LABELS_PATH)
    print("Metadata:", METADATA_PATH)


if __name__ == "__main__":
    main()

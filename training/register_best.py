import numpy as np
import torch
import mlflow
import mlflow.pytorch

from mlflow.models.signature import ModelSignature
from mlflow.types import Schema, TensorSpec

from training.config import (
    EXPERIMENT_NAME,
    MODEL_NAME,
    RANDOM_SEED,
    configure_mlflow,
)
from training.train import train_model


# Best parameters from completed Optuna study
BEST_LEARNING_RATE = 0.001037386312842058
BEST_BATCH_SIZE = 16
FINAL_EPOCHS = 5

IMAGE_SIZE = 224
NUM_CLASSES = 37


def main():
    configure_mlflow()
    mlflow.set_experiment(EXPERIMENT_NAME)

    # Explicit model signature:
    # Input:  batch of RGB images, float32, shape (N, 3, 224, 224)
    # Output: batch of 37 class logits, float32, shape (N, 37)
    signature = ModelSignature(
        inputs=Schema([
            TensorSpec(
                np.dtype(np.float32),
                (-1, 3, IMAGE_SIZE, IMAGE_SIZE),
            )
        ]),
        outputs=Schema([
            TensorSpec(
                np.dtype(np.float32),
                (-1, NUM_CLASSES),
            )
        ]),
    )

    with mlflow.start_run(run_name="best-registration-recovery"):
        mlflow.log_params({
            "purpose": "Register best Optuna configuration with signature",
            "best_learning_rate": BEST_LEARNING_RATE,
            "best_batch_size": BEST_BATCH_SIZE,
            "final_training_epochs": FINAL_EPOCHS,
            "seed": RANDOM_SEED,
        })

        with mlflow.start_run(
            nested=True,
            run_name="best-configuration-signature-fixed",
        ):
            mlflow.log_params({
                "model": "MobileNetV2",
                "dataset": "Oxford-IIIT Pet",
                "learning_rate": BEST_LEARNING_RATE,
                "batch_size": BEST_BATCH_SIZE,
                "epochs": FINAL_EPOCHS,
                "seed": RANDOM_SEED,
                "optimizer": "Adam",
                "loss": "CrossEntropyLoss",
                "pretrained_weights": "IMAGENET1K_V1",
                "input_shape": "NCHW: (-1, 3, 224, 224)",
                "num_classes": NUM_CLASSES,
            })

            print("Retraining the best Optuna configuration...")

            model, history = train_model(
                learning_rate=BEST_LEARNING_RATE,
                batch_size=BEST_BATCH_SIZE,
                epochs=FINAL_EPOCHS,
                seed=RANDOM_SEED,
            )

            # Generate an example to accompany the signature.
            input_example = np.zeros(
                (1, 3, IMAGE_SIZE, IMAGE_SIZE),
                dtype=np.float32,
            )

            model.eval()
            with torch.no_grad():
                output = model(torch.from_numpy(input_example))

            if isinstance(output, (tuple, list)):
                output = output[0]

            if output.shape != (1, NUM_CLASSES):
                raise ValueError(
                    f"Unexpected model output shape: {output.shape}"
                )

            if not torch.isfinite(output).all():
                raise ValueError("Model produced non-finite output values.")

            mlflow.log_dict(
                {"epochs": history},
                "training_history.json",
            )

            print("Registering model with explicit MLflow signature...")

            result = mlflow.pytorch.log_model(
                model,
                name="model",
                signature=signature,
                input_example=input_example,
                registered_model_name=MODEL_NAME,
                serialization_format="pickle",
            )

            print("Model logged successfully.")
            print("Model URI:", result.model_uri)
            print("Registered model:", MODEL_NAME)

            if result.registered_model_version is not None:
                print(
                    "Registered version:",
                    result.registered_model_version,
                )

    print("BEST MODEL REGISTRATION SUCCESSFUL")


if __name__ == "__main__":
    main()

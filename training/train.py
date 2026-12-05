import argparse

import mlflow
import mlflow.pytorch
import optuna
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score

from training.config import EXPERIMENT_NAME, MODEL_NAME, RANDOM_SEED
from training.dataset import (
    get_class_names,
    get_dataloaders,
    set_seed,
)
from training.model import ImageClassifier


def train_model(
    learning_rate=0.001,
    batch_size=32,
    epochs=3,
    seed=RANDOM_SEED,
    trial=None,
):
    set_seed(seed)

    train_loader, validation_loader = get_dataloaders(
        batch_size=batch_size,
        seed=seed,
    )

    model = ImageClassifier(num_classes=37)
    model.to("cpu")

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        filter(lambda parameter: parameter.requires_grad, model.parameters()),
        lr=learning_rate,
    )

    history = []

    for epoch in range(epochs):
        model.train()

        train_loss = 0.0
        train_predictions = []
        train_targets = []

        for images, labels in train_loader:
            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)
            train_predictions.extend(outputs.argmax(1).tolist())
            train_targets.extend(labels.tolist())

        train_loss /= len(train_loader.dataset)
        train_accuracy = accuracy_score(
            train_targets,
            train_predictions,
        )

        model.eval()

        validation_loss = 0.0
        validation_predictions = []
        validation_targets = []

        with torch.no_grad():
            for images, labels in validation_loader:
                outputs = model(images)
                loss = criterion(outputs, labels)

                validation_loss += loss.item() * images.size(0)
                validation_predictions.extend(outputs.argmax(1).tolist())
                validation_targets.extend(labels.tolist())

        validation_loss /= len(validation_loader.dataset)
        validation_accuracy = accuracy_score(
            validation_targets,
            validation_predictions,
        )

        metrics = {
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": validation_loss,
            "validation_accuracy": validation_accuracy,
        }

        history.append(metrics)
        mlflow.log_metrics(metrics, step=epoch)

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Train accuracy: {train_accuracy:.4f} | "
            f"Validation accuracy: {validation_accuracy:.4f}"
        )

        if trial is not None:
            trial.report(validation_accuracy, epoch)

            if trial.should_prune():
                raise optuna.TrialPruned()

    mlflow.log_dict(
        {"classes": get_class_names()},
        "labels.json",
    )

    return model, history


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)

    args = parser.parse_args()

    mlflow.set_experiment(EXPERIMENT_NAME)

    run_name = (
        f"mobilenetv2_lr{args.learning_rate}_"
        f"bs{args.batch_size}_epochs{args.epochs}"
    )

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(
            {
                "model": "MobileNetV2",
                "learning_rate": args.learning_rate,
                "batch_size": args.batch_size,
                "epochs": args.epochs,
                "seed": args.seed,
                "dataset": "Oxford-IIIT Pet",
                "num_classes": 37,
                "optimizer": "Adam",
                "loss": "CrossEntropyLoss",
                "pretrained_weights": "IMAGENET1K_V1",
            }
        )

        model, history = train_model(
            learning_rate=args.learning_rate,
            batch_size=args.batch_size,
            epochs=args.epochs,
            seed=args.seed,
        )

        mlflow.pytorch.log_model(
            model,
            artifact_path="model",
            registered_model_name=MODEL_NAME,
            serialization_format="pickle",
        )

        mlflow.log_dict(
            {"epochs": history},
            "training_history.json",
        )


if __name__ == "__main__":
    main()

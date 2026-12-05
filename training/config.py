
import os

RANDOM_SEED = int(os.getenv("RANDOM_SEED", "42"))
MODEL_NAME = os.getenv("MODEL_NAME", "pet-classifier")
EXPERIMENT_NAME = os.getenv(
    "MLFLOW_EXPERIMENT_NAME",
    "pet-classifier",
)

TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "sqlite:///mlflow.db",
)

REGISTRY_URI = os.getenv(
    "MLFLOW_REGISTRY_URI",
    TRACKING_URI,
)


def configure_mlflow():
    import mlflow

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_registry_uri(REGISTRY_URI)

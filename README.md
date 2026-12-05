# MLOps Lab 3 — Pet Image Classification

![CI/CD](https://github.com/Miguel153891/MLOps-Labs-1-to-3/actions/workflows/CICD.yml/badge.svg)

An end-to-end MLOps pipeline for multi-class pet image classification using transfer learning, experiment tracking, hyperparameter optimization, model registration, ONNX inference, containerization, and cloud deployment.

This project builds on the previous laboratory implementations and introduces a reproducible machine-learning lifecycle, from model training and experiment management to production inference and automated deployment.

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Technology Stack](#technology-stack)
- [Dataset](#dataset)
- [Model Training](#model-training)
- [Experiment Tracking and Model Registry](#experiment-tracking-and-model-registry)
- [Hyperparameter Optimization](#hyperparameter-optimization)
- [Model Selection and ONNX Export](#model-selection-and-onnx-export)
- [Production Inference](#production-inference)
- [Live Deployments](#live-deployments)
- [Running Locally](#running-locally)
- [Docker](#docker)
- [CI/CD Pipeline](#cicd-pipeline)
- [GitHub Actions Secrets](#github-actions-secrets)
- [Testing and Code Quality](#testing-and-code-quality)
- [Project Structure](#project-structure)
- [Reproducibility and Configuration](#reproducibility-and-configuration)

---

## Overview

Lab 3 implements a complete machine-learning workflow for classifying images of cats and dogs belonging to the Oxford-IIIT Pet dataset.

The application uses a pretrained MobileNetV2 network and transfer learning to adapt an existing image-classification architecture to the target dataset.

The project covers the following stages:

1. Dataset preparation and preprocessing.
2. Transfer-learning model development.
3. Hyperparameter optimization using Optuna.
4. Experiment tracking with remote MLflow.
5. Model registration in Databricks Unity Catalog.
6. Model selection based on validation performance.
7. Evaluation on the official test partition.
8. ONNX model export and numerical parity verification.
9. Production inference using ONNX Runtime.
10. FastAPI and Gradio deployment using Modal.
11. Automated testing, Docker publishing, and deployment through GitHub Actions.

The training environment is separated from the production inference environment. PyTorch, MLflow, and Optuna are used during training, while the deployed API uses the exported ONNX model and ONNX Runtime.

---

## Architecture

The project separates model development, experiment management, production inference, and the user interface.

```text
                    MODEL DEVELOPMENT
                            |
                            v
                 Oxford-IIIT Pet Dataset
                            |
                            v
                   Dataset Preparation
                            |
                            v
                    MobileNetV2
                   Transfer Learning
                            |
                            v
                    Optuna Search
                   TPE + MedianPruner
                            |
                            v
                    MLflow Tracking
                   (Databricks Remote)
                            |
                            v
                  Unity Catalog Registry
                            |
                            v
                  Best Model Selection
                            |
                            v
                   Official Test Set
                            |
                            v
                    ONNX Export
                   Opset 18 / CPU
                            |
                            v
                  ONNX Runtime Model
                            |
                            v
                   FastAPI Backend
                       (Modal)
                            ^
                            |
                       HTTP API
                            |
                            v
                    Gradio Frontend
                       (Modal)


                       CI/CD
                         |
                         v
                  GitHub Actions
                         |
              +----------+----------+
              |          |          |
              v          v          v
            Tests      Docker    Deployment
                       Hub        to Modal
```

### Main components

| Component | Responsibility |
|---|---|
| `training/` | Dataset preparation, model training, optimization, registration, and export |
| `models/` | Exported ONNX model, class labels, and model metadata |
| `mylib/` | Image preprocessing and ONNX inference logic |
| `api/` | FastAPI application and prediction endpoints |
| `gui/` | Gradio frontend |
| `modal_app_lab3.py` | Modal deployment configuration for the API |
| `gui_app_lab3.py` | Modal deployment configuration for the GUI |
| `.github/workflows/CICD.yml` | Automated validation, Docker publishing, and deployment |

---

## Technology Stack

| Area | Technologies |
|---|---|
| Language | Python 3.13 |
| Dependency management | uv |
| Deep learning | PyTorch, Torchvision |
| Architecture | MobileNetV2 |
| Dataset | Oxford-IIIT Pet |
| Hyperparameter optimization | Optuna |
| Experiment tracking | MLflow |
| Model registry | Databricks Unity Catalog |
| Model interchange | ONNX |
| Production inference | ONNX Runtime |
| Backend | FastAPI, Uvicorn |
| Frontend | Gradio |
| Image processing | Pillow |
| Containerization | Docker |
| Cloud deployment | Modal |
| CI/CD | GitHub Actions |
| Testing | Pytest, pytest-cov |
| Formatting | Black |
| Static analysis | Pylint |

---

## Dataset

The project uses the **Oxford-IIIT Pet Dataset**, containing images from 37 pet breeds.

The classification task uses the dataset's breed categories as prediction labels.

Dataset preparation is implemented in:

- `training/dataset.py`
- `training/config.py`

The preparation pipeline handles:

- Dataset acquisition and organization.
- Training, validation, and official test partitions.
- Image transformations and normalization.
- Reproducible partitioning and random seeding.
- Data loading using PyTorch DataLoaders.

The official test partition is kept separate from model training and hyperparameter selection.

Training data and temporary experiment artifacts are excluded from Git using `.gitignore`.

---

## Model Training

The model is based on **MobileNetV2**, initialized with pretrained weights and adapted using transfer learning.

The training implementation is located in:

- `training/model.py`
- `training/train.py`
- `training/config.py`

### Training procedure

1. Load the pretrained MobileNetV2 architecture.
2. Adapt its classification head to the 37 target classes.
3. Configure the optimizer and training hyperparameters.
4. Train using the prepared training partition.
5. Evaluate model performance on the validation partition.
6. Track metrics and artifacts with MLflow.

The random seed is configured to support reproducibility.

The final selected configuration was retrained before model registration.

### Final model results

| Metric | Result |
|---|---:|
| Validation accuracy | **89.27%** |
| Official test accuracy | **88.25%** |

The official test metric is obtained after selecting the model using validation performance.

---

## Experiment Tracking and Model Registry

Experiments are tracked remotely using **MLflow integrated with Databricks**.

The tracking and registry configuration uses:

- Remote MLflow tracking.
- Databricks Unity Catalog model registry.
- MLflow runs for training experiments.
- Nested runs for Optuna trials.
- Logged parameters, metrics, and artifacts.
- Registered model versions.

### Registered model

| Field | Value |
|---|---|
| Registered model | `workspace.pet_classifier.pet_classifier` |
| Model version | `1` |
| Status | READY |
| Run ID | `2fd115dd84104022b7c710807bea967d` |
| Validation accuracy | `89.27%` |
| Test accuracy | `88.25%` |

**MLflow experiment:**

[Open the Databricks MLflow experiment](https://dbc-c050a4c9-bcf3.cloud.databricks.com/ml/experiments/1927120164750486)

The registered model is managed in Unity Catalog, while the exported production artifacts are stored in the repository under `models/`.

---

## Hyperparameter Optimization

Hyperparameter optimization is implemented using **Optuna**.

The optimization process uses:

- TPE sampler for parameter selection.
- A fixed random seed of `42`.
- MedianPruner for early termination of underperforming trials.
- Nested MLflow runs for trial tracking.
- Validation accuracy as the optimization objective.

### Search space

| Hyperparameter | Description |
|---|---|
| Learning rate | Controls the optimizer's update magnitude |
| Batch size | Controls the number of samples processed per batch |

### Optimization results

Five trials were attempted:

| Trial | Result |
|---|---|
| Trial 0 | Completed — 88.86% validation accuracy |
| Trial 1 | Completed — 80.30% validation accuracy |
| Trial 2 | **Best trial — 88.99% validation accuracy** |
| Trial 3 | Pruned |
| Trial 4 | Pruned |

### Best configuration

| Parameter | Value |
|---|---:|
| Learning rate | `0.001037386312842058` |
| Batch size | `16` |
| Validation accuracy | `88.99%` |

The best configuration was used for the final training run, which achieved 89.27% validation accuracy.

---

## Model Selection and ONNX Export

The model selection and export pipeline is implemented in:

- `training/select_export.py`
- `training/register_best.py`

The selection process identifies the best registered model version using validation performance associated with its MLflow run.

The selected model is evaluated on the official test partition and exported to ONNX.

### ONNX export configuration

| Setting | Value |
|---|---|
| Format | ONNX |
| Opset | 18 |
| External data | Disabled |
| Execution provider | `CPUExecutionProvider` |

### Export verification

The exported model is checked against the original PyTorch model.

The verification process compares predictions from both implementations using numerical tolerance checks.

The export was successfully verified, confirming that the ONNX model preserves the original model's inference behavior.

### Production artifacts

The following artifacts are committed to the repository:

```text
models/
├── model.onnx
├── labels.json
└── metadata.json
```

- `model.onnx`: exported inference model.
- `labels.json`: mapping between output indices and class names.
- `metadata.json`: registered model information, version, run ID, and evaluation metrics.

---

## Production Inference

Production inference is implemented using **ONNX Runtime** rather than PyTorch.

This reduces the production dependency footprint and avoids requiring the training framework in the deployed API container.

The inference implementation is located in:

`mylib/image_classifier.py`

### Inference pipeline

1. Receive an uploaded image.
2. Decode and preprocess the image.
3. Resize and normalize it according to the model's input requirements.
4. Execute inference using ONNX Runtime.
5. Map the output index to the corresponding class label.
6. Return the predicted class and confidence.

The ONNX Runtime session is initialized once per API process using the FastAPI lifespan mechanism.

CPU execution is configured through ONNX Runtime session options.

### API endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API homepage |
| GET | `/health` | Health and model information |
| POST | `/predict` | Predict the uploaded image class |
| GET | `/docs` | Interactive API documentation |

---

## Live Deployments

The Lab3 backend and frontend are deployed independently using Modal.

### Gradio frontend

https://miguel153891--mlops-image-classifier-gui-lab3-ui.us-east.modal.run

### FastAPI backend

https://miguel153891--mlops-image-classifier-api-lab3-fastapi-app.us-east.modal.run

### Backend API documentation

https://miguel153891--mlops-image-classifier-api-lab3-fastapi-app.us-east.modal.run/docs

### Docker Hub

[View the image-classifier-api repository](https://hub.docker.com/r/miguel153891/image-classifier-api)

---

## Running Locally

### Requirements

- Python 3.13
- uv
- Git

### Clone the repository

```bash
git clone https://github.com/Miguel153891/MLOps-Labs-1-to-3.git
cd MLOps-Labs-1-to-3
```

### Install dependencies

```bash
make install
```

The production dependencies are installed separately from the training dependencies.

To install the training dependencies:

```bash
uv sync --locked --group train
```

### Run the API

```bash
make run-api
```

The API will be available at:

http://localhost:8000

Interactive documentation:

http://localhost:8000/docs

### Run the GUI

In another terminal:

```bash
API_URL=http://localhost:8000 uv run python gui/app.py
```

The Gradio interface will be available at:

http://localhost:7860

The GUI communicates with the API through its `/predict` endpoint.

---

## Docker

The backend is packaged using a multi-stage Docker build.

The production image includes:

- FastAPI application.
- ONNX Runtime.
- Image preprocessing dependencies.
- ONNX model.
- Class labels.
- Model metadata.

Training-only dependencies such as PyTorch, MLflow, and Optuna are excluded from the production image.

### Build the image

```bash
docker build -t image-classifier-api:lab3 .
```

### Run the container

```bash
docker run -p 8000:8000 image-classifier-api:lab3
```

### Verify the API

```bash
curl http://localhost:8000/health
```

Interactive API documentation:

http://localhost:8000/docs

---

## CI/CD Pipeline

![CI/CD](https://github.com/Miguel153891/MLOps-Labs-1-to-3/actions/workflows/CICD.yml/badge.svg)

The project uses **GitHub Actions** to automate code validation, testing, Docker image publishing, and cloud deployment.

The active workflow is:

`.github/workflows/CICD.yml`

### Pipeline triggers

The workflow runs on:

- Pushes to `main`.
- Pull requests targeting `main`.
- Manual execution through GitHub Actions.

Docker publishing and Modal deployments are restricted to pushes to `main` and manual executions on `main`. Pull requests run validation and Docker smoke testing without publishing or deploying.

### Pipeline stages

| Job | Description |
|---|---|
| `build` | Installs dependencies, checks formatting, runs Pylint, and executes tests with coverage. |
| `docker` | Builds the production Docker image and verifies that the API starts and responds to `/health`. |
| `deploy-backend` | Publishes the Docker image and deploys the Lab3 FastAPI backend to Modal. |
| `deploy-gui` | Deploys the Lab3 Gradio frontend to Modal using the configured backend URL. |

### Docker image publishing

Images are published to Docker Hub with two tags:

- `lab3-latest`
- `lab3-<commit-sha>`

The backend deployment uses the commit-specific image tag. This ensures that the deployed API uses the image built for that exact Git commit rather than relying on a mutable `latest` tag.

### Deployment sequence

```text
GitHub Push to main
        |
        v
 Build and Test
        |
        v
 Docker Build
        |
        v
 API Smoke Test
        |
        v
 Docker Hub Push
        |
        v
 Deploy FastAPI on Modal
        |
        v
 Deploy Gradio on Modal
```

---

## GitHub Actions Secrets

The following repository secrets are required:

| Secret | Purpose |
|---|---|
| `DOCKERHUB_USERNAME` | Docker Hub username |
| `DOCKERHUB_TOKEN` | Docker Hub authentication token |
| `MODAL_TOKEN_ID` | Modal authentication |
| `MODAL_TOKEN_SECRET` | Modal authentication |
| `BACKEND_API_URL_LAB3` | Public URL of the Lab3 FastAPI backend |

Secrets are configured in the GitHub repository settings and are never committed to source control.

The historical Lab2 workflow uses its separate `BACKEND_API_URL` secret.

---

## Testing and Code Quality

The project includes automated tests for the inference logic, API endpoints, and application components.

The test suite uses:

- Pytest.
- pytest-cov.
- HTTPX for API testing.
- Black for formatting.
- Pylint for static analysis.

### Run the complete validation pipeline

```bash
make all
```

### Run individual checks

Format code:

```bash
make format
```

Check formatting:

```bash
make format-check
```

Run static analysis:

```bash
make lint
```

Run tests and coverage:

```bash
make test
```

The CI pipeline executes these checks automatically before building and deploying the application.

---

## Project Structure

```text
MLOps-Labs-1-to-3/
│
├── .github/
│   └── workflows/
│       └── CICD.yml
│
├── api/
│   ├── __init__.py
│   └── api.py
│
├── cli/
│   ├── __init__.py
│   └── cli.py
│
├── gui/
│   ├── __init__.py
│   ├── app.py
│   └── requirements.txt
│
├── models/
│   ├── model.onnx
│   ├── labels.json
│   └── metadata.json
│
├── mylib/
│   ├── __init__.py
│   └── image_classifier.py
│
├── templates/
│   └── home.html
│
├── tests/
│   ├── test_api.py
│   ├── test_cli.py
│   └── test_logic.py
│
├── training/
│   ├── config.py
│   ├── dataset.py
│   ├── model.py
│   ├── optimize.py
│   ├── register_best.py
│   ├── select_export.py
│   └── train.py
│
├── .env.example
├── .gitignore
├── Dockerfile
├── Makefile
├── modal_app.py
├── modal_app_lab3.py
├── gui_app.py
├── gui_app_lab3.py
├── pyproject.toml
├── README.md
└── uv.lock
```

---

## Reproducibility and Configuration

The project uses `uv` for dependency management and includes `uv.lock` to keep dependency resolution reproducible.

Training and MLflow configuration are supplied through environment variables.

A `.env.example` template documents the expected configuration.

The actual `.env` file contains local configuration and credentials and is excluded from Git.

Important configuration variables include:

- `MLFLOW_TRACKING_URI`
- `MLFLOW_REGISTRY_URI`
- `MLFLOW_EXPERIMENT_NAME`
- `MODEL_NAME`
- `RANDOM_SEED`
- `DATABRICKS_HOST`
- `DATABRICKS_CONFIG_PROFILE`

Training datasets, local MLflow files, temporary outputs, credentials, and Python environments are excluded through `.gitignore`.

The exported ONNX model, labels, and metadata are committed because they are required to reproduce production inference and build the deployment container.

---

**Lab 3 deliverable:** A reproducible machine-learning workflow with remote experiment tracking, hyperparameter optimization, registered model management, verified ONNX export, production API inference, a web frontend, and automated cloud deployment.

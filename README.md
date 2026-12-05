## Lab 3 — Pet Image Classification with MLOps

### Architecture

Lab3 extends the previous image-classification application with a transfer-learning training pipeline and remote model management.

- **Training:** MobileNetV2 transfer learning using the Oxford-IIIT Pet dataset.
- **Experiment tracking:** MLflow with a remote Databricks tracking server.
- **Hyperparameter optimization:** Optuna with a seeded TPE sampler and MedianPruner.
- **Model registry:** Databricks Unity Catalog.
- **Model export:** ONNX, opset 18.
- **Inference:** ONNX Runtime using CPU execution.
- **Backend:** FastAPI deployed on Modal.
- **Frontend:** Gradio GUI deployed on Modal.
- **Containerization:** Docker.

### Registered model

Registered model: `workspace.pet_classifier.pet_classifier`

Selected version: `1`

- Validation accuracy: **89.27%**
- Official test accuracy: **88.25%**
- ONNX export verified against the original model.

The model, labels and metadata are included in the repository under `models/`.

### Optuna optimization

The experiment used a seeded TPE sampler and MedianPruner.

The search space included:
- Learning rate
- Batch size

Best trial: **Trial 2**

- Learning rate: `0.001037386312842058`
- Batch size: `16`
- Trial validation accuracy: approximately **88.99%**

Five trials were attempted: three completed and two were pruned. The best configuration was used for final training and model registration.

### Deployments

**Lab3 API**

https://miguel153891--mlops-image-classifier-api-lab3-fastapi-app.us-east.modal.run

**Lab3 API documentation**

https://miguel153891--mlops-image-classifier-api-lab3-fastapi-app.us-east.modal.run/docs

**Lab3 GUI**

https://miguel153891--mlops-image-classifier-gui-lab3-ui.us-east.modal.run

### CI/CD

The active GitHub Actions workflow is `.github/workflows/CICD.yml`.

It:
1. Installs dependencies.
2. Checks formatting.
3. Runs Pylint.
4. Runs automated tests and coverage.
5. Builds the Docker image.
6. Starts the container and checks the API health endpoint.
7. Pushes the image to Docker Hub.
8. Deploys the Lab3 API to Modal.
9. Deploys the Lab3 GUI to Modal.

Deployments run on pushes to `main`, not on pull requests.

The Lab2 workflow is preserved in the historical Lab2 commit/tag.

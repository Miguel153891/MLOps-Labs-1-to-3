# MLOps Labs 1–3

![CICD](https://github.com/Miguel153891/MLOps-Labs-1-to-3/actions/workflows/CICD.yml/badge.svg)

Image classification application developed as part of the MLOps laboratory assignments.

## Lab 1 — Random Image Classification

### Features

- Random image classification using predefined classes.
- Image preprocessing and resizing with Pillow.
- Command-line interface built with Click.
- REST API built with FastAPI.
- Automated tests using Pytest.
- Code formatting with Black.
- Static analysis with Pylint.
- Continuous Integration with GitHub Actions.

### Requirements

- Python 3.13
- uv

### Installation

Clone the repository and install dependencies:

```bash
git clone https://github.com/Miguel153891/MLOps-Labs-1-to-3.git
cd MLOps-Labs-1-to-3
make install
```

### Command-Line Interface

Display available commands:

```bash
uv run python -m cli.cli --help
```

Predict an image:

```bash
uv run python -m cli.cli predict path/to/image.jpg
```

Resize an image:

```bash
uv run python -m cli.cli resize path/to/image.jpg \
    --width 224 \
    --height 224 \
    --output resized.jpg
```

Replace `path/to/image.jpg` with the path to an actual image.

### REST API

Start the API:

```bash
make run-api
```

Interactive API documentation:

http://localhost:8000/docs

Available endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Homepage |
| GET | `/health` | Health check |
| POST | `/predict` | Predict image class |
| POST | `/resize` | Resize uploaded image |

---

## Lab 2 — Docker, Gradio and CI/CD

Lab 2 extends the application with a web-based frontend, containerization, cloud deployment, and an automated CI/CD pipeline.

### Features

- Gradio frontend for uploading and classifying images.
- FastAPI backend serving predictions through HTTP endpoints.
- Communication between the frontend and backend using HTTP requests.
- Docker multi-stage build for the backend.
- Docker image published to Docker Hub.
- Backend and frontend deployed on Modal.
- Automated CI/CD pipeline using GitHub Actions.
- Automatic deployment after successful pushes to the `main` branch.

### Architecture

The application consists of three main components:

1. **Frontend:** Gradio application that allows users to upload images and view predictions.
2. **Backend:** FastAPI application that receives images and returns classification predictions.
3. **CI/CD:** GitHub Actions builds, tests, publishes and deploys the application.

The frontend communicates with the backend through its `/predict` HTTP endpoint.

### Live Deployments

**Gradio frontend:**

https://miguel153891--mlops-image-classifier-gui-ui.us-east.modal.run/

**FastAPI backend:**

https://miguel153891--mlops-image-classifier-api-fastapi-app.us-east.modal.run/

**Backend API documentation:**

https://miguel153891--mlops-image-classifier-api-fastapi-app.us-east.modal.run/docs

**Docker Hub image:**

https://hub.docker.com/r/miguel153891/image-classifier-api

### Running the GUI Locally

Install the GUI dependencies:

```bash
uv pip install -r gui/requirements.txt
```

Start the backend separately:

```bash
make run-api
```

In another terminal, start the Gradio frontend:

```bash
API_URL=http://localhost:8000 uv run python gui/app.py
```

The GUI will be available at:

http://localhost:7860

### Docker

Build the backend Docker image:

```bash
docker build -t image-classifier-api .
```

Run the container:

```bash
docker run -p 8000:8000 image-classifier-api
```

Check that the API is running:

```bash
curl http://localhost:8000/health
```

Expected response:

```json
{"status":"ok"}
```

### CI/CD Pipeline

The project uses GitHub Actions to automate testing, Docker image publishing and Modal deployments.

The workflow is defined in:

`.github/workflows/CICD.yml`

The pipeline contains four jobs:

| Job | Description |
|---|---|
| `build` | Installs dependencies and runs formatting checks, linting and tests. |
| `docker` | Builds the Docker image, smoke-tests the API and pushes the image to Docker Hub. |
| `deploy-backend` | Deploys the FastAPI backend to Modal using the Docker image built for the current commit. |
| `deploy-gui` | Deploys the Gradio frontend to Modal using the configured backend URL. |

The pipeline runs on pushes and pull requests targeting `main`.

Deployments are performed automatically on successful pushes to `main`.

Docker images are published with two tags:

- `latest`
- The Git commit SHA

This allows each backend deployment to use the Docker image associated with the specific commit.

### GitHub Actions Secrets

The following repository secrets are required for automated deployments:

| Secret | Purpose |
|---|---|
| `DOCKERHUB_USERNAME` | Docker Hub username |
| `DOCKERHUB_TOKEN` | Docker Hub authentication token |
| `MODAL_TOKEN_ID` | Modal authentication |
| `MODAL_TOKEN_SECRET` | Modal authentication |
| `BACKEND_API_URL` | Public URL of the deployed FastAPI backend |

These values are configured in the repository's GitHub Actions secrets and are not stored directly in the source code.

---

## Testing and Code Quality

Run the complete CI pipeline locally:

```bash
make all
```

Individual commands:

```bash
make format
make format-check
make lint
make test
```

The test suite includes unit tests for the classification logic, CLI commands, and API endpoints.

---

## Project Structure

```text
.
├── .github/
│   └── workflows/
│       └── CICD.yml
├── api/
│   ├── __init__.py
│   └── api.py
├── cli/
│   ├── __init__.py
│   └── cli.py
├── gui/
│   ├── __init__.py
│   ├── app.py
│   └── requirements.txt
├── mylib/
│   ├── __init__.py
│   └── image_classifier.py
├── templates/
│   └── home.html
├── tests/
│   ├── test_api.py
│   ├── test_cli.py
│   └── test_logic.py
├── Dockerfile
├── gui_app.py
├── modal_app.py
├── Makefile
├── pyproject.toml
├── README.md
└── uv.lock
```

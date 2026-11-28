
"""
Hosting of the image-classification backend on Modal.

Modal runs the Docker image published to Docker Hub by the CI/CD pipeline
and serves the FastAPI application as a public web endpoint.
"""

import os
import sys

import modal

# The CI/CD pipeline sets DOCKER_IMAGE to the image tag of the current commit.
# The default image is used when deploying manually.
DOCKER_IMAGE = os.environ.get(
    "DOCKER_IMAGE",
    "docker.io/miguel153891/image-classifier-api:latest",
)

image = modal.Image.from_registry(DOCKER_IMAGE)

# Name of the Modal application.
app = modal.App("mlops-image-classifier-api")


# Expose the FastAPI application as a web endpoint.
@app.function(image=image)
@modal.asgi_app()
def fastapi_app():
    """Return the FastAPI application included in the Docker image."""

    # The application source code is included in the Docker image.
    sys.path.insert(0, "/app")

    from api.api import app as web_app

    return web_app

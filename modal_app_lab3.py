
import os
import sys

import modal

DOCKER_IMAGE = os.environ.get(
    "DOCKER_IMAGE",
    "docker.io/miguel153891/image-classifier-api:lab3-fix1",
)

image = modal.Image.from_registry(DOCKER_IMAGE)

app = modal.App("mlops-image-classifier-api-lab3")


@app.function(image=image)
@modal.asgi_app()
def fastapi_app():
    sys.path.insert(0, "/app")

    from api.api import app as web_app

    return web_app

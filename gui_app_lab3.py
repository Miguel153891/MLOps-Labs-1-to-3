
import os
import sys

import modal

app = modal.App("mlops-image-classifier-gui-lab3")

image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install_from_requirements("gui/requirements.txt")
    .add_local_dir("gui", remote_path="/root/gui")
)

backend_url = os.environ.get("BACKEND_API_URL_LAB3", "").strip().rstrip("/")

backend = modal.Secret.from_dict(
    {
        "API_URL": backend_url,
    }
)


@app.function(
    image=image,
    max_containers=1,
    startup_timeout=300,
    scaledown_window=300,
    secrets=[backend],
)
@modal.asgi_app()
def ui():
    import gradio as gr
    from fastapi import FastAPI

    sys.path.insert(0, "/root")

    from gui.app import demo

    web_app = FastAPI()

    @web_app.get("/health")
    async def health():
        return {
            "status": "ok",
            "service": "gradio",
            "lab": 3,
        }

    return gr.mount_gradio_app(web_app, demo, path="/")

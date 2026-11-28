
import os
import modal

app = modal.App("mlops-image-classifier-gui")

# Build the frontend image.
image = (
    modal.Image.debian_slim(python_version="3.13")
    .pip_install_from_requirements("gui/requirements.txt")
    .add_local_dir("gui", remote_path="/root/gui")
)

# Pass the backend URL to the GUI container.
backend = modal.Secret.from_dict({
    "API_URL": os.environ.get("BACKEND_API_URL", ""),
})


@app.function(
    image=image,
    max_containers=1,
    startup_timeout=300,
    scaledown_window=300,
    secrets=[backend],
)
@modal.asgi_app()
def ui():
    import sys
    from fastapi import FastAPI
    import gradio as gr

    print("Starting GUI application...", flush=True)

    # Import the existing Gradio interface.
    sys.path.insert(0, "/root")
    from gui.app import demo

    print("Gradio interface imported successfully.", flush=True)

    # Create the FastAPI application.
    web_app = FastAPI()

    # Diagnostic endpoint: confirms the Modal container is responding.
    @web_app.get("/health")
    async def health():
        return {"status": "ok", "service": "gradio"}

    # Mount Gradio at the root URL.
    web_app = gr.mount_gradio_app(
        web_app,
        demo,
        path="/",
    )

    print("Gradio mounted successfully.", flush=True)

    return web_app


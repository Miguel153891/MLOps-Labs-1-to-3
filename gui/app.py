
import os
import io

import gradio as gr
import requests
from PIL import Image

# Backend URL is configured through an environment variable.
# Locally, it defaults to the FastAPI server on port 8000.
API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")


def predict_image(image):
    """
    Send the uploaded image to the FastAPI backend
    and return the predicted class label.
    """

    # Make sure the user uploaded an image.
    if image is None:
        return "Please upload an image first."

    try:
        # Convert the NumPy image received from Gradio into PNG bytes.
        image_bytes = io.BytesIO()
        Image.fromarray(image).save(image_bytes, format="PNG")
        image_bytes.seek(0)

        # Send the image to the backend using HTTP.
        # The field name 'file' must match the FastAPI endpoint.
        response = requests.post(
            f"{API_URL}/predict",
            files={"file": ("image.png", image_bytes, "image/png")},
            timeout=90,
        )

        # Raise an exception if the backend returns an HTTP error.
        response.raise_for_status()

        # Extract and display only the predicted class.
        result = response.json()
        return str(result["prediction"])

    except requests.exceptions.RequestException as error:
        return f"Backend request failed: {error}"

    except Exception as error:
        return f"Error processing image: {error}"


# Build the Gradio interface.
with gr.Blocks(title="Image Classifier") as demo:
    gr.Markdown("# Image Classifier")
    gr.Markdown("Upload an image to receive a prediction from the API.")

    image_input = gr.Image(
        label="Upload an image",
        type="numpy",
    )

    predict_button = gr.Button("Classify image")

    prediction_output = gr.Textbox(
        label="Predicted class",
        interactive=False,
    )

    predict_button.click(
        fn=predict_image,
        inputs=image_input,
        outputs=prediction_output,
    )


# Start the Gradio server.
if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "7860")),
    )

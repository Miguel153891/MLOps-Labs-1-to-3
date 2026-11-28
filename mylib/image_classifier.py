import random

from PIL import Image

CLASSES = ["cat", "dog", "bird", "car", "airplane"]


def predict_image(
    image: Image.Image,
) -> (
    str
):  # Pillow provides the Image module, and Image.Image represents the actual image object.
    """Predict the class of an image randomly."""
    if not isinstance(image, Image.Image):
        raise TypeError("Input must be a PIL Image.")

    return random.choice(CLASSES)


def resize_image(
    image: Image.Image,
    width: int,
    height: int,
) -> Image.Image:
    """Resize an image to the specified dimensions."""
    if not isinstance(image, Image.Image):
        raise TypeError("Input must be a PIL Image.")

    if width <= 0 or height <= 0:
        raise ValueError("Width and height must be positive.")

    return image.resize((width, height))


def preprocess_image(image: Image.Image) -> Image.Image:
    """Convert an image to RGB format."""
    if not isinstance(image, Image.Image):
        raise TypeError("Input must be a PIL Image.")

    return image.convert("RGB")

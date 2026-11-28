import pytest
from PIL import Image

from mylib.image_classifier import (  # We import the classes and the logic functions
    CLASSES,
    predict_image,
    preprocess_image,
    resize_image,
)


@pytest.fixture
def sample_image():
    """Create a sample RGB image for testing."""
    return Image.new("RGB", (500, 300))


def test_predict_image(sample_image):
    """Test that prediction returns a valid class."""
    prediction = predict_image(sample_image)

    assert prediction in CLASSES


def test_predict_image_invalid_input():
    """Test prediction with invalid input."""
    with pytest.raises(TypeError):
        predict_image("not an image")


def test_resize_image(sample_image):
    """Test image resizing."""
    resized = resize_image(sample_image, 100, 100)

    assert resized.size == (100, 100)


def test_resize_image_invalid_dimensions(sample_image):
    """Test resizing with invalid dimensions."""
    with pytest.raises(ValueError):
        resize_image(sample_image, 0, 100)

    with pytest.raises(ValueError):
        resize_image(sample_image, 100, -1)


def test_resize_image_invalid_input():
    """Test resizing with invalid input."""
    with pytest.raises(TypeError):
        resize_image("not an image", 100, 100)


def test_preprocess_image(sample_image):
    """Test RGB preprocessing."""
    processed = preprocess_image(sample_image)

    assert processed.mode == "RGB"


def test_preprocess_image_grayscale():
    """Test conversion from grayscale to RGB."""
    image = Image.new("L", (100, 100))

    processed = preprocess_image(image)

    assert processed.mode == "RGB"


def test_preprocess_image_invalid_input():
    """Test preprocessing with invalid input."""
    with pytest.raises(TypeError):
        preprocess_image("not an image")

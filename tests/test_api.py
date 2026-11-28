from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.api import app
from mylib.image_classifier import CLASSES


@pytest.fixture
def client():
    """Create a FastAPI test client."""
    return TestClient(app)


@pytest.fixture
def sample_image():
    """Create an in-memory JPEG image."""
    image = Image.new("RGB", (500, 300), "red")
    buffer = BytesIO()
    image.save(buffer, format="JPEG")
    buffer.seek(0)
    return buffer


def test_home(client):
    """Test the homepage."""
    response = client.get("/")

    assert response.status_code == 200
    assert "Image Classification API" in response.text


def test_health(client):
    """Test the health endpoint."""
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict(client, sample_image):
    """Test successful image prediction."""
    response = client.post(
        "/predict",
        files={"file": ("test.jpg", sample_image, "image/jpeg")},
    )

    assert response.status_code == 200
    assert response.json()["prediction"] in CLASSES


def test_predict_invalid_image(client):
    """Test prediction with an invalid image."""
    response = client.post(
        "/predict",
        files={"file": ("invalid.jpg", b"not an image", "image/jpeg")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid image file."


def test_predict_missing_file(client):
    """Test prediction without an uploaded image."""
    response = client.post("/predict")

    assert response.status_code == 422


def test_resize(client, sample_image):
    """Test successful image resizing."""
    response = client.post(
        "/resize",
        files={"file": ("test.jpg", sample_image, "image/jpeg")},
        data={
            "width": "224",
            "height": "224",
        },
    )

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"

    resized = Image.open(BytesIO(response.content))
    assert resized.size == (224, 224)


def test_resize_invalid_image(client):
    """Test resizing an invalid image."""
    response = client.post(
        "/resize",
        files={"file": ("invalid.jpg", b"not an image", "image/jpeg")},
        data={
            "width": "224",
            "height": "224",
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid image file."


def test_resize_invalid_dimensions(client, sample_image):
    """Test resizing with non-positive dimensions."""
    response = client.post(
        "/resize",
        files={"file": ("test.jpg", sample_image, "image/jpeg")},
        data={
            "width": "0",
            "height": "224",
        },
    )

    assert response.status_code == 400


def test_resize_missing_parameters(client, sample_image):
    """Test resizing without required form parameters."""
    response = client.post(
        "/resize",
        files={"file": ("test.jpg", sample_image, "image/jpeg")},
    )

    assert response.status_code == 422


def test_resize_non_numeric_dimensions(client, sample_image):
    """Test resizing with non-numeric dimensions."""
    response = client.post(
        "/resize",
        files={"file": ("test.jpg", sample_image, "image/jpeg")},
        data={
            "width": "abc",
            "height": "224",
        },
    )

    assert response.status_code == 422

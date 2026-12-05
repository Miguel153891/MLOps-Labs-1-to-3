import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
IMAGE_SIZE = 224

with (MODEL_DIR / "labels.json").open(encoding="utf-8") as labels_file:
    CLASSES = json.load(labels_file)


class OnnxImageClassifier:
    def __init__(
        self,
        model_path=MODEL_DIR / "model.onnx",
        labels_path=MODEL_DIR / "labels.json",
        metadata_path=MODEL_DIR / "metadata.json",
    ):
        model_path = Path(model_path)
        labels_path = Path(labels_path)
        metadata_path = Path(metadata_path)

        for path in (model_path, labels_path, metadata_path):
            if not path.is_file():
                raise FileNotFoundError(f"Required model artifact not found: {path}")

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2

        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

        with labels_path.open("r", encoding="utf-8") as file:
            self.labels = json.load(file)

        with metadata_path.open("r", encoding="utf-8") as file:
            self.metadata = json.load(file)

        if len(self.labels) != 37:
            raise ValueError("Expected exactly 37 class labels.")

    @staticmethod
    def preprocess(image):
        if not isinstance(image, Image.Image):
            raise TypeError("Input must be a PIL Image.")

        image = image.convert("RGB")
        image = image.resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.BILINEAR,
        )

        array = np.asarray(image, dtype=np.float32) / 255.0
        array = np.transpose(array, (2, 0, 1))
        array = np.expand_dims(array, axis=0)

        return np.ascontiguousarray(array, dtype=np.float32)

    def predict(self, image):
        input_array = self.preprocess(image)
        outputs = self.session.run(
            None,
            {self.input_name: input_array},
        )

        predicted_index = int(np.argmax(outputs[0][0]))
        return self.labels[predicted_index]

    def health(self):
        return {
            "status": "ok",
            "model": self.metadata,
            "providers": self.session.get_providers(),
        }


@lru_cache(maxsize=1)
def _default_classifier():
    """Load one shared ONNX classifier for CLI predictions."""
    return OnnxImageClassifier()


def predict_image(image):
    """Predict an image using the default ONNX model."""
    return _default_classifier().predict(image)


def resize_image(image, width, height):
    if not isinstance(image, Image.Image):
        raise TypeError("Input must be a PIL Image.")

    if width <= 0 or height <= 0:
        raise ValueError("Width and height must be positive.")

    return image.resize((width, height))


def preprocess_image(image):
    if not isinstance(image, Image.Image):
        raise TypeError("Input must be a PIL Image.")

    return image.convert("RGB")

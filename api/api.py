from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path

from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
)
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
from PIL import Image, UnidentifiedImageError

from mylib.image_classifier import (
    OnnxImageClassifier,
    preprocess_image,
    resize_image,
)

BASE_DIR = Path(__file__).resolve().parent.parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


@asynccontextmanager
async def lifespan(application: FastAPI):
    # Load the ONNX model once when this API process starts.
    application.state.classifier = OnnxImageClassifier()

    yield

    # Release the session when the application shuts down.
    application.state.classifier = None


app = FastAPI(
    title="Image Classification API",
    lifespan=lifespan,
)


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Display the API homepage."""
    return templates.TemplateResponse(
        request=request,
        name="home.html",
    )


@app.get("/health")
async def health(request: Request):
    """Check API status and the loaded model."""
    return request.app.state.classifier.health()


@app.post("/predict")
async def predict(
    request: Request,
    file: UploadFile = File(...),
):
    """Predict the class of an uploaded image."""
    try:
        contents = await file.read()

        with Image.open(BytesIO(contents)) as image:
            image = preprocess_image(image)

            prediction = await run_in_threadpool(
                request.app.state.classifier.predict,
                image.copy(),
            )

        return {"prediction": prediction}

    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="Invalid image file.",
        ) from None


@app.post("/resize")
async def resize(
    file: UploadFile = File(...),
    width: int = Form(...),
    height: int = Form(...),
):
    """Resize an uploaded image."""
    if width <= 0 or height <= 0:
        raise HTTPException(
            status_code=400,
            detail="Width and height must be positive.",
        )

    try:
        contents = await file.read()

        with Image.open(BytesIO(contents)) as image:
            image = preprocess_image(image)
            resized = resize_image(image, width, height)

            output = BytesIO()
            resized.save(output, format="JPEG")
            output.seek(0)

        return StreamingResponse(
            output,
            media_type="image/jpeg",
        )

    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="Invalid image file.",
        ) from None


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api.api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )

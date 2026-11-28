import click
from PIL import Image, UnidentifiedImageError

from mylib.image_classifier import (
    predict_image,
    resize_image,
    preprocess_image,
)


@click.group()
def cli():
    """Image classification command-line interface."""
    # pass


@cli.command()
@click.argument("image_path", type=click.Path(exists=True))
def predict(image_path):
    """Predict the class of an image."""
    try:
        with Image.open(image_path) as image:
            image = preprocess_image(image)
            prediction = predict_image(image)

        click.echo(f"Predicted class: {prediction}")

    except (UnidentifiedImageError, OSError):
        raise click.ClickException("Invalid image file.") from None


@cli.command()
@click.argument("image_path", type=click.Path(exists=True))
@click.option("--width", required=True, type=click.IntRange(min=1))
@click.option("--height", required=True, type=click.IntRange(min=1))
@click.option("--output", default="resized.jpg", show_default=True)
def resize(image_path, width, height, output):
    """Resize an image to the specified dimensions."""
    try:
        with Image.open(image_path) as image:
            image = preprocess_image(image)
            resized = resize_image(image, width, height)
            resized.save(output)

        click.echo(f"Image resized successfully: {output}")

    except (UnidentifiedImageError, OSError):
        raise click.ClickException("Invalid image file.") from None


if __name__ == "__main__":
    cli()

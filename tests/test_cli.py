import pytest
from click.testing import CliRunner
from PIL import Image

from cli.cli import cli


@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture
def sample_image(tmp_path):
    """Create a temporary test image."""
    image_path = tmp_path / "test.jpg"
    Image.new("RGB", (500, 300), "red").save(image_path)
    return image_path


def test_cli_help(runner):
    result = runner.invoke(cli, ["--help"])

    assert result.exit_code == 0
    assert "predict" in result.output
    assert "resize" in result.output


def test_predict_command(runner, sample_image):
    result = runner.invoke(cli, ["predict", str(sample_image)])

    assert result.exit_code == 0
    assert "Predicted class:" in result.output


def test_predict_invalid_image(runner, tmp_path):
    invalid_image = tmp_path / "invalid.jpg"
    invalid_image.write_text("not an image")

    result = runner.invoke(cli, ["predict", str(invalid_image)])

    assert result.exit_code == 1
    assert "Invalid image file." in result.output


def test_predict_missing_image(runner):
    result = runner.invoke(cli, ["predict", "nonexistent.jpg"])

    assert result.exit_code != 0


def test_resize_command(runner, sample_image, tmp_path):
    output_path = tmp_path / "resized.jpg"

    result = runner.invoke(
        cli,
        [
            "resize",
            str(sample_image),
            "--width",
            "224",
            "--height",
            "224",
            "--output",
            str(output_path),
        ],
    )

    assert result.exit_code == 0
    assert output_path.exists()

    with Image.open(output_path) as image:
        assert image.size == (224, 224)


def test_resize_invalid_dimensions(runner, sample_image):
    result = runner.invoke(
        cli,
        ["resize", str(sample_image), "--width", "0", "--height", "224"],
    )

    assert result.exit_code != 0


def test_resize_missing_image(runner):
    result = runner.invoke(
        cli,
        ["resize", "nonexistent.jpg", "--width", "224", "--height", "224"],
    )

    assert result.exit_code != 0

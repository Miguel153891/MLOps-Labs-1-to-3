
# MLOps Labs 1–3

![CICD](https://github.com/Miguel153891/MLOps-Labs-1-to-3/actions/workflows/CICD.yml/badge.svg)

Image classification application developed as part of the MLOps laboratory assignments.

## Lab 1 — Random Image Classification

### Features

- Random image classification using predefined classes.
- Image preprocessing and resizing with Pillow.
- Command-line interface built with Click.
- REST API built with FastAPI.
- Automated tests using Pytest.
- Code formatting with Black.
- Static analysis with Pylint.
- Continuous Integration with GitHub Actions.

### Requirements

- Python 3.13
- uv

### Installation

Clone the repository and install dependencies:

```bash
git clone https://github.com/Miguel153891/MLOps-Labs-1-to-3.git
cd MLOps-Labs-1-to-3
make install
```

### Command-Line Interface

Display available commands:

```bash
uv run python -m cli.cli --help
```

Predict an image:

```bash
uv run python -m cli.cli predict path/to/image.jpg
```

Resize an image:

```bash
uv run python -m cli.cli resize path/to/image.jpg \
    --width 224 \
    --height 224 \
    --output resized.jpg
```

Replace `path/to/image.jpg` with the path to an actual image.

### REST API

Start the API:

```bash
make run-api
```

Interactive API documentation:

http://localhost:8000/docs

Available endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Homepage |
| GET | `/health` | Health check |
| POST | `/predict` | Predict image class |
| POST | `/resize` | Resize uploaded image |

### Testing and Code Quality

Run the complete CI pipeline locally:

```bash
make all
```

Individual commands:

```bash
make format
make format-check
make lint
make test
```

The test suite includes unit tests for the classification logic, CLI commands, and API endpoints.

### Project Structure

```text
.
├── .github/
│   └── workflows/
│       └── CI.yml
├── api/
│   ├── __init__.py
│   └── api.py
├── cli/
│   ├── __init__.py
│   └── cli.py
├── mylib/
│   ├── __init__.py
│   └── image_classifier.py
├── templates/
│   └── home.html
├── tests/
│   ├── test_api.py
│   ├── test_cli.py
│   └── test_logic.py
├── .python-version
├── Makefile
├── pyproject.toml
└── uv.lock
```

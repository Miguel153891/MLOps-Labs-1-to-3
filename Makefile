# Use Bash for consistent command execution
SHELL := /bin/bash

# Add the local uv installation directory to PATH
PATH := $(HOME)/.local/bin:$(PATH)

# API port (can be overridden, e.g. make run-api PORT=9000)
PORT ?= 8000

# Source directories checked by Black and Pylint
SRC := mylib api cli

# Declare targets that are commands, not files
.PHONY: install format format-check lint test run-api refactor all

# Install uv if necessary, then install project dependencies.
# --locked ensures uv.lock is consistent with pyproject.toml.
install:
	@if ! command -v uv &> /dev/null; then \
		curl -LsSf https://astral.sh/uv/install.sh | sh; \
	fi
	uv sync --locked

# Format source code and tests locally
format:
	uv run black $(SRC) tests

# Check formatting without modifying files (used in CI)
format-check:
	uv run black --check --diff $(SRC) tests

# Run Pylint on the source directories.
# Disable convention and refactoring messages to focus on code issues.
lint:
	uv run pylint --recursive=y --disable=R,C $(SRC)

# Run the test suite and generate coverage reports
test:
	uv run pytest tests -vv --cov=mylib --cov=api --cov=cli \
		--cov-report=term-missing

# Start the FastAPI application locally
run-api:
	uv run uvicorn api.api:app --reload --host 0.0.0.0 --port $(PORT)

# Format the code and then run the linter
refactor: format lint

# Execute the complete CI sequence
# Install -> formatting check -> lint -> tests
all: install format-check lint test

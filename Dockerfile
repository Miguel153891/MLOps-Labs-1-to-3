
# ============================================================================
# STAGE 1: BUILDER
# ============================================================================
# This stage installs the exact runtime dependencies specified in uv.lock.
# We use a separate builder stage so that build tools do not end up in the
# final production image.
# ============================================================================

FROM python:3.13-slim AS builder

# Compile Python bytecode during installation to improve startup performance.
# UV_LINK_MODE=copy avoids hard-link issues when copying installed packages
# from the builder stage into the runtime stage.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

# Install uv, our Python package and project manager.
RUN pip install --no-cache-dir uv

# All following commands will execute inside /app.
WORKDIR /app

# Copy only dependency metadata first.
# Docker can cache this layer if pyproject.toml and uv.lock haven't changed.
COPY pyproject.toml uv.lock ./

# Export the exact locked dependencies.
# --frozen: use uv.lock without modifying or updating it.
# --no-dev: exclude development dependencies (pytest, black, pylint, etc.).
# --no-emit-project: do not include the local project itself.
# --no-hashes: omit package hashes from the exported requirements file.
#
# Then install those dependencies into /install.
# This directory will be copied into the final image.
RUN uv export --frozen --no-dev --no-emit-project --no-hashes -o requirements.txt \
    && uv pip install --system --no-cache --prefix /install -r requirements.txt


# ============================================================================
# STAGE 2: RUNTIME
# ============================================================================
# This is the final image. It contains only the Python runtime, the installed
# dependencies, and the application files needed to serve the API.
# ============================================================================

FROM python:3.13-slim AS runtime

# Prevent Python from writing .pyc files at runtime.
# PYTHONUNBUFFERED makes application logs appear immediately.
# PORT is configurable by the deployment platform; locally it defaults to 8000.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

WORKDIR /app

# Copy the installed runtime dependencies from the builder stage.
# They are installed into the system Python environment, which is important
# because Modal uses the system Python when adding its own layers.
COPY --from=builder /install /usr/local

# Copy only the application code required by the API.
COPY api ./api
COPY mylib ./mylib
COPY templates ./templates

# Document that the application listens on port 8000 by default.
EXPOSE 8000

# Docker periodically checks whether the API is healthy.
# We use Python's urllib instead of curl because the slim image does not
# include curl by default.
#
# The check requests /health. If the endpoint fails, Docker marks the
# container as unhealthy.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://localhost:%s/health' % os.environ.get('PORT', '8000'), timeout=4)" || exit 1

# Start the FastAPI application using Uvicorn.
# exec ensures Uvicorn receives container signals correctly.
# ${PORT} allows deployment platforms to choose their own port.
#
# Modal imports the FastAPI application directly through modal_app.py,
# so this CMD is mainly used for local Docker runs and CI smoke tests.
CMD ["sh", "-c", "exec uvicorn api.api:app --host 0.0.0.0 --port ${PORT}"]

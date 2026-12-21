# Lightweight production image: ONNX Runtime + FastAPI + SQLAlchemy, NO PyTorch.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    MODEL_DIR=/app/artifacts/exported \
    DATABASE_URL=sqlite+aiosqlite:///./artifacts/coverslip.db \
    PORT=8000

WORKDIR /app

# Install uv from the official binary image (pinned tag for reproducibility).
COPY --from=ghcr.io/astral-sh/uv:0.13.15 /uv /usr/local/bin/uv

# 1) Install only base (serving) dependencies first for optimal Docker layer caching.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

# 2) Install the project itself (editable=false) without touching dependencies.
COPY src ./src
RUN uv sync --frozen --no-dev

# 3) Pre-download public ONNX weights into the runtime layer so container startup is instant.
#    --allow-missing keeps offline builds working when weights are mounted at runtime.
COPY models_manifest.json ./
COPY scripts/download_models.py ./scripts/download_models.py
RUN python scripts/download_models.py \
        --manifest models_manifest.json --output-dir /app/artifacts/exported \
        --allow-missing

# 4) Static web UI + bundled sample microscopy images.
COPY web ./web
COPY assets ./assets

# Run as non-root user.
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/artifacts \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8000\")}/healthz', timeout=3)"

# Shell form expands Railway's injected $PORT at runtime.
CMD ["sh", "-c", ".venv/bin/uvicorn coverslip.api.app:app --host 0.0.0.0 --port ${PORT:-8000}"]

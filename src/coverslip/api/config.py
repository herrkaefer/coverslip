"""Environment-driven configuration for the async FastAPI inference service."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def _env_list(name: str, default: list[str]) -> list[str]:
    raw = os.environ.get(name)
    if not raw:
        return default
    return [item.strip() for item in raw.split(",") if item.strip()]


@dataclass
class Settings:
    """Runtime settings (12-factor style, overridable by environment variables)."""

    model_dir: Path = field(
        default_factory=lambda: Path(os.environ.get("MODEL_DIR", "artifacts/exported"))
    )
    database_url: str | None = field(default_factory=lambda: os.environ.get("DATABASE_URL"))
    inference_workers: int = field(
        default_factory=lambda: max(1, _env_int("INFERENCE_WORKERS", 2))
    )
    max_upload_mb: float = field(default_factory=lambda: _env_float("MAX_UPLOAD_MB", 10.0))
    cors_origins: list[str] = field(default_factory=lambda: _env_list("CORS_ORIGINS", ["*"]))
    samples_dir: Path = field(
        default_factory=lambda: Path(os.environ.get("SAMPLES_DIR", "assets/samples"))
    )
    web_dir: Path = field(default_factory=lambda: Path(os.environ.get("WEB_DIR", "web")))
    ort_threads: int = field(default_factory=lambda: max(1, _env_int("ORT_THREADS", 2)))
    port: int = field(default_factory=lambda: _env_int("PORT", 8000))
    auto_discover_models: bool = True

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings for production startup; tests can construct Settings directly."""
    return Settings()

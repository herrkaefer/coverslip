"""FastAPI application factory with lifespan-managed registry, DB, and thread pool.

Key async-serving concept:
    `plugin.predict()` is synchronous and CPU-bound. Calling it directly inside `async def`
    would freeze the event loop and block `/healthz` during inference. Instead we offload it
    to a bounded `ThreadPoolExecutor`, so the loop keeps serving probes and other clients.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from coverslip import __version__
from coverslip.api.config import Settings, get_settings
from coverslip.api.routes import router
from coverslip.apps.cell_seg.plugin import CellSegPlugin
from coverslip.core.registry import ModelRegistry
from coverslip.db.session import (
    create_engine_and_sessionmaker,
    init_db,
)

logger = logging.getLogger("coverslip.api")


def register_models_from_dir(registry: ModelRegistry, settings: Settings) -> None:
    """Discover ONNX (production) and PyTorch (local debug) model files in MODEL_DIR."""
    model_dir = settings.model_dir
    if not model_dir.is_dir():
        logger.warning("MODEL_DIR does not exist: %s", model_dir)
        return

    for onnx_path in sorted(model_dir.glob("*.onnx")):
        try:
            plugin = CellSegPlugin(
                onnx_path,
                runtime="onnxruntime",
                threads=settings.ort_threads,
            )
            registry.register(plugin, overwrite=False)
        except ValueError:
            # Duplicate model_id (e.g. re-scan) is safe to skip.
            continue

    # Local development convenience: allow `.pt` files alongside ONNX exports.
    for pt_path in sorted(model_dir.glob("*.pt")):
        try:
            plugin = CellSegPlugin(pt_path, runtime="pytorch", threads=settings.ort_threads)
            registry.register(plugin, overwrite=False)
        except ValueError:
            continue


def create_app(
    settings: Settings | None = None,
    registry: ModelRegistry | None = None,
) -> FastAPI:
    """Create the FastAPI app; tests may inject custom settings and registry."""
    app_settings = settings or get_settings()
    model_registry = registry or ModelRegistry()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Startup: DB schema + bounded inference executor + discover & load model plugins.
        engine, sessionmaker = create_engine_and_sessionmaker(app_settings.database_url)
        await init_db(engine)

        executor = ThreadPoolExecutor(
            max_workers=app_settings.inference_workers,
            thread_name_prefix="coverslip-infer",
        )
        app.state.settings = app_settings
        app.state.engine = engine
        app.state.db_sessionmaker = sessionmaker
        app.state.executor = executor
        app.state.registry = model_registry

        if app_settings.auto_discover_models:
            register_models_from_dir(model_registry, app_settings)
        try:
            model_registry.load_all()
        except Exception:
            # Do not crash the whole service if one optional model fails to load; /readyz
            # reflects readiness based on all registered plugins.
            logger.exception("One or more model plugins failed to load")

        try:
            yield
        finally:
            executor.shutdown(wait=True, cancel_futures=False)
            await engine.dispose()

    app = FastAPI(
        title="Coverslip",
        version=__version__,
        description=(
            "Pluggable deep-learning training and async web serving workbench for "
            "biomedical image analysis."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=app_settings.cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)

    web_dir: Path = app_settings.web_dir
    if (web_dir / "index.html").is_file():
        app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")

        @app.get("/", include_in_schema=False)
        async def index() -> FileResponse:
            return FileResponse(web_dir / "index.html")
    else:
        logger.warning("Web UI not found at %s; serving API only.", web_dir)

    return app


# Uvicorn entrypoint: `uvicorn coverslip.api.app:app`
app = create_app()

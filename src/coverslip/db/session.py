"""Async database engine/session setup compatible with SQLite and PostgreSQL.

Environment variable `DATABASE_URL`:
- Default: `sqlite+aiosqlite:///./artifacts/coverslip.db` (zero-config Railway demo)
- Railway/Heroku style `postgresql://...` is automatically rewritten to `postgresql+psycopg://`
  so SQLAlchemy uses the async psycopg3 driver.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from pathlib import Path

from fastapi import Request
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from coverslip.db.models import Base

DEFAULT_DATABASE_URL = "sqlite+aiosqlite:///./artifacts/coverslip.db"


def normalize_database_url(url: str) -> str:
    """Normalize common database URL forms into a SQLAlchemy async URL."""
    if url.startswith("postgres://"):
        return "postgresql+psycopg://" + url[len("postgres://") :]
    if url.startswith("postgresql://"):
        return "postgresql+psycopg://" + url[len("postgresql://") :]
    if url.startswith("sqlite://") and "+aiosqlite" not in url:
        return "sqlite+aiosqlite://" + url[len("sqlite://") :]
    return url


def _ensure_sqlite_parent_dir(url: str) -> None:
    """Create the local directory for file-backed SQLite URLs before opening the DB."""
    if not url.startswith("sqlite"):
        return
    # Example URL: sqlite+aiosqlite:///./artifacts/coverslip.db
    path_part = url.split("///", 1)[-1]
    if path_part and path_part != ":memory:":
        Path(path_part).expanduser().parent.mkdir(parents=True, exist_ok=True)


def create_engine_and_sessionmaker(
    database_url: str | None = None,
    *,
    echo: bool = False,
) -> tuple[AsyncEngine, async_sessionmaker[AsyncSession]]:
    """Create the async engine and session factory from env/config."""
    raw_url = database_url or os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL)
    url = normalize_database_url(raw_url)
    _ensure_sqlite_parent_dir(url)

    engine_kwargs: dict[str, object] = {"echo": echo, "pool_pre_ping": True}
    if url.startswith("sqlite"):
        # aiosqlite connections are single-threaded; disable pooling checks unnecessary here.
        engine_kwargs["connect_args"] = {}
    engine = create_async_engine(url, **engine_kwargs)
    sessionmaker = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)
    return engine, sessionmaker


async def init_db(engine: AsyncEngine) -> None:
    """Create all tables if they do not exist (fast path for local/demo deployments)."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def get_db_session(request: Request) -> AsyncIterator[AsyncSession]:
    """FastAPI dependency yielding a request-scoped AsyncSession from app.state."""
    session_factory: async_sessionmaker[AsyncSession] = request.app.state.db_sessionmaker
    async with session_factory() as session:
        yield session

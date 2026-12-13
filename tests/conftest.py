"""Fixtures.

Two connections matter here and they are deliberately different:

- `owner_engine` is the migration/ingest role. It owns the tables and is
  therefore exempt from row-level security, so it is used to put test data in.
- `app_session` is what the API uses: a non-owner role with RLS enforced. Every
  permission assertion goes through it.

A test that proved anything through the owner connection would prove nothing.
"""

from __future__ import annotations

import os
import re
import subprocess
from collections.abc import AsyncIterator
from urllib.parse import unquote, urlsplit, urlunsplit

import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from policypilot.config import PROJECT_ROOT, settings

MIGRATED = {"done": False}


def _with_database(url: str, name: str) -> str:
    parts = urlsplit(url)
    return urlunsplit(parts._replace(path=f"/{name}"))


def database_url_for_tests(url: str) -> str:
    """Never the application database: these tests truncate tables."""
    name = unquote(urlsplit(url).path.lstrip("/")) or "policypilot"
    test_name = os.environ.get("TEST_DATABASE_NAME") or f"{name}_test"
    if test_name == name:
        raise ValueError("Test database must differ from the application database")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,62}", test_name):
        raise ValueError("Test database name must be a safe PostgreSQL identifier")
    return _with_database(url, test_name)


def _async_owner_url() -> str:
    """The owner role, over asyncpg, pointed at the test database."""
    sync = database_url_for_tests(settings.sync_database_url)
    return sync.replace("postgresql://", "postgresql+asyncpg://")


def _app_url() -> str:
    return database_url_for_tests(settings.database_url)


async def _ensure_database(url: str) -> None:
    admin = create_async_engine(
        _with_database(url.replace("postgresql://", "postgresql+asyncpg://"), "postgres"),
        isolation_level="AUTOCOMMIT",
    )
    name = urlsplit(url).path.lstrip("/")
    try:
        async with admin.connect() as conn:
            exists = await conn.scalar(
                text("select 1 from pg_database where datname = :name"), {"name": name}
            )
            if not exists:
                await conn.execute(text(f'create database "{name}"'))
    finally:
        await admin.dispose()


def _migrate(sync_url: str) -> None:
    """Run alembic against the test database, once per session."""
    env = {**os.environ, "SYNC_DATABASE_URL": sync_url}
    subprocess.run(
        ["uv", "run", "alembic", "upgrade", "head"],
        cwd=PROJECT_ROOT,
        env=env,
        check=True,
        capture_output=True,
    )


@pytest_asyncio.fixture
async def owner_engine() -> AsyncIterator[AsyncEngine]:
    sync_url = database_url_for_tests(settings.sync_database_url)
    try:
        await _ensure_database(sync_url)
        if not MIGRATED["done"]:
            _migrate(sync_url)
            MIGRATED["done"] = True
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"no PostgreSQL with pgvector for tests: {exc}")

    engine = create_async_engine(_async_owner_url())
    async with engine.begin() as conn:
        await conn.execute(text("truncate documents, chunks restart identity cascade"))
    yield engine
    await engine.dispose()


@pytest_asyncio.fixture
async def owner_session(owner_engine) -> AsyncIterator[AsyncSession]:
    async with async_sessionmaker(owner_engine, expire_on_commit=False)() as session:
        yield session


@pytest_asyncio.fixture
async def app_engine(owner_engine) -> AsyncIterator[AsyncEngine]:
    """The non-owner role the API uses. RLS applies to it."""
    engine = create_async_engine(_app_url())
    yield engine
    await engine.dispose()

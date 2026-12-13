"""Connections, and the one place `app.groups` is ever set.

Every read runs inside `group_scope`, which opens a transaction and issues
`SET LOCAL app.groups = ...`. `SET LOCAL` is scoped to the transaction, so when
it commits or rolls back the setting is gone. That matters because connections
are pooled: a plain `SET` would leave one user's groups on the connection for
whoever borrows it next, which is a permission leak that would never show up in
a single-user test.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from policypilot.config import settings

_engine: AsyncEngine | None = None
_sessionmaker: async_sessionmaker[AsyncSession] | None = None


def get_engine() -> AsyncEngine:
    global _engine
    if _engine is None:
        _engine = create_async_engine(settings.database_url, pool_pre_ping=True)
    return _engine


def get_sessionmaker() -> async_sessionmaker[AsyncSession]:
    global _sessionmaker
    if _sessionmaker is None:
        _sessionmaker = async_sessionmaker(get_engine(), expire_on_commit=False)
    return _sessionmaker


async def dispose_engine() -> None:
    global _engine, _sessionmaker
    if _engine is not None:
        await _engine.dispose()
    _engine = None
    _sessionmaker = None


def normalise_groups(groups: Sequence[str]) -> list[str]:
    """Lowercase, trimmed, de-duplicated, order preserved.

    A group containing a comma would split into two inside the session
    variable, so that is refused rather than quietly mangled.
    """
    seen: set[str] = set()
    out: list[str] = []
    for group in groups:
        cleaned = group.strip().lower()
        if not cleaned:
            continue
        if "," in cleaned:
            raise ValueError(f"a group name cannot contain a comma: {group!r}")
        if cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return out


async def apply_groups(session: AsyncSession, groups: Sequence[str]) -> list[str]:
    """Set the caller's groups for this transaction only."""
    cleaned = normalise_groups(groups)
    # A bind parameter cannot be used in SET LOCAL, so the value is passed
    # through set_config(), which takes one and is therefore injection-safe.
    await session.execute(
        text("SELECT set_config('app.groups', :groups, true)"),
        {"groups": ",".join(cleaned)},
    )
    return cleaned


@asynccontextmanager
async def group_scope(groups: Sequence[str]) -> AsyncIterator[AsyncSession]:
    """A read-only session that can see exactly what these groups may read."""
    async with get_sessionmaker()() as session:
        async with session.begin():
            await apply_groups(session, groups)
            yield session

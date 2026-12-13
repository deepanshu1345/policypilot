"""Request identity, and the session its groups are set on.

Demo authentication, deliberately and visibly: a header naming a user in
`data/config/users.yaml`. There is no password and no token, and the README
says so. What is being demonstrated here is not authentication, it is that
authorisation holds *after* identity is established — the part that a bearer
token would not make any more correct.

The groups are applied to the session before the route body runs, inside the
same transaction the queries use, so a route physically cannot query before the
policy is in force.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends, Header, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from policypilot.config import settings
from policypilot.db.session import apply_groups, get_sessionmaker
from policypilot.ingest.acl import load_users


def _users() -> dict[str, list[str]]:
    # Read per request rather than cached at import: the demo corpus is edited
    # while the server runs, and a stale user table is a confusing failure.
    return load_users(settings.users_path)


async def current_groups(x_user: Annotated[str | None, Header()] = None) -> list[str]:
    """The groups of the user named by `X-User`.

    An unknown user is refused rather than treated as anonymous. Silently
    falling back to `all` would be the kind of default that reads as working
    and quietly widens access.
    """
    if not x_user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="X-User header is required. This is demo authentication.",
        )

    users = _users()
    groups = users.get(x_user.strip().lower())
    if groups is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"unknown user {x_user!r}",
        )
    return groups


async def scoped_session(
    groups: Annotated[list[str], Depends(current_groups)],
) -> AsyncIterator[AsyncSession]:
    """A session with this request's groups already applied."""
    async with get_sessionmaker()() as session:
        await apply_groups(session, groups)
        yield session


Groups = Annotated[list[str], Depends(current_groups)]
Session = Annotated[AsyncSession, Depends(scoped_session)]


def get_answerer():
    """The configured answerer, as a dependency so it can be overridden.

    A route that calls `build_answerer()` itself can only be tested by setting
    an environment variable, which makes the test depend on the ambient
    configuration of whatever machine runs it.
    """
    from policypilot.answer.generate import build_answerer

    return build_answerer()


Answerer = Annotated[object, Depends(get_answerer)]

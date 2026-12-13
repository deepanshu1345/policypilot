"""The application."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from policypilot.api import routes_ask, routes_search, routes_ui
from policypilot.db.session import dispose_engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    await dispose_engine()


def create_app() -> FastAPI:
    app = FastAPI(
        title="PolicyPilot",
        description=(
            "Ask questions about internal policy. Answers cite the documents they "
            "come from, and retrieval is filtered by the asker's groups in the "
            "database itself. Authentication is a demo header, not real auth."
        ),
        lifespan=lifespan,
    )
    app.include_router(routes_search.router)
    app.include_router(routes_ask.router)
    app.include_router(routes_ui.router)

    @app.get("/healthz", tags=["meta"])
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()

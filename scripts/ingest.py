"""Ingest the corpus into the database.

    uv run python scripts/ingest.py
    uv run python scripts/ingest.py --docs data/docs --acl data/config/acl.yaml

Runs as the owner role: ingestion writes, and row-level security deliberately
leaves the application role read-only.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path

from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from policypilot.config import settings  # noqa: E402
from policypilot.ingest.acl import load_acl  # noqa: E402
from policypilot.ingest.pipeline import ingest_path  # noqa: E402


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", type=Path, default=Path("data/docs"))
    parser.add_argument("--acl", type=Path, default=Path("data/config/acl.yaml"))
    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "re-ingest every document even if its checksum is unchanged. Needed "
            "after a change to the chunker, the embedder or the tsvector, since "
            "those change the output for input that has not moved."
        ),
    )
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(message)s",
    )

    engine = create_async_engine(settings.owner_async_database_url, echo=False)
    sessionmaker = async_sessionmaker(engine, expire_on_commit=False)
    try:
        async with sessionmaker() as session:
            report = await ingest_path(session, args.docs, acl=load_acl(args.acl), force=args.force)
    finally:
        await engine.dispose()

    print(report.summary())
    for failure in report.failures:
        print(f"  failed: {failure}", file=sys.stderr)
    return 1 if report.failures else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

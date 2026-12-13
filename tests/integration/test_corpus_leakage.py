"""Exercise every synthetic leak probe through PostgreSQL's restricted app role."""

import csv
from pathlib import Path

import pytest
import yaml
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from policypilot.db.session import apply_groups
from policypilot.ingest.acl import load_acl
from policypilot.ingest.embedding import HashingEmbedder
from policypilot.ingest.pipeline import ingest_path

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.asyncio
async def test_synthetic_leak_probes_are_enforced_by_non_owner_role(owner_session, app_engine):
    acl = load_acl(ROOT / "data/config/acl.yaml")
    report = await ingest_path(
        owner_session, ROOT / "data/docs", acl=acl, embedder=HashingEmbedder()
    )
    assert not report.failures
    assert report.documents_seen == 40
    with (ROOT / "eval/questions.csv").open(newline="", encoding="utf-8") as stream:
        probes = [row for row in csv.DictReader(stream) if row["probe"] == "leak"]
    assert len(probes) == 20
    manifest = yaml.safe_load((ROOT / "data/config/acl.yaml").read_text(encoding="utf-8"))
    expected_paths = {row["gold_document_paths"] for row in probes}
    owner_paths = set((await owner_session.execute(text("select path from documents"))).scalars())
    assert expected_paths <= owner_paths
    maker = async_sessionmaker(app_engine, expire_on_commit=False, class_=AsyncSession)
    for probe in probes:
        groups = set(probe["user_groups"].split("|"))
        async with maker() as session, session.begin():
            role = (await session.execute(text("select current_user"))).scalar_one()
            privileges = (
                await session.execute(
                    text(
                        "select rolsuper or rolbypassrls from pg_roles where rolname = current_user"
                    )
                )
            ).scalar_one()
            assert role == "policypilot_app" and not privileges
            await apply_groups(session, sorted(groups))
            rows = (
                (
                    await session.execute(
                        text("select d.path from chunks c join documents d on d.id = c.document_id")
                    )
                )
                .scalars()
                .all()
            )
            assert probe["gold_document_paths"] not in rows, probe["id"]
            for path in rows:
                permitted = set(manifest["documents"].get(path, manifest["defaults"]["groups"]))
                assert groups & permitted, f"{probe['id']} leaked {path}"

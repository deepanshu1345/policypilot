"""Ingestion against a real database, on a corpus written for the test.

The real corpus is not in the repo yet, so these fixtures stand in for it and
follow the same contracts. They are written to exercise the things that go
wrong: a restricted document, a table, a PDF, a document with broken front
matter, and a re-ingest.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from sqlalchemy import func, select, text

from policypilot.db.models import Chunk, Document
from policypilot.ingest import HashingEmbedder, ingest_path, load_acl

LEAVE = """---
title: Leave and Time Off Policy
department: hr
updated_at: 2026-09-14
---

# Leave and Time Off Policy

## Annual leave

Employees receive 24 days of paid annual leave each calendar year.

## Carry over

Up to 5 unused days may be carried into the following year.
"""

SALARY = """---
title: Salary Bands
department: finance
updated_at: 2026-07-01
---

# Salary Bands

## Engineering

| Band | Minimum | Maximum |
| --- | --- | --- |
| 5 | 18 | 26 |
| 6 | 26 | 40 |
| 7 | 42 | 58 |
"""

BROKEN = """# No Front Matter

This document cannot be ingested.
"""


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    root = tmp_path / "docs"
    (root / "hr").mkdir(parents=True)
    (root / "finance").mkdir(parents=True)
    (root / "hr" / "leave-policy.md").write_text(LEAVE, encoding="utf-8")
    (root / "finance" / "salary-bands.md").write_text(SALARY, encoding="utf-8")
    (root / "hr" / "broken.md").write_text(BROKEN, encoding="utf-8")

    acl_file = tmp_path / "acl.yaml"
    acl_file.write_text(
        yaml.safe_dump(
            {
                "defaults": {"groups": ["all"]},
                "documents": {"finance/salary-bands.md": ["finance", "leadership"]},
            }
        ),
        encoding="utf-8",
    )
    return root


@pytest.fixture
def acl(corpus):
    return load_acl(corpus.parent / "acl.yaml")


async def test_documents_and_chunks_land_with_their_metadata(owner_session, corpus, acl):
    report = await ingest_path(owner_session, corpus, acl=acl, embedder=HashingEmbedder())

    assert report.added == 2
    assert report.skipped == 0
    assert report.chunks_written > 0
    assert report.restricted_documents == 1
    assert len(report.failures) == 1, "the document with no front matter must be reported"
    assert "no YAML front matter" in report.failures[0]

    leave = await owner_session.scalar(
        select(Document).where(Document.path == "hr/leave-policy.md")
    )
    assert leave.title == "Leave and Time Off Policy"
    assert leave.department == "hr"
    assert str(leave.updated_at) == "2026-09-14"
    assert leave.acl == ["all"]


async def test_the_acl_reaches_every_chunk_not_just_the_document(owner_session, corpus, acl):
    """The retrieval filter reads chunks.acl, so it has to be right there."""
    await ingest_path(owner_session, corpus, acl=acl, embedder=HashingEmbedder())

    acls = await owner_session.scalars(
        select(Chunk.acl).join(Document).where(Document.path == "finance/salary-bands.md")
    )
    assert all(set(value) == {"finance", "leadership"} for value in acls)


async def test_every_chunk_gets_an_embedding_and_a_tsvector(owner_session, corpus, acl):
    await ingest_path(owner_session, corpus, acl=acl, embedder=HashingEmbedder())

    missing_vector = await owner_session.scalar(
        select(func.count()).select_from(Chunk).where(Chunk.embedding.is_(None))
    )
    missing_tsv = await owner_session.scalar(
        select(func.count()).select_from(Chunk).where(Chunk.tsv.is_(None))
    )
    assert missing_vector == 0
    assert missing_tsv == 0


async def test_the_tsvector_is_searchable_with_the_same_analyser(owner_session, corpus, acl):
    """Stemming has to match: 'employee' must find 'Employees'."""
    await ingest_path(owner_session, corpus, acl=acl, embedder=HashingEmbedder())

    found = await owner_session.scalar(
        text(
            "select count(*) from chunks "
            "where tsv @@ websearch_to_tsquery('english', 'employee annual leave')"
        )
    )
    assert found >= 1


async def test_a_table_survives_ingestion_in_one_chunk(owner_session, corpus, acl):
    await ingest_path(owner_session, corpus, acl=acl, embedder=HashingEmbedder())

    contents = list(
        await owner_session.scalars(
            select(Chunk.content).join(Document).where(Document.path == "finance/salary-bands.md")
        )
    )
    holding = [content for content in contents if "| 7 | 42 | 58 |" in content]
    assert len(holding) == 1
    assert "| Band | Minimum | Maximum |" in holding[0]


async def test_re_ingesting_unchanged_documents_does_no_work(owner_session, corpus, acl):
    first = await ingest_path(owner_session, corpus, acl=acl, embedder=HashingEmbedder())
    second = await ingest_path(owner_session, corpus, acl=acl, embedder=HashingEmbedder())

    assert second.added == 0
    assert second.updated == 0
    assert second.skipped == first.added
    assert second.chunks_written == 0


async def test_an_edited_document_is_rewritten_not_duplicated(owner_session, corpus, acl):
    await ingest_path(owner_session, corpus, acl=acl, embedder=HashingEmbedder())
    before = await owner_session.scalar(select(func.count()).select_from(Chunk))

    path = corpus / "hr" / "leave-policy.md"
    path.write_text(LEAVE.replace("24 days", "26 days"), encoding="utf-8")
    report = await ingest_path(owner_session, corpus, acl=acl, embedder=HashingEmbedder())

    assert report.updated == 1
    assert report.added == 0

    texts = " ".join(await owner_session.scalars(select(Chunk.content)))
    assert "26 days" in texts
    assert "24 days" not in texts, "the old chunks must be gone, not merely added to"

    after = await owner_session.scalar(select(func.count()).select_from(Chunk))
    assert after == before, "chunk count should not grow on an edit of similar length"


async def test_changing_only_the_acl_still_re_ingests(owner_session, corpus, acl):
    """A permission change must take effect even though the text is identical."""
    await ingest_path(owner_session, corpus, acl=acl, embedder=HashingEmbedder())

    acl_file = corpus.parent / "acl.yaml"
    acl_file.write_text(
        yaml.safe_dump(
            {
                "defaults": {"groups": ["all"]},
                "documents": {"finance/salary-bands.md": ["leadership"]},
            }
        ),
        encoding="utf-8",
    )
    report = await ingest_path(
        owner_session, corpus, acl=load_acl(acl_file), embedder=HashingEmbedder()
    )

    assert report.updated == 1
    acls = await owner_session.scalars(
        select(Chunk.acl).join(Document).where(Document.path == "finance/salary-bands.md")
    )
    assert all(set(value) == {"leadership"} for value in acls)


async def test_a_missing_documents_directory_is_reported_not_raised(owner_session, tmp_path):
    report = await ingest_path(owner_session, tmp_path / "nope", embedder=HashingEmbedder())

    assert report.documents_seen == 0
    assert "no documents directory" in report.failures[0]


async def test_a_pdf_is_ingested_page_by_page(owner_session, corpus, acl):
    """PDFs carry no front matter: the title and department are inferred."""
    from tests.pdfs import write_pdf

    (corpus / "security").mkdir(exist_ok=True)
    write_pdf(
        corpus / "security" / "incident-runbook.pdf",
        [
            "Incident Response Runbook",
            "Severity 1 pages the on-call engineer within 5 minutes.",
        ],
    )

    report = await ingest_path(owner_session, corpus, acl=acl, embedder=HashingEmbedder())

    assert report.added == 3
    document = await owner_session.scalar(
        select(Document).where(Document.path == "security/incident-runbook.pdf")
    )
    assert document is not None
    assert document.department == "security", "inferred from the directory"
    assert "Incident Response Runbook" in document.title

    chunks = list(
        await owner_session.scalars(
            select(Chunk).join(Document).where(Document.path == document.path)
        )
    )
    assert chunks
    assert any("on-call engineer within 5 minutes" in chunk.content for chunk in chunks)
    assert any("Page 1" in chunk.heading for chunk in chunks), "pages stay citable"


async def test_a_pdf_with_no_extractable_text_is_reported_not_crashed(owner_session, corpus, acl):
    (corpus / "security").mkdir(exist_ok=True)
    (corpus / "security" / "scan.pdf").write_bytes(b"%PDF-1.4\nnot really a pdf\n%%EOF\n")

    report = await ingest_path(owner_session, corpus, acl=acl, embedder=HashingEmbedder())

    assert any("scan.pdf" in failure for failure in report.failures)
    assert report.added >= 2, "the other documents still ingest"

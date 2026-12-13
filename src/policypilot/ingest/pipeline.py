"""Put documents into the database.

Re-ingest is incremental: a document whose checksum has not changed is skipped
entirely, because re-embedding forty documents to pick up an edit to one is
the difference between a two-second ingest and a two-minute one.

When a document *has* changed, its chunks are deleted and rewritten rather than
patched. Chunk boundaries move when text is edited, so trying to update them in
place produces chunks that overlap or lose text; replacing them is both simpler
and correct.

The tsvector is computed by Postgres (`to_tsvector('english', ...)`) rather
than in Python, so the same analyser that builds the index is the one that
parses the query. Two different stemmers would quietly lose matches.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from sqlalchemy import delete, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from policypilot.config import settings
from policypilot.db.models import Chunk, Document
from policypilot.ingest.acl import AccessControl, load_acl
from policypilot.ingest.chunking import chunk_markdown
from policypilot.ingest.documents import (
    DocumentError,
    ParsedDocument,
    discover,
    parse_file,
)
from policypilot.ingest.embedding import Embedder, build_embedder

log = logging.getLogger(__name__)


@dataclass
class IngestReport:
    added: int = 0
    updated: int = 0
    skipped: int = 0
    chunks_written: int = 0
    restricted_documents: int = 0
    failures: list[str] = field(default_factory=list)

    @property
    def documents_seen(self) -> int:
        return self.added + self.updated + self.skipped

    def summary(self) -> str:
        return (
            f"{self.documents_seen} documents: {self.added} added, {self.updated} updated, "
            f"{self.skipped} unchanged; {self.chunks_written} chunks written; "
            f"{self.restricted_documents} restricted; {len(self.failures)} failed"
        )


async def _existing_checksums(session: AsyncSession) -> dict[str, tuple[int, str, list[str]]]:
    rows = await session.execute(
        select(Document.path, Document.id, Document.checksum, Document.acl)
    )
    return {path: (doc_id, checksum, acl) for path, doc_id, checksum, acl in rows}


async def _write_chunks(
    session: AsyncSession,
    document: Document,
    parsed: ParsedDocument,
    groups: list[str],
    embedder: Embedder,
) -> int:
    chunks = chunk_markdown(
        parsed.body,
        target_tokens=settings.chunk_target_tokens,
        overlap_tokens=settings.chunk_overlap_tokens,
    )
    if not chunks:
        log.warning("%s produced no chunks", parsed.path)
        return 0

    # The heading goes into the embedded text: "Annual leave" is often the only
    # place the subject of a chunk is named, and a chunk of pure numbers is
    # unretrievable without it.
    texts = [
        f"{chunk.heading}\n\n{chunk.content}" if chunk.heading else chunk.content
        for chunk in chunks
    ]
    vectors = embedder.embed_documents(texts)

    for chunk, vector in zip(chunks, vectors, strict=True):
        session.add(
            Chunk(
                document_id=document.id,
                ord=chunk.ord,
                heading=chunk.heading,
                content=chunk.content,
                tokens=chunk.tokens,
                embedding=vector.tolist(),
                acl=groups,
            )
        )
    await session.flush()

    # One statement for the whole document; Postgres owns the analyser.
    #
    # The document title goes into every chunk's vector, not just the first.
    # People search by the name of the policy ("parental leave policy"), and a
    # chunk three screens into that document is often the one that answers
    # them, but it does not repeat the title in its own text. Without this,
    # the only chunk findable by name is the one that happens to contain the
    # heading. Weight 'A' marks it as title text, so a body match still wins
    # over a document that merely has the words in its name.
    await session.execute(
        text(
            """
            UPDATE chunks AS c
               SET tsv = setweight(to_tsvector('english', :title), 'A')
                      || setweight(to_tsvector('english', coalesce(c.heading, '')), 'B')
                      || setweight(to_tsvector('english', c.content), 'C')
             WHERE c.document_id = :document_id
            """
        ),
        {"document_id": document.id, "title": document.title or ""},
    )
    return len(chunks)


async def ingest_path(
    session: AsyncSession,
    root: Path | None = None,
    *,
    acl: AccessControl | None = None,
    embedder: Embedder | None = None,
    force: bool = False,
) -> IngestReport:
    """Ingest every document under `root`, skipping unchanged ones."""
    root = root or settings.docs_path
    acl = acl or load_acl(settings.acl_path)
    embedder = embedder or build_embedder()
    report = IngestReport()

    if not root.exists():
        report.failures.append(f"no documents directory at {root}")
        return report

    known = await _existing_checksums(session)

    for file in discover(root):
        try:
            parsed = parse_file(root, file)
        except DocumentError as exc:
            report.failures.append(str(exc))
            log.warning("skipping %s: %s", file, exc)
            continue

        groups = acl.groups_for(parsed.path)
        if acl.is_restricted(parsed.path):
            report.restricted_documents += 1

        entry = known.get(parsed.path)
        if entry and entry[1] == parsed.checksum and entry[2] == groups and not force:
            report.skipped += 1
            continue

        if entry:
            document = await session.get(Document, entry[0])
            await session.execute(delete(Chunk).where(Chunk.document_id == document.id))
            report.updated += 1
        else:
            document = Document(path=parsed.path, title="", department="", checksum="")
            session.add(document)
            report.added += 1

        document.title = parsed.title
        document.department = parsed.department
        document.updated_at = parsed.updated_at
        document.checksum = parsed.checksum
        document.acl = groups
        await session.flush()

        report.chunks_written += await _write_chunks(session, document, parsed, groups, embedder)

    await session.commit()
    log.info("ingest finished: %s", report.summary())
    return report

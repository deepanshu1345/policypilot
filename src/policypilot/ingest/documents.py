"""Read documents off disk: front matter, body, checksum.

Markdown carries YAML front matter (contract C-1). PDFs carry none, so their
metadata is inferred: the title from the first heading-ish line, the department
from the directory it sits in. That asymmetry is deliberate — requiring a
sidecar file for every PDF would make the corpus tedious to maintain, and the
directory already encodes the department.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import yaml

log = logging.getLogger(__name__)

FRONT_MATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.S)
DEPARTMENTS = frozenset({"hr", "it", "finance", "security", "engineering", "legal", "leadership"})


class DocumentError(ValueError):
    """A document that cannot be ingested as written."""


@dataclass
class ParsedDocument:
    path: str  # relative to the docs root, the stable identity
    title: str
    department: str
    body: str
    checksum: str
    updated_at: date | None = None
    acl: list[str] = field(default_factory=lambda: ["all"])


def checksum_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _as_date(value: object, path: str) -> date | None:
    if value is None or value == "":
        return None
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value))
    except ValueError as exc:
        raise DocumentError(f"{path}: updated_at is not a date: {value!r}") from exc


def parse_markdown(path: str, text: str, raw: bytes) -> ParsedDocument:
    match = FRONT_MATTER.match(text)
    if not match:
        raise DocumentError(f"{path}: no YAML front matter; see contract C-1")

    try:
        meta = yaml.safe_load(match.group(1)) or {}
    except yaml.YAMLError as exc:
        raise DocumentError(f"{path}: front matter is not valid YAML: {exc}") from exc
    if not isinstance(meta, dict):
        raise DocumentError(f"{path}: front matter must be a mapping")

    missing = [key for key in ("title", "department") if not meta.get(key)]
    if missing:
        raise DocumentError(f"{path}: front matter is missing {', '.join(missing)}")

    department = str(meta["department"]).strip().lower()
    if department not in DEPARTMENTS:
        raise DocumentError(
            f"{path}: department {department!r} is not one of {sorted(DEPARTMENTS)}"
        )

    return ParsedDocument(
        path=path,
        title=str(meta["title"]).strip(),
        department=department,
        body=text[match.end() :],
        checksum=checksum_of(raw),
        updated_at=_as_date(meta.get("updated_at"), path),
    )


def parse_pdf(path: str, raw: bytes) -> ParsedDocument:
    """Page by page, one `## Page n` heading each, so chunks stay citable."""
    from io import BytesIO

    from pypdf import PdfReader

    try:
        reader = PdfReader(BytesIO(raw))
    except Exception as exc:
        raise DocumentError(f"{path}: could not read as PDF: {exc}") from exc

    pages: list[str] = []
    for number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append(f"## Page {number}\n\n{text}")

    if not pages:
        raise DocumentError(f"{path}: no extractable text; a scan needs OCR first")

    first_line = pages[0].splitlines()[2].strip() if len(pages[0].splitlines()) > 2 else path
    title = (reader.metadata.title if reader.metadata else None) or first_line
    department = Path(path).parent.name.lower()

    return ParsedDocument(
        path=path,
        title=str(title).strip()[:300],
        department=department if department in DEPARTMENTS else "legal",
        body="\n\n".join(pages),
        checksum=checksum_of(raw),
    )


def parse_file(root: Path, file: Path) -> ParsedDocument:
    relative = file.relative_to(root).as_posix()
    raw = file.read_bytes()

    if file.suffix.lower() == ".md":
        return parse_markdown(relative, raw.decode("utf-8"), raw)
    if file.suffix.lower() == ".pdf":
        return parse_pdf(relative, raw)
    raise DocumentError(f"{relative}: unsupported file type {file.suffix!r}")


def discover(root: Path) -> list[Path]:
    """Every ingestible file under the docs root, in a stable order."""
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in {".md", ".pdf"}
    )

"""Validate an answer against the chunks it was allowed to see.

This is the join between the two halves of the system. Retrieval has already
been filtered by row-level security, so the candidate set holds only chunks
this user may read. Everything here works from that set: a sentence survives
only if it cites a chunk *from it*. A model that invents a citation, or recalls
a real policy from its training data and cites a plausible id, loses the
sentence — and a model that is right but cites nothing also loses it, which is
the correct trade for a policy assistant. An uncited sentence is indistinguishable
from a confident guess, and the cost of a wrong answer here is someone acting on
the wrong policy.

The check is structural, not semantic: it verifies that a claim is attributed
to a retrievable chunk, not that the chunk supports it. That is a real limit
and the README must not overstate it.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from policypilot.retrieval.types import Retrieved

CITATION = re.compile(r"\[chunk:(\d+)\]")

# Sentence splitting that does not break on the abbreviations and decimals a
# policy document is full of: "75 EUR", "Sec. 4", "e.g.", "i.e.", "approx."
_ABBREVIATIONS = r"(?<!\be\.g)(?<!\bi\.e)(?<!\bapprox)(?<!\bSec)(?<!\bNo)(?<!\bvs)"
_SENTENCE_END = re.compile(rf"{_ABBREVIATIONS}(?<=[.!?])\s+(?=[A-Z(\[])")

NOT_FOUND = (
    "I could not find this in the documents available to you. "
    "It may not be covered, or it may be in a document you do not have access to."
)


@dataclass(slots=True)
class ValidatedAnswer:
    answer: str
    found: bool
    citations: list[Retrieved]
    dropped_sentences: int
    invented_citations: list[int]


def split_sentences(text: str) -> list[str]:
    """Split on sentence ends, keeping list items and headings whole."""
    parts: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        # A bullet or a numbered step is one unit even when it holds two
        # sentences: splitting it strips the citation off the half that carries
        # the detail, and the whole item is then dropped.
        if stripped.startswith(("-", "*", "•")) or re.match(r"^\d+[.)]\s", stripped):
            parts.append(stripped)
            continue
        parts.extend(piece.strip() for piece in _SENTENCE_END.split(stripped) if piece.strip())
    return parts


def validate(answer: str, candidates: Iterable[Retrieved]) -> ValidatedAnswer:
    """Keep only sentences citing a chunk that was actually retrieved."""
    allowed = {candidate.chunk_id: candidate for candidate in candidates}

    kept: list[str] = []
    cited_ids: list[int] = []
    invented: list[int] = []
    dropped = 0

    for sentence in split_sentences(answer):
        ids = [int(match) for match in CITATION.findall(sentence)]
        if not ids:
            dropped += 1
            continue

        valid = [chunk_id for chunk_id in ids if chunk_id in allowed]
        for chunk_id in ids:
            if chunk_id not in allowed and chunk_id not in invented:
                invented.append(chunk_id)

        if not valid:
            dropped += 1
            continue

        # A sentence citing one real chunk and one invented one keeps the real
        # citation and loses the invented marker, rather than being dropped: the
        # claim is still attributed to something the user can open.
        cleaned = sentence
        for chunk_id in ids:
            if chunk_id not in allowed:
                cleaned = cleaned.replace(f"[chunk:{chunk_id}]", "")
        cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()

        kept.append(cleaned)
        for chunk_id in valid:
            if chunk_id not in cited_ids:
                cited_ids.append(chunk_id)

    if not kept:
        return ValidatedAnswer(
            answer=NOT_FOUND,
            found=False,
            citations=[],
            dropped_sentences=dropped,
            invented_citations=invented,
        )

    return ValidatedAnswer(
        answer=" ".join(kept),
        found=True,
        citations=[allowed[chunk_id] for chunk_id in cited_ids],
        dropped_sentences=dropped,
        invented_citations=invented,
    )

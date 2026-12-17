"""Reranking: score each candidate against the question directly.

Fusion knows only ranks. A cross-encoder reads the question and the chunk
together and scores how well one answers the other, which is what decides
whether the eighth fused result belongs above the second. It is too slow to
run over the whole corpus and cheap enough over twenty candidates, which is
why it comes after retrieval rather than instead of it.

Two backends, mirroring the embedders. The lexical one is the default so that
a fresh clone, and CI, can run the whole pipeline without downloading a model;
`RERANKER_BACKEND=cross-encoder` switches to the real one. The honest caveat
is the same as for the hashing embedder: numbers measured on the lexical
backend say nothing about how a cross-encoder would rank, and
`docs/results.md` has to name the backend beside every figure.
"""

from __future__ import annotations

import logging
import math
import re
from typing import Protocol

from policypilot.config import settings
from policypilot.retrieval.types import Retrieved

log = logging.getLogger(__name__)

_WORD = re.compile(r"[a-z0-9]+")

# Words that match everything and so distinguish nothing. Deliberately short:
# an aggressive stop list throws away "no", "all" and "may", which in a policy
# corpus are the difference between permitted and forbidden.
_STOP = frozenset(
    """a an the and or of to in for on at by is are was were be been it its
    this that these those with from as i you we they what which who how do
    does did can could should would will shall there their our your my me
    have has had long""".split()
)
# "have", "has", "had" and "long" were added after min_coverage (see
# config.py) started refusing "how long do I have to submit receipts" as
# out-of-scope: those four words were counted as part of the question's own
# terms, so a chunk answering it fully still covered under half of them.


# Crude suffix stripping, deliberately. Postgres does real Snowball stemming on
# the keyword side; here the question is only whether the question's words and
# the chunk's words are the same word, and without this they are not: a
# question says "grievances acknowledged" where the policy says "grievance" and
# "acknowledges", and exact token matching scores that as no overlap at all.
# Order matters: the longest suffix first, or "acknowledges" loses only the "s".
_SUFFIXES = ("ingly", "edly", "ies", "ing", "ers", "est", "ed", "es", "er", "ly", "s")


def _stem(word: str) -> str:
    if len(word) <= 4:
        return word
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            stem = word[: -len(suffix)]
            # "ies" → "y" keeps policies and policy together.
            return f"{stem}y" if suffix == "ies" else stem
    return word


def _terms(text: str) -> list[str]:
    return [_stem(word) for word in _WORD.findall(text.lower()) if word not in _STOP]


class Reranker(Protocol):
    name: str

    def score(self, query: str, candidates: list[Retrieved]) -> list[float]: ...


class LexicalReranker:
    """Offline default: overlap between the question's terms and the chunk.

    Not a cross-encoder and not pretending to be one. It scores coverage of the
    question's terms, weighted so that a term appearing in a short chunk counts
    for more than the same term buried in a long one, and it gives a phrase
    match a bonus because a chunk repeating the question's wording verbatim is
    usually the one that answers it.

    The point of it is that the pipeline, the threshold and the eval harness
    can all be exercised and tested without a 90 MB download.
    """

    name = "lexical"

    def score(self, query: str, candidates: list[Retrieved]) -> list[float]:
        wanted = _terms(query)
        if not wanted:
            return [0.0] * len(candidates)

        unique_wanted = set(wanted)
        phrase = " ".join(wanted)
        scores: list[float] = []

        for candidate in candidates:
            haystack = f"{candidate.heading} {candidate.content}".lower()
            present = _terms(haystack)
            if not present:
                scores.append(0.0)
                candidate.coverage = 0.0
                continue

            found = unique_wanted & set(present)
            coverage = len(found) / len(unique_wanted)
            candidate.coverage = coverage

            # Density, damped: a 40-word chunk containing three of the terms is
            # a better answer than a 400-word one containing the same three,
            # but not ten times better.
            density = sum(present.count(term) for term in found) / math.sqrt(len(present))

            bonus = 0.5 if phrase and phrase in " ".join(present) else 0.0
            scores.append(coverage * 2.0 + density + bonus)

        return scores


class CrossEncoderReranker:
    """`cross-encoder/ms-marco-MiniLM-L-6-v2` through sentence-transformers."""

    name = "cross-encoder"

    def __init__(self, model_name: str | None = None) -> None:
        from sentence_transformers import CrossEncoder

        self.model_name = model_name or settings.reranker_model
        log.info("loading reranker %s", self.model_name)
        self._model = CrossEncoder(
            self.model_name, cache_folder=str(settings.model_cache_dir), max_length=512
        )

    def score(self, query: str, candidates: list[Retrieved]) -> list[float]:
        if not candidates:
            return []
        pairs = [
            (query, f"{candidate.heading}\n{candidate.content}".strip()) for candidate in candidates
        ]
        return [float(value) for value in self._model.predict(pairs)]


def build_reranker(backend: str | None = None) -> Reranker:
    choice = (backend or settings.reranker_backend).lower()
    if choice == "lexical":
        return LexicalReranker()
    if choice in {"cross-encoder", "cross_encoder", "local"}:
        return CrossEncoderReranker()
    raise ValueError(f"unknown reranker backend {choice!r}; expected 'lexical' or 'cross-encoder'")


def rerank(
    query: str,
    candidates: list[Retrieved],
    *,
    reranker: Reranker | None = None,
    limit: int | None = None,
    min_score: float | None = None,
    min_coverage: float | None = None,
) -> list[Retrieved]:
    """Score, filter by threshold, and return the best `limit`, best first.

    The threshold is how the system says "not in the documents" rather than
    answering from the closest thing it found. Vector search always returns its
    k nearest neighbours however far away they are, so without a floor here,
    a question the corpus does not cover still arrives at the model with
    confident-looking context attached.

    The lexical backend adds a second, independent gate: raw term coverage.
    The composite score above is length-damped, so a long chunk repeating a
    word like "policy" that appears in every document can clear the floor on
    density alone. Coverage cannot be inflated that way — it is only the
    fraction of the question's own distinct terms the chunk actually shares —
    so it catches the over-eager matches the composite score lets through. The
    cross-encoder leaves `coverage` unset and is not gated by it.
    """
    if not candidates:
        return []

    reranker = reranker or build_reranker()
    limit = limit or settings.rerank_top_k
    floor = settings.min_rerank_score if min_score is None else min_score
    coverage_floor = settings.min_coverage if min_coverage is None else min_coverage

    scores = reranker.score(query, candidates)
    for candidate, score in zip(candidates, scores, strict=True):
        candidate.rerank_score = score

    kept = [
        candidate
        for candidate in candidates
        if candidate.rerank_score > floor
        and (candidate.coverage is None or candidate.coverage >= coverage_floor)
    ]
    # Ties break on the fused order, which is already deterministic, so the
    # same question gives the same answer twice.
    kept.sort(key=lambda candidate: -candidate.rerank_score)
    return kept[:limit]

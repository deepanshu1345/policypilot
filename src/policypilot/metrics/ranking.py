"""Retrieval metrics, measured by document path.

Scored on paths rather than chunk ids on purpose: chunk ids are assigned at
ingest time and change on every re-ingest, so a test set keyed on them would
rot. A question is answered by a *document*, and that is what the gold labels
name (contract C-4).

NumPy earns its place in the discount vector; the rest is a handful of
comparisons over a list of ten items, where a loop is both faster and clearer
than an array.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np


def _check_k(k: int) -> None:
    if k <= 0:
        raise ValueError("k must be positive")


def _dedupe(paths: Sequence[str], k: int) -> list[str]:
    """First k retrieved paths, keeping order and dropping repeats.

    Several chunks of one document can be retrieved. For a document-level
    metric they are one hit, not several.
    """
    seen: set[str] = set()
    out: list[str] = []
    for path in paths:
        if path not in seen:
            seen.add(path)
            out.append(path)
        if len(out) == k:
            break
    return out


def recall_at_k(retrieved: Sequence[str], gold: Iterable[str], k: int) -> float:
    """Share of gold documents appearing in the first k distinct retrieved."""
    _check_k(k)
    gold_set = set(gold)
    if not gold_set:
        return 0.0
    return len(set(_dedupe(retrieved, k)) & gold_set) / len(gold_set)


def mrr_at_k(retrieved: Sequence[str], gold: Iterable[str], k: int) -> float:
    """1/rank of the first gold document, or 0 if none appears in the first k."""
    _check_k(k)
    gold_set = set(gold)
    for rank, path in enumerate(_dedupe(retrieved, k), start=1):
        if path in gold_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: Sequence[str], gold: Iterable[str], k: int) -> float:
    """Binary-gain nDCG with a log2 discount.

    The ideal ranking puts every gold document that could fit in the first k at
    the top, so the ideal DCG runs over min(len(gold), k) positions.
    """
    _check_k(k)
    gold_set = set(gold)
    if not gold_set:
        return 0.0

    top = _dedupe(retrieved, k)
    discounts = 1.0 / np.log2(np.arange(2, len(top) + 2))
    hits = np.fromiter((path in gold_set for path in top), dtype=bool, count=len(top))
    gain = float(discounts[hits].sum())

    ideal_positions = min(len(gold_set), k)
    ideal = float((1.0 / np.log2(np.arange(2, ideal_positions + 2))).sum())
    return gain / ideal if ideal else 0.0

"""Reciprocal Rank Fusion.

Two retrievers return two orderings whose scores are not comparable: a cosine
distance and a `ts_rank_cd` value live on different scales, so adding or
normalising them is guesswork. RRF throws the scores away and keeps only the
ranks, which is why it works without tuning:

    score(d) = Σ over retrievers 1 / (k + rank(d))

k = 60 is the value from the original paper. It flattens the curve so that
position 1 does not dominate: with k = 60 the first result contributes 1/61 and
the tenth 1/70, a ratio of about 1.15, so a document both retrievers like
beats one that only the vector side ranked first. A small k would make the
fusion behave like "whatever either retriever put first".
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence


def reciprocal_rank_fusion(
    rankings: Iterable[Sequence[int]], k: int = 60
) -> list[tuple[int, float]]:
    """Fuse ranked chunk ids into one ordering, best first.

    A repeat inside one ranking is scored once, at its best position. Ties break
    on the id, so the output is deterministic and the tests can assert on it.
    """
    if k < 0:
        raise ValueError("k must be non-negative")

    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        seen: set[int] = set()
        for rank, item in enumerate(ranking, start=1):
            if item in seen:
                continue
            seen.add(item)
            scores[item] += 1.0 / (k + rank)

    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


def ranks_of(ranking: Sequence[int]) -> dict[int, int]:
    """1-based position of each id, for reporting which retriever found what."""
    positions: dict[int, int] = {}
    for rank, item in enumerate(ranking, start=1):
        positions.setdefault(item, rank)
    return positions

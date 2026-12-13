"""Metrics against hand-worked numbers.

Every expected value here is computed by hand in the test itself rather than
copied from the implementation, which is the only way these tests can catch the
implementation being wrong.
"""

from __future__ import annotations

import math

import pytest

from policypilot.metrics import mrr_at_k, ndcg_at_k, recall_at_k

# Retrieved: one miss, then two of the three gold documents.
RETRIEVED = ["it/vpn.md", "hr/leave-policy.md", "hr/leave-faq.md"]
GOLD = {"hr/leave-policy.md", "hr/leave-faq.md", "hr/sabbatical.md"}


def test_recall_counts_gold_documents_not_retrieved_ones():
    # 1 of 3 gold documents in the first 2 retrieved.
    assert recall_at_k(RETRIEVED, GOLD, 2) == pytest.approx(1 / 3)
    # 2 of 3 in the first 3.
    assert recall_at_k(RETRIEVED, GOLD, 3) == pytest.approx(2 / 3)


def test_mrr_is_the_reciprocal_of_the_first_hit():
    assert mrr_at_k(RETRIEVED, GOLD, 3) == pytest.approx(0.5)
    assert mrr_at_k(RETRIEVED, GOLD, 1) == 0.0, "the only hit is below the cutoff"


def test_ndcg_by_hand():
    # Hits at ranks 2 and 3: 1/log2(3) + 1/log2(4).
    # Ideal has 3 gold documents at ranks 1..3: 1 + 1/log2(3) + 1/log2(4).
    expected = (1 / math.log2(3) + 1 / math.log2(4)) / (1 + 1 / math.log2(3) + 1 / math.log2(4))
    assert ndcg_at_k(RETRIEVED, GOLD, 3) == pytest.approx(expected)


def test_a_perfect_ranking_scores_one():
    gold = {"a.md", "b.md"}
    assert ndcg_at_k(["a.md", "b.md", "c.md"], gold, 3) == pytest.approx(1.0)
    assert recall_at_k(["a.md", "b.md"], gold, 2) == 1.0
    assert mrr_at_k(["a.md"], gold, 2) == 1.0


def test_several_chunks_of_one_document_count_once():
    """Retrieval returns chunks; the metric is about documents."""
    retrieved = ["hr/leave-policy.md"] * 5
    gold = {"hr/leave-policy.md", "hr/leave-faq.md"}

    assert recall_at_k(retrieved, gold, 5) == pytest.approx(0.5)
    assert ndcg_at_k(retrieved, gold, 5) == pytest.approx(1 / (1 + 1 / math.log2(3)))


def test_duplicates_do_not_use_up_the_cutoff_twice():
    retrieved = ["x.md", "x.md", "gold.md"]
    # After deduplication gold.md sits at rank 2, so MRR@2 must see it.
    assert mrr_at_k(retrieved, {"gold.md"}, 2) == pytest.approx(0.5)


def test_nothing_relevant_scores_zero():
    assert recall_at_k(["x.md"], {"a.md"}, 1) == 0.0
    assert mrr_at_k(["x.md"], {"a.md"}, 1) == 0.0
    assert ndcg_at_k(["x.md"], {"a.md"}, 1) == 0.0


def test_an_empty_gold_set_is_zero_not_a_crash():
    # A leak probe has no retrievable gold document by design.
    assert recall_at_k(["x.md"], set(), 1) == 0.0
    assert ndcg_at_k(["x.md"], set(), 1) == 0.0


@pytest.mark.parametrize("metric", [recall_at_k, mrr_at_k, ndcg_at_k])
@pytest.mark.parametrize("k", [0, -1])
def test_a_nonsensical_cutoff_is_an_error(metric, k):
    with pytest.raises(ValueError, match="k must be positive"):
        metric(["a.md"], {"a.md"}, k)

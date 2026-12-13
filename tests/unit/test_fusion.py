"""Reciprocal Rank Fusion on small fixed examples."""

from __future__ import annotations

import pytest

from policypilot.retrieval import ranks_of, reciprocal_rank_fusion


def test_a_document_both_retrievers_like_wins():
    # 1 is second in both lists; 2 and 3 are first in one list each.
    vector = [2, 1, 4]
    keyword = [3, 1, 5]

    fused = reciprocal_rank_fusion([vector, keyword])

    assert fused[0][0] == 1
    assert fused[0][1] == pytest.approx(1 / 62 + 1 / 62)
    assert fused[1][1] == pytest.approx(1 / 61)


def test_scores_are_the_sum_of_one_over_k_plus_rank():
    fused = dict(reciprocal_rank_fusion([[7, 8]], k=60))

    assert fused[7] == pytest.approx(1 / 61)
    assert fused[8] == pytest.approx(1 / 62)


def test_ties_break_on_the_id_so_the_order_is_deterministic():
    assert [cid for cid, _ in reciprocal_rank_fusion([[9], [4]])] == [4, 9]


def test_a_repeat_inside_one_ranking_is_scored_once():
    assert reciprocal_rank_fusion([[5, 5, 5]]) == [(5, pytest.approx(1 / 61))]


def test_k_flattens_the_curve():
    """Why k=60: without it, rank 1 would dominate everything else."""
    small = dict(reciprocal_rank_fusion([[1, 2]], k=0))
    large = dict(reciprocal_rank_fusion([[1, 2]], k=60))

    assert small[1] / small[2] == pytest.approx(2.0)
    assert large[1] / large[2] == pytest.approx(62 / 61, rel=1e-3)


def test_one_retriever_returning_nothing_is_fine():
    assert [cid for cid, _ in reciprocal_rank_fusion([[1, 2], []])] == [1, 2]


def test_a_negative_k_is_an_error():
    with pytest.raises(ValueError, match="non-negative"):
        reciprocal_rank_fusion([[1]], k=-1)


def test_ranks_of_reports_the_best_position():
    assert ranks_of([10, 20, 10, 30]) == {10: 1, 20: 2, 30: 4}

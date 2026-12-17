"""The reranker and the not-found threshold.

The threshold is the only thing standing between "the corpus does not cover
this" and a confident answer built from the nearest unrelated chunk, so most of
these tests are about it rather than about ranking quality.
"""

from __future__ import annotations

import pytest

from policypilot.retrieval.rerank import (
    LexicalReranker,
    build_reranker,
    rerank,
)
from policypilot.retrieval.types import Retrieved


def chunk(chunk_id: int, content: str, *, heading: str = "", fused: float = 0.0) -> Retrieved:
    return Retrieved(
        chunk_id=chunk_id,
        document_id=1,
        document_path="hr/leave-policy.md",
        document_title="Leave Policy",
        heading=heading,
        content=content,
        fused_score=fused,
    )


def test_the_chunk_that_answers_the_question_scores_highest():
    candidates = [
        chunk(1, "Expense receipts must be submitted within thirty days."),
        chunk(2, "Full-time employees receive 24 days of annual leave per calendar year."),
        chunk(3, "The on-call primary responder acknowledges a page within five minutes."),
    ]

    ranked = rerank(
        "how many annual leave days do full-time employees get",
        candidates,
        reranker=LexicalReranker(),
    )

    assert ranked[0].chunk_id == 2


def test_a_question_the_corpus_does_not_cover_returns_nothing():
    """The not-found path. No overlap at all must mean no context."""
    candidates = [
        chunk(1, "Expense receipts must be submitted within thirty days."),
        chunk(2, "Economy class is the default for flights under six hours."),
    ]

    ranked = rerank(
        "zzzqwx plumbing regulations", candidates, reranker=LexicalReranker(), min_score=0.0
    )

    assert ranked == []


def test_the_threshold_drops_weak_candidates_but_keeps_strong_ones():
    candidates = [
        chunk(1, "Full-time employees receive 24 days of annual leave per calendar year."),
        chunk(2, "Employees may request unpaid leave in exceptional circumstances."),
        chunk(3, "Invoices are paid on the fifteenth of the month."),
    ]

    everything = rerank(
        "annual leave days", candidates, reranker=LexicalReranker(), min_score=0.0, min_coverage=0.0
    )
    strict = rerank("annual leave days", candidates, reranker=LexicalReranker(), min_score=2.0)

    assert len(strict) < len(everything)
    assert strict, "a real match must survive a threshold that only drops weak ones"
    assert all(hit.rerank_score > 2.0 for hit in strict)
    assert 3 not in [hit.chunk_id for hit in everything], "an unrelated chunk scores zero"


def test_every_candidate_is_scored_even_when_it_is_then_dropped():
    """The debug page shows the score of a chunk that did not make the cut."""
    candidates = [chunk(1, "annual leave"), chunk(2, "invoice processing")]

    rerank("annual leave", candidates, reranker=LexicalReranker(), min_score=0.5)

    assert all(candidate.rerank_score is not None for candidate in candidates)


def test_results_come_back_best_first_and_capped():
    candidates = [chunk(n, f"annual leave {'x ' * n}") for n in range(1, 11)]

    ranked = rerank("annual leave", candidates, reranker=LexicalReranker(), limit=3)

    assert len(ranked) == 3
    assert [hit.rerank_score for hit in ranked] == sorted(
        (hit.rerank_score for hit in ranked), reverse=True
    )


def test_ranking_the_same_candidates_twice_gives_the_same_order():
    candidates = [chunk(n, "annual leave policy") for n in range(1, 6)]
    first = [hit.chunk_id for hit in rerank("annual leave", list(candidates))]
    second = [hit.chunk_id for hit in rerank("annual leave", list(candidates))]

    assert first == second


def test_a_shorter_chunk_with_the_same_terms_outranks_a_longer_one():
    """Density. A term buried in a page of unrelated text answers less well."""
    candidates = [
        chunk(1, "Employees receive 24 days of annual leave."),
        chunk(2, "Employees receive 24 days of annual leave. " + "Unrelated sentence. " * 40),
    ]

    ranked = rerank("annual leave days", candidates, reranker=LexicalReranker())

    assert ranked[0].chunk_id == 1


def test_the_heading_counts_towards_the_score():
    candidates = [
        chunk(1, "Requests are approved by the department lead.", heading="Parental leave"),
        chunk(2, "Requests are approved by the department lead.", heading="Invoice disputes"),
    ]

    ranked = rerank("parental leave", candidates, reranker=LexicalReranker())

    assert ranked[0].chunk_id == 1


def test_negation_words_are_not_thrown_away():
    """In a policy corpus "no" and "may" carry the meaning."""
    from policypilot.retrieval.rerank import _terms

    assert "no" in _terms("no refunds are issued")
    assert "may" in _terms("employees may carry over five days")
    assert "all" in _terms("all staff")


def test_an_empty_candidate_list_is_not_an_error():
    assert rerank("anything", [], reranker=LexicalReranker()) == []


def test_the_default_backend_needs_no_download():
    assert build_reranker().name == "lexical"
    assert isinstance(build_reranker("lexical"), LexicalReranker)


def test_an_unknown_backend_is_refused_by_name():
    with pytest.raises(ValueError, match="unknown reranker backend"):
        build_reranker("magic")


def test_importing_the_module_does_not_pull_in_sentence_transformers():
    """A fresh clone has no sentence-transformers, and must still run.

    Asserted on the module's own namespace rather than on `sys.modules`, which
    another test may already have populated.
    """
    import policypilot.retrieval.rerank as module

    assert not hasattr(module, "CrossEncoder"), "the heavy import must stay inside __init__"
    assert "sentence_transformers" not in vars(module)


def test_the_module_imports_with_sentence_transformers_unavailable(monkeypatch):
    """Build and use the default reranker as a machine without the package would."""
    import builtins

    real_import = builtins.__import__

    def refuse(name, *args, **kwargs):
        if name.startswith("sentence_transformers"):
            raise ModuleNotFoundError("No module named 'sentence_transformers'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", refuse)

    ranked = rerank(
        "annual leave",
        [chunk(1, "24 days of annual leave")],
        reranker=build_reranker("lexical"),
    )
    assert ranked

    with pytest.raises(ModuleNotFoundError):
        build_reranker("cross-encoder")


def test_the_configured_threshold_is_non_zero_and_is_what_rerank_uses():
    """A threshold of zero answers every question from the nearest chunk."""
    from policypilot.config import settings

    assert settings.min_rerank_score > 0.0

    unrelated = [chunk(1, "Full-time employees receive 24 days of annual leave.")]
    assert rerank("how do I requisition a helicopter", unrelated) == []

    related = [chunk(2, "Full-time employees receive 24 days of annual leave per year.")]
    assert rerank("how many annual leave days do employees receive", related)


def test_a_ubiquitous_word_no_longer_carries_a_chunk_over_the_threshold():
    """The composite score alone had this failure; the coverage gate closes it.

    The lexical scorer measures word presence, and "policy" occurs in every
    document of a policy corpus, so a question sharing only that word used to
    score above the min_rerank_score floor on density alone. min_coverage
    gates on the fraction of the question's own distinct terms the chunk
    actually shares, which density cannot inflate: here the chunk shares 1 of
    4 terms (just "policy"), below the 0.55 default, so it is dropped. A
    cross-encoder would never need this second gate — it scores whether the
    extract answers the question, not whether words recur — which is why
    `coverage` is left unset, and this gate is skipped, for that backend.
    """
    weak = [chunk(1, "This policy is reviewed annually by the policy owner.")]
    scored = rerank("what is the policy on submarine hull maintenance", weak, min_score=0.0)

    assert scored == []


def test_coverage_is_not_diluted_by_filler_words_the_question_cannot_do_without():
    """A regression caught by CI, not by the unit suite that added the gate.

    "How long do I have to submit receipts?" shares only "submit" and
    "receipt" with a real gold chunk after stemming — everything else is
    "how", "long", "do", "i", "have", "to". Before "have", "has", "had" and
    "long" joined the stop list, those counted as part of the question's own
    distinct terms, so even a chunk that answers the question outright only
    covered 2 of 6 of them (0.33), below the 0.55 default — a real answerable
    question refused as if it were out of scope. They are filler here only
    because the stop list is deliberately short (see its own comment): this
    is the cost of that choice showing up, not a reason to make the list long.
    """
    gold = [chunk(1, "Submit expense receipts within 30 days of the purchase date.")]
    scored = rerank("how long do I have to submit receipts", gold, min_score=0.0)

    assert scored, "a real answer must not be refused for sharing only filler words"

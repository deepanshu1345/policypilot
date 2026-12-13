"""Citation validation: the guarantee the whole project rests on."""

from __future__ import annotations

from policypilot.answer.citations import NOT_FOUND, split_sentences, validate
from policypilot.retrieval.types import Retrieved


def candidate(chunk_id: int, path: str = "hr/leave-policy.md") -> Retrieved:
    return Retrieved(
        chunk_id=chunk_id,
        document_id=1,
        document_path=path,
        document_title="Leave Policy",
        heading="Annual leave",
        content="Employees receive 24 days.",
    )


def test_a_cited_sentence_survives_with_its_citation():
    result = validate("Employees get 24 days [chunk:7].", [candidate(7)])

    assert result.found
    assert result.answer == "Employees get 24 days [chunk:7]."
    assert [c.chunk_id for c in result.citations] == [7]
    assert result.dropped_sentences == 0


def test_an_uncited_sentence_is_dropped():
    result = validate(
        "Employees get 24 days [chunk:7]. Managers may grant more at their discretion.",
        [candidate(7)],
    )

    assert result.dropped_sentences == 1
    assert "discretion" not in result.answer
    assert result.found


def test_an_answer_with_no_citations_at_all_is_not_found():
    """The hallucination case. A fluent answer with nothing behind it."""
    result = validate(
        "Employees receive 30 days of annual leave, rising to 35 after five years.",
        [candidate(7)],
    )

    assert not result.found
    assert result.answer == NOT_FOUND
    assert result.citations == []
    assert result.dropped_sentences == 1


def test_a_citation_to_a_chunk_that_was_not_retrieved_does_not_count():
    """Guards against a model recalling a policy and citing a plausible id.

    The retrieved set is already filtered by row-level security, so a chunk id
    outside it may well be a document this user is not allowed to read.
    """
    result = validate("Salary band 6 pays 26000 to 40000 EUR [chunk:999].", [candidate(7)])

    assert not result.found
    assert result.answer == NOT_FOUND
    assert result.invented_citations == [999]


def test_a_sentence_citing_one_real_and_one_invented_chunk_keeps_the_real_one():
    result = validate("Employees get 24 days [chunk:7] [chunk:999].", [candidate(7)])

    assert result.found
    assert "[chunk:999]" not in result.answer
    assert "[chunk:7]" in result.answer
    assert result.invented_citations == [999]


def test_citations_are_reported_once_each_in_the_order_first_used():
    result = validate(
        "First [chunk:9]. Second [chunk:7]. Third [chunk:9].",
        [candidate(7), candidate(9, "hr/sick-leave.md")],
    )

    assert [c.chunk_id for c in result.citations] == [9, 7]


def test_a_bullet_list_item_is_kept_whole():
    """Splitting a bullet separates its citation from the detail it supports."""
    answer = "- Submit receipts within thirty days. An itemised receipt is needed [chunk:7]."
    result = validate(answer, [candidate(7)])

    assert result.found
    assert "thirty days" in result.answer
    assert result.dropped_sentences == 0


def test_an_abbreviation_does_not_end_a_sentence():
    answer = "An expense over 75 EUR, e.g. a hotel night, needs a receipt [chunk:7]."
    result = validate(answer, [candidate(7)])

    assert result.found
    assert result.dropped_sentences == 0, "the sentence must not be split at 'e.g.'"
    assert "hotel night" in result.answer


def test_an_empty_answer_is_not_found_rather_than_an_error():
    result = validate("", [candidate(7)])

    assert not result.found
    assert result.answer == NOT_FOUND


def test_no_candidates_means_nothing_can_be_cited():
    result = validate("Employees get 24 days [chunk:7].", [])

    assert not result.found
    assert result.invented_citations == [7]


def test_sentences_split_on_ends_not_on_decimals():
    assert len(split_sentences("Pay is 26000.50 EUR per year.")) == 1
    assert len(split_sentences("One thing. Another thing.")) == 2

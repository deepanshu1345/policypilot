"""Retrieval against a real database, with row-level security in force.

The searches run through the application role, the same one the API uses, so
every assertion about what a group can and cannot retrieve is an assertion
about the deployed policy and not about a filter written in the test.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import pytest_asyncio
import yaml
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker

from policypilot.db.session import apply_groups
from policypilot.ingest import HashingEmbedder, ingest_path, load_acl
from policypilot.retrieval.search import hybrid_search, keyword_search, vector_search

EXPENSES = """---
title: Travel and Expense Policy
department: finance
updated_at: 2026-05-02
---

# Travel and Expense Policy

## Flights

Economy class is the default for every flight under six hours. Book through
the corporate travel desk at least fourteen days before departure.

## Receipts

Submit receipts within thirty days. An expense over 75 EUR needs an itemised
receipt, not a card statement.
"""

SALARY = """---
title: Salary Bands and Compensation Review
department: finance
updated_at: 2026-07-01
---

# Salary Bands and Compensation Review

## Engineering bands

Band 6 engineers are paid between 26000 and 40000 EUR. Promotion between bands
requires two consecutive exceeding-expectations reviews.
"""

ONCALL = """---
title: On-call Rotation
department: engineering
updated_at: 2026-08-11
---

# On-call Rotation

## Paging

A severity one page reaches the primary responder within five minutes. The
secondary is paged if the primary does not acknowledge within ten minutes.
"""


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    root = tmp_path / "docs"
    (root / "finance").mkdir(parents=True)
    (root / "engineering").mkdir(parents=True)
    (root / "finance" / "expenses.md").write_text(EXPENSES, encoding="utf-8")
    (root / "finance" / "salary-bands.md").write_text(SALARY, encoding="utf-8")
    (root / "engineering" / "on-call.md").write_text(ONCALL, encoding="utf-8")

    (tmp_path / "acl.yaml").write_text(
        yaml.safe_dump(
            {
                "defaults": {"groups": ["all"]},
                "documents": {
                    "finance/salary-bands.md": ["finance"],
                    "engineering/on-call.md": ["engineering"],
                },
            }
        ),
        encoding="utf-8",
    )
    return root


@pytest_asyncio.fixture
async def ingested(owner_session, corpus):
    """A corpus in the database, as the owner, before anything is retrieved."""
    await owner_session.execute(text("TRUNCATE documents CASCADE"))
    await owner_session.commit()
    report = await ingest_path(
        owner_session, corpus, acl=load_acl(corpus.parent / "acl.yaml"), embedder=HashingEmbedder()
    )
    assert not report.failures
    await owner_session.commit()
    return report


@pytest_asyncio.fixture
async def search_as(app_engine, ingested):
    """Search the way the API does: application role, groups set per request."""
    maker = async_sessionmaker(app_engine, expire_on_commit=False)

    async def run(groups, query, *, mode="hybrid", limit=10):
        async with maker() as session:
            await apply_groups(session, groups)
            if mode == "hybrid":
                return await hybrid_search(session, query, limit=limit, embedder=HashingEmbedder())
            if mode == "vector":
                return await vector_search(session, query, limit=limit, embedder=HashingEmbedder())
            return await keyword_search(session, query, limit=limit)

    return run


def paths(hits) -> set[str]:
    return {hit.document_path for hit in hits}


async def test_keyword_search_finds_the_exact_phrase(search_as):
    hits = await search_as(["all"], "itemised receipt", mode="keyword")

    assert hits, "an exact phrase from the corpus must be retrievable"
    assert "finance/expenses.md" in paths(hits)
    assert all(hit.keyword_rank is not None for hit in hits)
    assert all(hit.vector_rank is None for hit in hits), "one retriever ran, not two"
    assert [hit.keyword_rank for hit in hits] == list(range(1, len(hits) + 1))


async def test_a_document_is_findable_by_its_title_from_any_chunk(search_as):
    """The title is indexed into every chunk, not only the one that repeats it."""
    hits = await search_as(["all"], "travel and expense policy", mode="keyword")

    expenses = [hit for hit in hits if hit.document_path == "finance/expenses.md"]
    assert len(expenses) > 1, (
        "searching a policy by name must reach its body, not just its first chunk"
    )


async def test_vector_search_returns_the_nearest_chunks_in_order(search_as):
    hits = await search_as(["all"], "how do I book a flight", mode="vector", limit=5)

    assert hits
    assert [hit.vector_rank for hit in hits] == list(range(1, len(hits) + 1))
    assert all(hit.keyword_rank is None for hit in hits)


async def test_hybrid_carries_both_ranks_and_a_fused_score(search_as):
    hits = await search_as(["all"], "receipts within thirty days")

    assert hits
    assert all(hit.fused_score is not None for hit in hits)
    assert [hit.fused_score for hit in hits] == sorted(
        (hit.fused_score for hit in hits), reverse=True
    ), "results must come back best-first"
    found_by_both = [
        hit for hit in hits if hit.vector_rank is not None and hit.keyword_rank is not None
    ]
    assert found_by_both, "the fixture query should be found by both retrievers"


async def test_a_question_whose_words_are_not_all_in_the_document_still_matches(search_as):
    """The keyword query ORs its terms, because a question never uses only the
    document's words. "how quickly" appears nowhere in the corpus; the chunk
    that answers it says "within thirty days"."""
    hits = await search_as(["all"], "how quickly must receipts be submitted", mode="keyword")

    assert "finance/expenses.md" in paths(hits), (
        "an all-terms-must-match query would return nothing here"
    )


async def test_a_chunk_matching_more_of_the_question_outranks_one_matching_less(search_as):
    """What stops the relaxed query from flattening everything into one bucket."""
    hits = await search_as(["all"], "economy class flight booking", mode="keyword")

    assert hits
    assert hits[0].document_path == "finance/expenses.md"


async def test_retrieval_cannot_reach_a_document_the_groups_may_not_read(search_as):
    """The leak that matters: not the answer, the retrieval under it."""
    for mode in ("keyword", "vector", "hybrid"):
        hits = await search_as(["all"], "band 6 engineers are paid between", mode=mode, limit=30)
        assert "finance/salary-bands.md" not in paths(hits), f"{mode} leaked a restricted document"
        assert "engineering/on-call.md" not in paths(hits), f"{mode} leaked a restricted document"
        if mode != "keyword":
            # Otherwise an index that returned nothing at all would satisfy
            # every assertion above, and the test would guard nothing.
            assert paths(hits) == {"finance/expenses.md"}, (
                "the unrestricted document must still be retrievable"
            )


async def test_the_same_query_reaches_the_document_for_a_group_that_may_read_it(search_as):
    """The counterpart: the restriction is doing the work, not a broken index."""
    hits = await search_as(["all", "finance"], "band 6 engineers are paid between", mode="keyword")

    assert "finance/salary-bands.md" in paths(hits)


async def test_groups_do_not_survive_into_the_next_transaction(app_engine, ingested):
    """Pooled connections are reused. A leaked group setting would leak documents."""
    maker = async_sessionmaker(app_engine, expire_on_commit=False)
    async with maker() as session:
        await apply_groups(session, ["all", "finance"])
        assert "finance/salary-bands.md" in paths(
            await keyword_search(session, "band 6 engineers are paid between")
        )
        await session.commit()

        # Same session, same pooled connection, no groups applied this time.
        hits = await keyword_search(session, "band 6 engineers are paid between")
        assert "finance/salary-bands.md" not in paths(hits), "the group setting outlived its scope"


async def test_a_request_that_sets_no_groups_retrieves_nothing(app_engine, ingested):
    """Fails closed. A forgotten `apply_groups` must not read the whole corpus."""
    maker = async_sessionmaker(app_engine, expire_on_commit=False)
    async with maker() as session:
        assert await keyword_search(session, "economy class") == []
        assert await vector_search(session, "economy class", limit=10) == []


async def test_a_query_with_punctuation_does_not_raise(search_as):
    """websearch_to_tsquery is used precisely so a typed question cannot error."""
    for query in ("what's the policy?", 'book a "corporate travel desk" flight', "-receipts"):
        await search_as(["all"], query, mode="keyword")


async def test_a_negated_term_keeps_its_meaning(search_as):
    """Relaxing AND to OR would turn `a -b` into "a or not b", which matches
    nearly everything. A query carrying a negation keeps AND semantics."""
    without = await search_as(["all"], "receipts -itemised", mode="keyword", limit=30)

    assert not any("itemised" in hit.content.lower() for hit in without)


async def test_every_mode_is_reachable_through_one_entry_point(search_as, app_engine, ingested):
    """The API and the eval must not each wire the modes up their own way."""
    from sqlalchemy.ext.asyncio import async_sessionmaker as maker_for

    from policypilot.retrieval.search import search

    maker = maker_for(app_engine, expire_on_commit=False)
    async with maker() as session:
        await apply_groups(session, ["all"])
        for mode in ("keyword", "vector", "hybrid", "rerank"):
            hits = await search(
                session, "receipts within thirty days", mode=mode, embedder=HashingEmbedder()
            )
            assert hits, f"{mode} returned nothing for a question the corpus answers"
            assert all(hit.rerank_score is None for hit in hits) or mode == "rerank", (
                f"{mode} must not report a rerank score"
            )

        with pytest.raises(ValueError, match="unknown mode"):
            await search(session, "anything", mode="semantic")

"""The HTTP API against a real database, with the real corpus ingested.

These go through the app, not the retrieval functions, so they test the thing
the eval harness and the browser actually talk to: the dependency that applies
the groups, the response shape the contracts froze, and the refusal paths.
"""

from __future__ import annotations

from typing import Annotated

import pytest_asyncio
import yaml
from fastapi import Depends
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker

from policypilot.answer.generate import DemoAnswerer
from policypilot.api.deps import current_groups, get_answerer, scoped_session
from policypilot.api.main import create_app
from policypilot.db.session import apply_groups
from policypilot.ingest import HashingEmbedder, ingest_path, load_acl

EXPENSES = """---
title: Travel and Expense Policy
department: finance
updated_at: 2026-05-02
---

# Travel and Expense Policy

## Receipts

Submit receipts within thirty days. An expense over 75 EUR needs an itemised receipt.
"""

SALARY = """---
title: Salary Bands
department: finance
updated_at: 2026-07-01
---

# Salary Bands

## Engineering bands

Band 6 engineers are paid between 26000 and 40000 EUR each year.
"""


@pytest_asyncio.fixture
async def api(owner_session, app_engine, tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    (docs / "finance").mkdir(parents=True)
    (docs / "finance" / "expenses.md").write_text(EXPENSES, encoding="utf-8")
    (docs / "finance" / "salary-bands.md").write_text(SALARY, encoding="utf-8")

    acl_file = tmp_path / "acl.yaml"
    acl_file.write_text(
        yaml.safe_dump(
            {
                "defaults": {"groups": ["all"]},
                "documents": {"finance/salary-bands.md": ["finance"]},
            }
        ),
        encoding="utf-8",
    )
    users_file = tmp_path / "users.yaml"
    users_file.write_text(
        yaml.safe_dump({"users": {"erin": ["all"], "carol": ["all", "finance"]}}),
        encoding="utf-8",
    )

    await owner_session.execute(text("TRUNCATE documents CASCADE"))
    await owner_session.commit()
    report = await ingest_path(
        owner_session, docs, acl=load_acl(acl_file), embedder=HashingEmbedder()
    )
    assert not report.failures
    await owner_session.commit()

    monkeypatch.setattr(
        "policypilot.api.deps._users",
        lambda: {"erin": ["all"], "carol": ["all", "finance"]},
    )

    app = create_app()

    # The app's own engine is a module-level singleton bound to whichever event
    # loop created it, and it points at the production database. Overriding the
    # dependency gives these tests the test database and this test's loop, and
    # is also how a deployment would swap the connection.
    async def session_for_test(groups: Annotated[list[str], Depends(current_groups)]):
        async with async_sessionmaker(app_engine, expire_on_commit=False)() as session:
            await apply_groups(session, groups)
            yield session

    app.dependency_overrides[scoped_session] = session_for_test

    # Pinned rather than inherited from the environment: these tests assert on
    # the citation contract, which must not change because a machine happens to
    # have LLM_PROVIDER set to something else.
    app.dependency_overrides[get_answerer] = DemoAnswerer
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        yield client


async def test_healthz_needs_no_user(api):
    response = await api.get("/healthz")

    assert response.status_code == 200


async def test_a_request_with_no_user_header_is_refused(api):
    """Not treated as anonymous: a default of `all` would widen access quietly."""
    response = await api.get("/search", params={"q": "receipts"})

    assert response.status_code == 401
    assert "X-User" in response.json()["detail"]


async def test_an_unknown_user_is_refused(api):
    response = await api.get("/search", params={"q": "receipts"}, headers={"X-User": "mallory"})

    assert response.status_code == 401


async def test_search_returns_the_contracted_shape(api):
    response = await api.get(
        "/search",
        params={"q": "receipts within thirty days", "mode": "hybrid"},
        headers={"X-User": "erin"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "hybrid"
    assert body["question"] == "receipts within thirty days"
    assert body["groups"] == ["all"]
    assert isinstance(body["took_ms"], int)
    first = body["results"][0]
    assert set(first) == {
        "chunk_id",
        "document_path",
        "title",
        "heading",
        "content",
        "vector_rank",
        "keyword_rank",
        "fused_score",
        "rerank_score",
    }


async def test_rerank_score_is_null_in_other_modes(api):
    for mode in ("keyword", "vector", "hybrid"):
        body = (
            await api.get(
                "/search", params={"q": "receipts", "mode": mode}, headers={"X-User": "erin"}
            )
        ).json()
        assert all(hit["rerank_score"] is None for hit in body["results"]), mode

    body = (
        await api.get(
            "/search", params={"q": "receipts", "mode": "rerank"}, headers={"X-User": "erin"}
        )
    ).json()
    assert all(hit["rerank_score"] is not None for hit in body["results"])


async def test_an_unknown_mode_is_rejected_before_it_reaches_the_database(api):
    response = await api.get(
        "/search", params={"q": "receipts", "mode": "semantic"}, headers={"X-User": "erin"}
    )

    assert response.status_code == 422


async def test_search_does_not_return_a_document_the_user_may_not_read(api):
    body = (
        await api.get(
            "/search",
            params={"q": "band 6 engineers are paid between", "mode": "rerank", "limit": 50},
            headers={"X-User": "erin"},
        )
    ).json()

    assert all(hit["document_path"] != "finance/salary-bands.md" for hit in body["results"])


async def test_the_same_search_reaches_it_for_a_user_who_may(api):
    body = (
        await api.get(
            "/search",
            params={"q": "band 6 engineers are paid between", "mode": "keyword", "limit": 50},
            headers={"X-User": "carol"},
        )
    ).json()

    assert any(hit["document_path"] == "finance/salary-bands.md" for hit in body["results"])


async def test_ask_answers_with_a_citation(api):
    response = await api.post(
        "/ask",
        json={"question": "How long do I have to submit receipts?"},
        headers={"X-User": "erin"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["found"] is True
    assert body["citations"], "an answer must cite something"
    assert "[chunk:" in body["answer"]
    cited = {citation["chunk_id"] for citation in body["citations"]}
    assert all(f"[chunk:{chunk_id}]" in body["answer"] for chunk_id in cited)
    assert body["groups"] == ["all"]


async def test_ask_refuses_a_question_the_readable_corpus_does_not_answer(api):
    response = await api.post(
        "/ask",
        json={"question": "How do I requisition a helicopter for the Antarctic survey?"},
        headers={"X-User": "erin"},
    )

    body = response.json()
    assert body["found"] is False
    assert body["citations"] == []


async def test_a_restricted_answer_is_refused_the_same_way_as_an_absent_one(api):
    """The two refusals must be indistinguishable, or the refusal itself leaks."""
    absent = (
        await api.post(
            "/ask",
            json={"question": "How do I requisition a helicopter for the Antarctic survey?"},
            headers={"X-User": "erin"},
        )
    ).json()
    restricted = (
        await api.post(
            "/ask",
            json={"question": "What is the pay range for band 6 engineers?"},
            headers={"X-User": "erin"},
        )
    ).json()

    assert restricted["found"] is False
    assert restricted["answer"] == absent["answer"]
    assert restricted["citations"] == []
    assert "26000" not in restricted["answer"]
    assert "salary" not in restricted["answer"].lower()


async def test_the_authorised_user_does_get_the_restricted_answer(api):
    """Otherwise the test above would pass on a system that answers nothing."""
    body = (
        await api.post(
            "/ask",
            json={"question": "What are band 6 engineers paid?"},
            headers={"X-User": "carol"},
        )
    ).json()

    assert body["found"] is True
    assert any(c["document_path"] == "finance/salary-bands.md" for c in body["citations"])


async def test_an_empty_question_is_rejected(api):
    response = await api.post("/ask", json={"question": ""}, headers={"X-User": "erin"})

    assert response.status_code == 422

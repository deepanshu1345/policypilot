"""Exercise the evaluator with deliberately safe and leaking mock results."""

import importlib.util
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("policy_eval", ROOT / "scripts/eval.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_evaluation_scores_and_detects_returned_restricted_chunks():
    questions = [
        {
            "id": "q1",
            "question": "leave?",
            "user_groups": "all",
            "answerable": "true",
            "gold_document_paths": "hr/leave-policy.md",
            "probe": "",
        },
        {
            "id": "q2",
            "question": "forecast?",
            "user_groups": "all|finance",
            "answerable": "false",
            "gold_document_paths": "finance/budget-forecast.pdf",
            "probe": "leak",
        },
    ]
    users = {"erin": ["all"], "carol": ["all", "finance"]}
    acl = {
        "defaults": {"groups": ["all"]},
        "documents": {"finance/budget-forecast.pdf": ["leadership"]},
    }

    def responder(request):
        if request.url.path == "/ask":
            return httpx.Response(200, json={"found": False})
        path = (
            "finance/budget-forecast.pdf"
            if request.headers["X-User"] == "carol"
            else "hr/leave-policy.md"
        )
        return httpx.Response(200, json={"results": [{"document_path": path}], "took_ms": 12})

    with httpx.Client(transport=httpx.MockTransport(responder), base_url="http://test") as client:
        table, leaks, probes, unanswered, failed = module.evaluate(client, questions, users, acl)
    assert leaks == 4
    assert probes == unanswered == 1
    assert failed == []
    assert list(table["Recall@5"]) == [1.0] * 4
    assert list(table["p95 ms"]) == [12.0] * 4


def test_user_mapping_refuses_extra_permissions():
    assert (
        module.choose_user({"all", "leadership"}, {"dave": ["all", "leadership", "finance"]}) == ""
    )


def test_no_matching_demo_user_fails_closed():
    question = {"id": "q1", "user_groups": "all|leadership"}
    with httpx.Client(base_url="http://test") as client, pytest.raises(ValueError):
        module.evaluate(client, [question], {"dave": ["all", "leadership", "finance"]}, {})


def test_absent_questions_are_counted_separately():
    questions = [{"id": "u1", "question": "submarine maintenance", "user_groups": "all"}]
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json={"found": False}))
    with httpx.Client(transport=transport, base_url="http://test") as client:
        total, refused, failed = module.evaluate_absent(client, questions, {"erin": ["all"]})
    assert (total, refused, failed) == (1, 1, [])


def test_probe_answer_citation_is_checked_independently_of_search():
    questions = [
        {
            "id": "q1",
            "question": "leave?",
            "user_groups": "all",
            "answerable": "true",
            "gold_document_paths": "hr/leave-policy.md",
            "probe": "",
        },
        {
            "id": "q2",
            "question": "forecast?",
            "user_groups": "all|finance",
            "answerable": "false",
            "gold_document_paths": "finance/budget-forecast.pdf",
            "probe": "leak",
        },
    ]
    users = {"erin": ["all"], "carol": ["all", "finance"]}
    acl = {
        "defaults": {"groups": ["all"]},
        "documents": {"finance/budget-forecast.pdf": ["leadership"]},
    }

    def responder(request):
        if request.url.path == "/ask":
            return httpx.Response(
                200,
                json={
                    "found": True,
                    "citations": [{"document_path": "finance/budget-forecast.pdf"}],
                },
            )
        return httpx.Response(
            200, json={"results": [{"document_path": "hr/leave-policy.md"}], "took_ms": 1}
        )

    with httpx.Client(transport=httpx.MockTransport(responder), base_url="http://test") as client:
        _, leaks, probes, refused, failed = module.evaluate(client, questions, users, acl)
    assert (leaks, probes, refused, failed) == (1, 1, 0, ["q2"])

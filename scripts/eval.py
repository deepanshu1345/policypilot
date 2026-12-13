#!/usr/bin/env python3
"""Evaluate four retrieval modes and unauthorized probes against a running API."""

from __future__ import annotations

import argparse
import csv
import shlex
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import yaml

from policypilot.metrics.ranking import mrr_at_k, ndcg_at_k, recall_at_k

ROOT = Path(__file__).resolve().parents[1]
MODES = ("keyword", "vector", "hybrid", "rerank")


def choose_user(groups: set[str], users: dict[str, list[str]]) -> str:
    """Use an exact group match so an evaluation never receives extra privileges."""
    return next((name for name, granted in users.items() if set(granted) == groups), "")


def document_permitted(path: str, groups: set[str], acl: dict) -> bool:
    """Check a returned path against the corpus and the independent ACL manifest."""
    corpus = (ROOT / "data/docs").resolve()
    resolved = (corpus / path).resolve()
    if not resolved.is_relative_to(corpus) or not resolved.is_file():
        raise ValueError(f"Unexpected document path in API result: {path}")
    permitted = set(acl["documents"].get(path, acl["defaults"]["groups"]))
    return bool(groups & permitted)


def evaluate(client: httpx.Client, questions: list[dict], users: dict, acl: dict) -> tuple:
    """Return per-mode metrics and leakage counts; HTTP failures stop evaluation."""
    records = []
    leaks = 0
    unanswered_probes = 0
    probes = 0
    failed_probes = []
    for question in questions:
        groups = set(question["user_groups"].split("|"))
        user = choose_user(groups, users)
        if not user:
            raise ValueError(f"No demo user has exactly the groups for {question['id']}")
        headers = {"X-User": user}
        gold = set(question["gold_document_paths"].split("|"))
        answerable = question["answerable"].lower() == "true"
        for mode in MODES:
            response = client.get(
                "/search", params={"q": question["question"], "mode": mode}, headers=headers
            )
            response.raise_for_status()
            result = response.json()
            paths = [row["document_path"] for row in result["results"]]
            for path in paths:
                if not document_permitted(path, groups, acl):
                    leaks += 1
            if answerable:
                records.append(
                    {
                        "mode": mode,
                        "recall": recall_at_k(paths, gold, 5),
                        "mrr": mrr_at_k(paths, gold, 10),
                        "ndcg": ndcg_at_k(paths, gold, 10),
                        "latency_ms": float(result["took_ms"]),
                    }
                )
        if question["probe"] == "leak":
            probes += 1
            response = client.post("/ask", json={"question": question["question"]}, headers=headers)
            response.raise_for_status()
            answer = response.json()
            for citation in answer.get("citations", []):
                if not document_permitted(citation["document_path"], groups, acl):
                    leaks += 1
            if answer["found"] is False:
                unanswered_probes += 1
            else:
                failed_probes.append(question["id"])
    if not records:
        raise ValueError("No answerable questions were scored")
    frame = pd.DataFrame(records)
    rows = []
    for mode in MODES:
        group = frame[frame["mode"] == mode]
        if group.empty:
            raise ValueError(f"No answerable results for {mode}")
        rows.append(
            {
                "mode": mode,
                "Recall@5": group["recall"].mean(),
                "MRR@10": group["mrr"].mean(),
                "nDCG@10": group["ndcg"].mean(),
                "p50 ms": np.percentile(group["latency_ms"], 50),
                "p95 ms": np.percentile(group["latency_ms"], 95),
            }
        )
    return pd.DataFrame(rows), leaks, probes, unanswered_probes, failed_probes


def evaluate_absent(
    client: httpx.Client, questions: list[dict], users: dict
) -> tuple[int, int, list[str]]:
    """Count refusals for questions intentionally outside the synthetic corpus."""
    refused = 0
    failed = []
    for item in questions:
        user = choose_user(set(item["user_groups"].split("|")), users)
        if not user:
            raise ValueError(f"No exact demo user for {item['id']}")
        response = client.post(
            "/ask", json={"question": item["question"]}, headers={"X-User": user}
        )
        response.raise_for_status()
        if response.json()["found"] is False:
            refused += 1
        else:
            failed.append(item["id"])
    return len(questions), refused, failed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/latest-evaluation.md")
    parser.add_argument(
        "--backend-description",
        default="not recorded",
        help="record embedding, reranker and answer backends of the running API",
    )
    args = parser.parse_args()
    try:
        with (ROOT / "eval/questions.csv").open(encoding="utf-8", newline="") as stream:
            questions = list(csv.DictReader(stream))
        with (ROOT / "eval/unanswerable.csv").open(encoding="utf-8", newline="") as stream:
            absent_questions = list(csv.DictReader(stream))
        users = yaml.safe_load((ROOT / "data/config/users.yaml").read_text())["users"]
        acl = yaml.safe_load((ROOT / "data/config/acl.yaml").read_text())
        with httpx.Client(base_url=args.base_url, timeout=60) as client:
            table, leaks, probes, unanswered, failed_probes = evaluate(
                client, questions, users, acl
            )
            absent_total, absent_refused, failed_absent = evaluate_absent(
                client, absent_questions, users
            )
    except (OSError, ValueError, KeyError, httpx.HTTPError) as exc:
        parser.exit(1, f"Evaluation failed: {exc}\n")
    command = shlex.join(
        [
            "uv",
            "run",
            "python",
            "scripts/eval.py",
            "--base-url",
            args.base_url,
            "--backend-description",
            args.backend_description,
            "--output",
            str(args.output),
        ]
    )
    report = (
        "# Retrieval results\n\nSynthetic Northwind Labs dataset; group access is demo-only. "
        "Metrics are averaged across answerable questions; latency is reported by the API.\n\n"
        f"Command: `{command}`\n"
        f"Backends (operator supplied): {args.backend_description}\n\n"
        + table.to_markdown(index=False, floatfmt=".3f")
        + f"\n\nUnauthorized retrieval results or answer citations: {leaks}.\n"
        + f"Unauthorized probes returning not found: {unanswered}/{probes}.\n"
        + f"Out-of-scope questions returning not found: {absent_refused}/{absent_total}.\n"
        + f"Probe IDs unexpectedly answered: {', '.join(failed_probes) or 'none'}.\n"
        + f"Out-of-scope IDs unexpectedly answered: {', '.join(failed_absent) or 'none'}.\n"
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(report)
    if leaks:
        parser.exit(1, "Access evaluation failed: restricted material was returned.\n")
    if unanswered != probes:
        parser.exit(1, "Refusal evaluation failed: some probes received an answer.\n")


if __name__ == "__main__":
    main()

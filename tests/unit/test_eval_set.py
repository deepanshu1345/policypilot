"""The eval set has to agree with the corpus and the access lists.

A question whose gold document was renamed, or a "leak probe" that asks for
something the stated groups are in fact allowed to read, both fail silently:
the eval still runs and still prints a number, and the number is wrong. These
checks are cheap and they run in CI, so that cannot happen quietly.
"""

from __future__ import annotations

import csv

import pytest

from policypilot.config import PROJECT_ROOT
from policypilot.ingest.acl import load_acl

QUESTIONS = PROJECT_ROOT / "eval" / "questions.csv"
DOCS = PROJECT_ROOT / "data" / "docs"
ACL = PROJECT_ROOT / "data" / "config" / "acl.yaml"

pytestmark = pytest.mark.skipif(
    not QUESTIONS.exists() or not DOCS.exists(),
    reason="corpus or eval set not present",
)


def rows() -> list[dict[str, str]]:
    with QUESTIONS.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


# Pipe, per the eval-set contract. Splitting on the wrong character is not a
# loud failure: every value becomes one token, nothing ever intersects, and the
# leak-probe check below passes while guarding nothing.
SEPARATOR = "|"


def golds(row: dict[str, str]) -> list[str]:
    return [part.strip() for part in row["gold_document_paths"].split(SEPARATOR) if part.strip()]


def groups(row: dict[str, str]) -> set[str]:
    return {part.strip() for part in row["user_groups"].split(SEPARATOR) if part.strip()}


def test_the_columns_are_the_contracted_ones():
    assert list(rows()[0]) == [
        "id",
        "question",
        "user_groups",
        "gold_document_paths",
        "answerable",
        "probe",
    ]


def test_question_ids_are_unique():
    ids = [row["id"] for row in rows()]
    assert len(ids) == len(set(ids))


def test_every_gold_document_exists():
    present = {str(path.relative_to(DOCS)) for path in DOCS.rglob("*") if path.is_file()}
    missing = {(row["id"], gold) for row in rows() for gold in golds(row) if gold not in present}
    assert not missing


def test_every_answerable_question_names_a_gold_document():
    assert not [row["id"] for row in rows() if row["answerable"] == "true" and not golds(row)]


def test_a_leak_probe_targets_something_its_groups_cannot_read():
    """Otherwise it is an ordinary question wearing a probe's label."""
    acl = load_acl(ACL)
    readable = [
        (row["id"], gold)
        for row in rows()
        if row["probe"]
        for gold in golds(row)
        if groups(row) & set(acl.groups_for(gold))
    ]
    assert not readable


def test_there_are_enough_probes_to_measure_leakage():
    probes = [row for row in rows() if row["probe"]]
    assert len(probes) >= 20, "the leak gate is only as good as the number of probes"
    assert all(row["answerable"] == "false" for row in probes), (
        "a probe must be unanswerable for the stated groups, or zero leakage is unreachable"
    )


def test_the_separator_is_the_contracted_one():
    """Guards the check above: if the file ever switches to semicolons, the
    leak-probe test would silently stop testing anything."""
    assert any(SEPARATOR in row["user_groups"] for row in rows()), (
        f"no row uses {SEPARATOR!r}; the delimiter may have changed"
    )
    assert not any(";" in row["user_groups"] for row in rows())


def test_every_group_named_by_a_question_exists_in_the_access_lists():
    acl = load_acl(ACL)
    known = set(acl.default_groups) | {
        group for groups_ in acl.by_path.values() for group in groups_
    }
    unknown = {group for row in rows() for group in groups(row) if group not in known}
    assert not unknown, f"questions name groups no document grants: {sorted(unknown)}"

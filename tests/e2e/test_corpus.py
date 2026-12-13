"""Validate the synthetic corpus and its access manifest together."""

from pathlib import Path

import yaml
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "data" / "docs"


def test_corpus_and_access_manifest_are_consistent():
    docs = list(DOCS.rglob("*.md")) + list(DOCS.rglob("*.pdf"))
    acl = yaml.safe_load((ROOT / "data/config/acl.yaml").read_text())
    users = yaml.safe_load((ROOT / "data/config/users.yaml").read_text())["users"]
    assert len(docs) == 40
    assert sum(path.suffix == ".pdf" for path in docs) == 4
    assert acl["defaults"]["groups"] == ["all"]
    assert len(acl["documents"]) == 10
    for path, groups in acl["documents"].items():
        assert (DOCS / path).is_file()
        assert groups and "all" not in groups
        assert all(group.islower() and "," not in group for group in groups)
    assert users["erin"] == ["all"]
    assert "finance" in users["carol"]
    assert not set(users["carol"]) & set(acl["documents"]["finance/budget-forecast.pdf"])
    assert all("all" in groups for groups in users.values())


def test_markdown_metadata_tables_and_pdf_text():
    markdown = list(DOCS.rglob("*.md"))
    assert sum("| --- |" in p.read_text(encoding="utf-8") for p in markdown) >= 8
    assert sum("### " in p.read_text(encoding="utf-8") for p in markdown) >= 5
    for path in markdown:
        content = path.read_text(encoding="utf-8")
        assert content.startswith("---\n")
        metadata = yaml.safe_load(content.split("---\n", 2)[1])
        assert {"title", "department", "updated_at"} <= metadata.keys()
        assert metadata["department"] == path.parent.name
        assert "\n## " in content
    for path in DOCS.rglob("*.pdf"):
        reader = PdfReader(path)
        assert reader.pages and len(reader.pages[0].extract_text()) > 100


def test_question_set_paths_permissions_and_leak_probes():
    import csv

    acl = yaml.safe_load((ROOT / "data/config/acl.yaml").read_text())
    with (ROOT / "eval/questions.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 60
    assert len({row["id"] for row in rows}) == len(rows)
    probes = [row for row in rows if row["probe"] == "leak"]
    assert len(probes) == 20
    for row in rows:
        groups = set(row["user_groups"].split("|"))
        for path in row["gold_document_paths"].split("|"):
            assert (DOCS / path).is_file()
            allowed = set(acl["documents"].get(path, acl["defaults"]["groups"]))
            if row["probe"] == "leak":
                assert row["answerable"] == "false"
                assert not groups & allowed
            else:
                assert row["answerable"] == "true"
                assert groups & allowed

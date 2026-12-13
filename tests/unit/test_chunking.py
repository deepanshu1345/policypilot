"""The chunker: heading paths, overlap, and whole tables."""

from __future__ import annotations

from policypilot.ingest.chunking import chunk_markdown, estimate_tokens, split_blocks

TABLE = """| Band | Minimum | Maximum |
| --- | --- | --- |
| 5 | 18 | 26 |
| 6 | 26 | 40 |
| 7 | 42 | 58 |"""

DOC = f"""# Travel and Expenses

Employees may book their own travel.

## Flights

Economy for flights under six hours.

### Booking class

Business class needs director approval.

## Allowances

The daily allowance is below.

{TABLE}

Submit claims within 30 days.
"""


def test_the_heading_path_is_kept_for_every_chunk():
    chunks = chunk_markdown(DOC)

    headings = {chunk.heading for chunk in chunks}
    assert "Travel and Expenses > Flights" in headings
    assert "Travel and Expenses > Flights > Booking class" in headings
    assert "Travel and Expenses > Allowances" in headings


def test_a_deeper_heading_extends_the_path_and_a_sibling_replaces_it():
    chunks = chunk_markdown(DOC)
    paths = [chunk.heading for chunk in chunks]

    # "Allowances" is a sibling of "Flights", so it must not inherit its path.
    assert "Travel and Expenses > Flights > Allowances" not in paths


def test_a_table_is_never_split_across_chunks():
    chunks = chunk_markdown(DOC, target_tokens=20, overlap_tokens=0)

    holding = [chunk for chunk in chunks if "| Band |" in chunk.content]
    assert len(holding) == 1, "the table must live in exactly one chunk"

    table_chunk = holding[0]
    for row in ("| 5 | 18 | 26 |", "| 6 | 26 | 40 |", "| 7 | 42 | 58 |"):
        assert row in table_chunk.content, "a row was separated from its header"


def test_a_table_over_the_target_size_still_stays_whole():
    big = "| a | b |\n| --- | --- |\n" + "\n".join(f"| {i} | {i * 2} |" for i in range(200))
    chunks = chunk_markdown(f"# Big\n\n{big}\n", target_tokens=50)

    holding = [chunk for chunk in chunks if "| 199 | 398 |" in chunk.content]
    assert len(holding) == 1
    assert "| a | b |" in holding[0].content


def test_a_code_fence_is_not_split_either():
    doc = "# Runbook\n\n```sql\n" + "\n".join(f"select {i};" for i in range(80)) + "\n```\n"
    chunks = chunk_markdown(doc, target_tokens=40)

    holding = [chunk for chunk in chunks if "select 79;" in chunk.content]
    assert len(holding) == 1
    assert "```sql" in holding[0].content


def test_long_prose_is_split_with_overlap():
    body = " ".join(f"Sentence number {i} about the policy." for i in range(120))
    chunks = chunk_markdown(f"# Policy\n\n{body}\n", target_tokens=120, overlap_tokens=30)

    assert len(chunks) > 1
    # The start of a later chunk must appear at the end of the previous one.
    first_words = chunks[1].content.split()[:5]
    assert " ".join(first_words) in chunks[0].content


def test_overlap_does_not_cut_a_sentence_in_half():
    body = " ".join(f"Sentence number {i} about the policy." for i in range(120))
    chunks = chunk_markdown(f"# Policy\n\n{body}\n", target_tokens=120, overlap_tokens=30)

    for chunk in chunks[1:]:
        assert chunk.content[0].isupper(), f"chunk starts mid-sentence: {chunk.content[:40]!r}"


def test_no_chunk_is_empty_and_ords_are_sequential():
    chunks = chunk_markdown(DOC)

    assert chunks, "a document with content must produce chunks"
    assert all(chunk.content.strip() for chunk in chunks)
    assert [chunk.ord for chunk in chunks] == list(range(len(chunks)))
    assert all(chunk.tokens > 0 for chunk in chunks)


def test_an_empty_document_produces_nothing_rather_than_an_empty_chunk():
    assert chunk_markdown("") == []
    assert chunk_markdown("# Heading only\n") == []


def test_a_document_with_no_headings_still_chunks():
    chunks = chunk_markdown("Just a paragraph of policy text.\n")

    assert len(chunks) == 1
    assert chunks[0].heading == ""


def test_prose_after_a_table_is_a_separate_block():
    blocks = split_blocks(DOC)
    table_blocks = [block for block in blocks if "| Band |" in block.text]

    assert len(table_blocks) == 1
    assert table_blocks[0].atomic is True
    assert "Submit claims" not in table_blocks[0].text


def test_token_estimate_is_about_four_characters_each():
    assert estimate_tokens("a" * 400) == 100
    assert estimate_tokens("") == 1


def test_a_single_oversized_paragraph_is_split_rather_than_kept_whole():
    """Regression: splitting only between blocks left one 1100-token chunk."""
    body = " ".join(f"Sentence number {i} about the policy." for i in range(120))
    chunks = chunk_markdown(f"# Policy\n\n{body}\n", target_tokens=120, overlap_tokens=0)

    assert len(chunks) > 1
    assert all(chunk.tokens <= 200 for chunk in chunks), [c.tokens for c in chunks]


def test_chunks_stay_near_the_target_size():
    body = "\n\n".join(
        " ".join(f"Paragraph {p} sentence {s} of the policy." for s in range(20)) for p in range(10)
    )
    chunks = chunk_markdown(f"# Policy\n\n{body}\n", target_tokens=350, overlap_tokens=50)

    assert all(chunk.tokens <= 500 for chunk in chunks), [c.tokens for c in chunks]

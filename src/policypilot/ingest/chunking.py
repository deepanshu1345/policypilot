"""Split a document into retrievable chunks.

Two rules do most of the work:

1. **Split on headings first.** A policy document is already organised by the
   questions people ask of it, so the heading path is the best available
   signal. Each chunk keeps its path ("Travel and Expenses > Flights") because
   that is what makes a citation readable and what the reranker sees.

2. **Never split a Markdown table.** Half a table is worse than useless: the
   header row carries the meaning of every cell, so a chunk holding rows
   without their header is text that looks like data and is not. A table is
   therefore treated as one indivisible block even when it is over the target
   size.

Token counting is `len(text) / 4`, the usual rough ratio for English. A real
tokeniser would be more accurate and would add a model download to the ingest
path for a number that only decides where to cut a paragraph.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$")
TABLE_DIVIDER = re.compile(r"^\s*\|[\s:|-]+\|\s*$")
FENCE = re.compile(r"^\s*```")


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


@dataclass
class Chunk:
    ord: int
    heading: str
    content: str
    tokens: int = 0

    def __post_init__(self) -> None:
        self.tokens = estimate_tokens(self.content)


@dataclass
class _Block:
    """One paragraph, list, table or code fence, with its heading path."""

    heading: str
    text: str
    atomic: bool = False  # a table or code fence: never split, never merged apart

    @property
    def tokens(self) -> int:
        return estimate_tokens(self.text)


@dataclass
class _Section:
    heading_path: list[str] = field(default_factory=list)
    blocks: list[_Block] = field(default_factory=list)


def _heading_path(stack: list[tuple[int, str]]) -> str:
    return " > ".join(title for _, title in stack)


def split_blocks(markdown: str) -> list[_Block]:
    """Walk the document once, tracking the heading stack and atomic blocks."""
    stack: list[tuple[int, str]] = []
    blocks: list[_Block] = []
    buffer: list[str] = []
    in_table = False
    in_fence = False

    def flush(atomic: bool = False) -> None:
        nonlocal buffer
        text = "\n".join(buffer).strip("\n")
        if text.strip():
            blocks.append(_Block(heading=_heading_path(stack), text=text, atomic=atomic))
        buffer = []

    for line in markdown.splitlines():
        if FENCE.match(line):
            if in_fence:
                buffer.append(line)
                flush(atomic=True)
                in_fence = False
            else:
                flush(in_table)
                in_table = False
                buffer.append(line)
                in_fence = True
            continue

        if in_fence:
            buffer.append(line)
            continue

        if match := HEADING.match(line):
            flush(in_table)
            in_table = False
            level = len(match.group(1))
            title = match.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            continue

        is_row = bool(TABLE_ROW.match(line))
        if is_row and not in_table:
            # A table starts here: whatever came before is a separate block.
            flush()
            in_table = True
        elif in_table and not is_row and line.strip():
            # Prose directly after a table ends it.
            flush(atomic=True)
            in_table = False
        elif in_table and not line.strip():
            flush(atomic=True)
            in_table = False
            continue

        if not line.strip() and not in_table:
            flush()
            continue

        buffer.append(line)

    flush(in_table or in_fence)
    return blocks


SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def _split_long_block(block: _Block, target_tokens: int) -> list[_Block]:
    """Break one oversized paragraph on sentence boundaries.

    Splitting only between blocks is not enough: a policy document happily
    contains a single paragraph longer than the whole target size, and left
    alone it becomes one chunk several times too big for the context budget.
    Atomic blocks are exempt -- a table is never cut.
    """
    if block.atomic or block.tokens <= target_tokens:
        return [block]

    sentences = SENTENCE_END.split(block.text)
    pieces: list[_Block] = []
    current: list[str] = []
    current_tokens = 0

    for sentence in sentences:
        sentence_tokens = estimate_tokens(sentence)
        if current and current_tokens + sentence_tokens > target_tokens:
            pieces.append(_Block(heading=block.heading, text=" ".join(current)))
            current = []
            current_tokens = 0
        current.append(sentence)
        current_tokens += sentence_tokens

    if current:
        pieces.append(_Block(heading=block.heading, text=" ".join(current)))
    return pieces or [block]


def _tail_overlap(text: str, overlap_tokens: int) -> str:
    """The last `overlap_tokens` worth of text, cut on a sentence if possible.

    Overlap exists so an answer that straddles a chunk boundary is still fully
    present in one chunk. Cutting mid-sentence would defeat that, so the cut
    moves to the nearest sentence end.
    """
    if overlap_tokens <= 0:
        return ""
    chars = overlap_tokens * 4
    tail = text[-chars:] if len(text) > chars else text
    sentence = re.search(r"(?<=[.!?])\s+", tail)
    return tail[sentence.end() :].strip() if sentence else tail.strip()


def chunk_markdown(
    markdown: str, *, target_tokens: int = 350, overlap_tokens: int = 50
) -> list[Chunk]:
    """Chunk a Markdown document, keeping heading paths and whole tables."""
    chunks: list[Chunk] = []
    current: list[str] = []
    current_heading = ""
    current_tokens = 0

    def emit() -> None:
        nonlocal current, current_tokens
        text = "\n\n".join(part for part in current if part.strip()).strip()
        if text:
            chunks.append(Chunk(ord=len(chunks), heading=current_heading, content=text))
        current = []
        current_tokens = 0

    blocks = [
        piece
        for block in split_blocks(markdown)
        for piece in _split_long_block(block, target_tokens)
    ]

    for block in blocks:
        starting_new_heading = block.heading != current_heading

        if starting_new_heading and current:
            emit()
        current_heading = block.heading

        # An atomic block that does not fit goes in a chunk of its own rather
        # than being cut in half.
        if block.atomic and current_tokens + block.tokens > target_tokens:
            if current:
                emit()
                current_heading = block.heading
            current = [block.text]
            current_tokens = block.tokens
            emit()
            current_heading = block.heading
            continue

        if current_tokens + block.tokens > target_tokens and current:
            carried = _tail_overlap("\n\n".join(current), overlap_tokens)
            emit()
            current_heading = block.heading
            if carried:
                current = [carried]
                current_tokens = estimate_tokens(carried)

        current.append(block.text)
        current_tokens += block.tokens

    emit()
    return [Chunk(ord=i, heading=c.heading, content=c.content) for i, c in enumerate(chunks)]

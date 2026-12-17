"""What a retriever hands back.

One shape for every mode, so the API serialiser and the eval do not each have
to know which retriever produced a row. Fields a mode did not compute stay
`None` rather than 0: "the keyword retriever never saw this chunk" and "the
keyword retriever ranked it worst" are different facts, and a 0 would conflate
them in both the debug page and the eval.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class Retrieved:
    chunk_id: int
    document_id: int
    document_path: str
    document_title: str
    heading: str
    content: str
    vector_rank: int | None = None
    keyword_rank: int | None = None
    fused_score: float | None = None
    rerank_score: float | None = None
    coverage: float | None = None

    @property
    def citation(self) -> str:
        """How this chunk is referred to in an answer."""
        return f"{self.document_path}#{self.heading}" if self.heading else self.document_path

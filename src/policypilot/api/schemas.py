"""The response shapes, exactly as the frozen contracts describe them."""

from __future__ import annotations

from pydantic import BaseModel, Field


class SearchHit(BaseModel):
    chunk_id: int
    document_path: str
    title: str
    heading: str
    content: str
    vector_rank: int | None = None
    keyword_rank: int | None = None
    fused_score: float | None = None
    rerank_score: float | None = None


class SearchResponse(BaseModel):
    mode: str
    question: str
    groups: list[str]
    took_ms: int
    results: list[SearchHit]


class Citation(BaseModel):
    chunk_id: int
    document_path: str
    title: str
    heading: str


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class AskResponse(BaseModel):
    answer: str
    found: bool
    citations: list[Citation]
    dropped_sentences: int
    groups: list[str]
    took_ms: int = 0

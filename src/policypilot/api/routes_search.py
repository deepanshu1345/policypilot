"""`GET /search`: the retrieval debug endpoint, and what the eval measures.

It returns the ranks each retriever gave a chunk, which is the only way to see
*why* a result is where it is. The eval uses the same endpoint in all four
modes, so a claim that reranking beats keyword search is measured through the
same code path a user's question takes.
"""

from __future__ import annotations

import time
from typing import Annotated, Literal

from fastapi import APIRouter, Query

from policypilot.api.deps import Groups, Session
from policypilot.api.schemas import SearchHit, SearchResponse
from policypilot.config import settings
from policypilot.retrieval.search import search

router = APIRouter(tags=["search"])

Mode = Literal["keyword", "vector", "hybrid", "rerank"]


@router.get("/search", response_model=SearchResponse)
async def search_endpoint(
    session: Session,
    groups: Groups,
    q: Annotated[str, Query(min_length=1, max_length=2000)],
    mode: Mode = "rerank",
    limit: Annotated[int, Query(ge=1, le=100)] = settings.rerank_top_k,
) -> SearchResponse:
    started = time.perf_counter()
    hits = await search(session, q, mode=mode, limit=limit)
    return SearchResponse(
        mode=mode,
        question=q,
        groups=groups,
        took_ms=int((time.perf_counter() - started) * 1000),
        results=[
            SearchHit(
                chunk_id=hit.chunk_id,
                document_path=hit.document_path,
                title=hit.document_title,
                heading=hit.heading,
                content=hit.content,
                vector_rank=hit.vector_rank,
                keyword_rank=hit.keyword_rank,
                fused_score=hit.fused_score,
                rerank_score=hit.rerank_score,
            )
            for hit in hits
        ],
    )

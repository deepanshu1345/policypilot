"""`POST /ask`: retrieve, answer, validate.

`found: false` deliberately means the same thing whether the corpus does not
cover the question or the only document that answers it is one this user may
not read. Distinguishing the two would leak the document's existence, which is
the part of a permission system that is easiest to get wrong: "you are not
allowed to see the layoff plan" is itself the disclosure.
"""

from __future__ import annotations

import time

from fastapi import APIRouter

from policypilot.answer.generate import AnswerError, answer_question
from policypilot.api.deps import Answerer, Groups, Session
from policypilot.api.schemas import AskRequest, AskResponse, Citation
from policypilot.config import settings
from policypilot.retrieval.search import search

router = APIRouter(tags=["ask"])


@router.post("/ask", response_model=AskResponse)
async def ask(
    request: AskRequest, session: Session, groups: Groups, answerer: Answerer
) -> AskResponse:
    started = time.perf_counter()

    candidates = await search(session, request.question, mode="rerank", limit=settings.rerank_top_k)

    try:
        result = await answer_question(request.question, candidates, answerer=answerer)
    except AnswerError as error:
        # The provider is down. Say nothing rather than answer unsupported.
        from fastapi import HTTPException, status

        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"the answer provider is unavailable: {error}",
        ) from error

    return AskResponse(
        answer=result.answer,
        found=result.found,
        citations=[
            Citation(
                chunk_id=citation.chunk_id,
                document_path=citation.document_path,
                title=citation.document_title,
                heading=citation.heading,
            )
            for citation in result.citations
        ],
        dropped_sentences=result.dropped_sentences,
        groups=groups,
        took_ms=int((time.perf_counter() - started) * 1000),
    )

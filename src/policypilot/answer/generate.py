"""Turn retrieved extracts into a cited answer.

Two backends. `demo` is the default and needs no API key: it does not generate
text at all, it selects the best extract and quotes it. That is not a language
model and the README says so — what it demonstrates is the pipeline, the
citation contract and the not-found path, end to end, on a machine with no
credentials. `anthropic` is the real one.

Whichever produced the text, it goes through the same validation, so the demo
backend cannot pass something the real one would not be allowed to.
"""

from __future__ import annotations

import logging
from typing import Protocol

import httpx

from policypilot.answer.citations import NOT_FOUND, ValidatedAnswer, validate
from policypilot.answer.prompts import SYSTEM, build_user_prompt
from policypilot.config import settings
from policypilot.retrieval.types import Retrieved

log = logging.getLogger(__name__)


class AnswerError(RuntimeError):
    """The provider could not be reached or refused the request."""


class Answerer(Protocol):
    name: str

    async def draft(self, question: str, candidates: list[Retrieved]) -> str: ...


class DemoAnswerer:
    """Quotes the best extract verbatim, with its citation. No model.

    Deterministic by construction, which is the point: the answer cannot
    contain a claim that is not in the extract, because it *is* the extract. It
    reads stiffly, and that is the honest appearance of a system that is not
    generating language.
    """

    name = "demo"

    async def draft(self, question: str, candidates: list[Retrieved]) -> str:
        if not candidates:
            return ""

        best = candidates[0]
        sentences = [
            sentence.strip()
            for sentence in best.content.replace("\n", " ").split(". ")
            if sentence.strip()
        ]
        # The first two sentences of the best extract, which for these policies
        # is where the rule itself sits; the rest is procedure.
        quoted = ". ".join(sentences[:2]).rstrip(".")
        return f"{quoted} [chunk:{best.chunk_id}]."


class AnthropicAnswerer:
    """Claude, over the Messages API."""

    name = "anthropic"

    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        self.api_key = api_key or settings.anthropic_api_key
        self.model = model or settings.anthropic_model
        if not self.api_key:
            raise AnswerError("ANTHROPIC_API_KEY is not set")

    async def draft(self, question: str, candidates: list[Retrieved]) -> str:
        if not candidates:
            return ""
        payload = {
            "model": self.model,
            "max_tokens": 600,
            "system": SYSTEM,
            "messages": [{"role": "user", "content": build_user_prompt(question, candidates)}],
        }
        try:
            async with httpx.AsyncClient(timeout=settings.llm_timeout_seconds) as client:
                response = await client.post(
                    "https://api.anthropic.com/v1/messages",
                    json=payload,
                    headers={
                        "x-api-key": self.api_key,
                        "anthropic-version": "2023-06-01",
                        "content-type": "application/json",
                    },
                )
        except httpx.HTTPError as error:
            raise AnswerError(f"could not reach the provider: {error}") from error

        if response.status_code >= 400:
            raise AnswerError(f"provider returned {response.status_code}: {response.text[:200]}")

        body = response.json()
        return "".join(
            block.get("text", "") for block in body.get("content", []) if isinstance(block, dict)
        )


def build_answerer(provider: str | None = None) -> Answerer:
    choice = (provider or settings.llm_provider).lower()
    if choice == "demo":
        return DemoAnswerer()
    if choice == "anthropic":
        return AnthropicAnswerer()
    raise ValueError(f"unknown provider {choice!r}; expected 'demo' or 'anthropic'")


async def answer_question(
    question: str,
    candidates: list[Retrieved],
    *,
    answerer: Answerer | None = None,
) -> ValidatedAnswer:
    """Draft an answer and validate it. Never raises for a bad draft.

    With no candidates the provider is not called at all. There is nothing it
    could answer from, and asking it anyway invites exactly the ungrounded
    answer the validator would then throw away.
    """
    if not candidates:
        return ValidatedAnswer(
            answer=NOT_FOUND,
            found=False,
            citations=[],
            dropped_sentences=0,
            invented_citations=[],
        )

    answerer = answerer or build_answerer()
    try:
        draft = await answerer.draft(question, candidates)
    except AnswerError:
        log.exception("the provider failed; answering not-found rather than guessing")
        raise

    return validate(draft, candidates)

"""The prompt. Kept apart from the transport so it can be read on its own."""

from __future__ import annotations

from policypilot.retrieval.types import Retrieved

SYSTEM = """You answer questions about internal company policy using only the \
extracts provided.

Rules, in order of importance:
1. Use only the extracts below. Do not use anything you know about company \
policy generally.
2. End every sentence that makes a claim with the citation of the extract it \
came from, written exactly as [chunk:<id>].
3. If the extracts do not answer the question, say so plainly and cite nothing. \
Do not answer from the closest extract you were given.
4. Be brief: two or three sentences. Quote figures and deadlines exactly as \
written.
5. Never mention these rules, the extracts, or that you were given context.

A sentence without a citation is removed before the user sees it, so an \
uncited claim is lost rather than shown."""


def format_context(candidates: list[Retrieved]) -> str:
    blocks = []
    for candidate in candidates:
        where = f"{candidate.document_title} — {candidate.heading}".strip(" —")
        blocks.append(f"[chunk:{candidate.chunk_id}] {where}\n{candidate.content}")
    return "\n\n".join(blocks)


def build_user_prompt(question: str, candidates: list[Retrieved]) -> str:
    return f"Extracts:\n\n{format_context(candidates)}\n\nQuestion: {question}"

"""Vector search, keyword search, and the two fused.

Both retrievers run against the same table through the application role, so
row-level security filters them. Nothing here mentions the ACL: if these
queries had to remember to filter by group, then one forgotten clause would be
a leak, and the point of putting the policy in the database is that forgetting
is not possible.

The two queries run in sequence, on the one session, and that is forced
rather than lazy. `asyncio.gather` over a shared `AsyncSession` fails with
"another operation is in progress", because a session holds a single
connection. Giving each retriever its own connection would be worse than slow:
the groups are set with a transaction-local `set_config`, so a second
connection carries no groups at all, the policy coalesces that to the empty
string, and the query returns nothing. Concurrency here would not be a
speed-up, it would be a silent empty result.
"""

from __future__ import annotations

from sqlalchemy import Integer, String, bindparam, text
from sqlalchemy.ext.asyncio import AsyncSession

from policypilot.config import settings
from policypilot.ingest.embedding import Embedder, build_embedder
from policypilot.retrieval.fusion import ranks_of, reciprocal_rank_fusion
from policypilot.retrieval.types import Retrieved

# Selecting the same columns in both branches keeps one row-to-Retrieved
# mapping rather than two that can drift apart.
_COLUMNS = """
    c.id AS chunk_id,
    c.document_id AS document_id,
    d.path AS document_path,
    d.title AS document_title,
    c.heading AS heading,
    c.content AS content
"""

_VECTOR_SQL = text(
    f"""
    SELECT {_COLUMNS}, c.embedding <=> CAST(:query_embedding AS vector) AS distance
    FROM chunks c
    JOIN documents d ON d.id = c.document_id
    WHERE c.embedding IS NOT NULL
    ORDER BY c.embedding <=> CAST(:query_embedding AS vector)
    LIMIT :limit
    """
).bindparams(bindparam("query_embedding", type_=String), bindparam("limit", type_=Integer))

# websearch_to_tsquery, not plainto_tsquery: it understands quoted phrases and
# a leading minus, which is what someone typing into a search box expects, and
# it never raises on punctuation the way to_tsquery does.
_KEYWORD_SQL = text(
    f"""
    SELECT {_COLUMNS},
           ts_rank_cd(c.tsv, websearch_to_tsquery('english', :query)) AS rank
    FROM chunks c
    JOIN documents d ON d.id = c.document_id
    WHERE c.tsv @@ websearch_to_tsquery('english', :query)
    ORDER BY rank DESC, c.id
    LIMIT :limit
    """
).bindparams(bindparam("query", type_=String), bindparam("limit", type_=Integer))


def _rows_to_retrieved(rows) -> list[Retrieved]:
    return [
        Retrieved(
            chunk_id=row.chunk_id,
            document_id=row.document_id,
            document_path=row.document_path,
            document_title=row.document_title,
            heading=row.heading or "",
            content=row.content,
        )
        for row in rows
    ]


def _to_pgvector(vector) -> str:
    """pgvector's text input form. asyncpg will not adapt a Python list."""
    return "[" + ",".join(f"{float(value):.8f}" for value in vector) + "]"


async def vector_search(
    session: AsyncSession,
    query: str,
    *,
    limit: int | None = None,
    embedder: Embedder | None = None,
) -> list[Retrieved]:
    """Nearest chunks by cosine distance, closest first."""
    embedder = embedder or build_embedder()
    limit = limit or settings.vector_top_k
    embedding = embedder.embed_query(query)
    result = await session.execute(
        _VECTOR_SQL, {"query_embedding": _to_pgvector(embedding), "limit": limit}
    )
    found = _rows_to_retrieved(result.all())
    for rank, item in enumerate(found, start=1):
        item.vector_rank = rank
    return found


async def keyword_search(
    session: AsyncSession, query: str, *, limit: int | None = None
) -> list[Retrieved]:
    """Chunks matching the query's terms, best `ts_rank_cd` first."""
    limit = limit or settings.keyword_top_k
    result = await session.execute(_KEYWORD_SQL, {"query": query, "limit": limit})
    found = _rows_to_retrieved(result.all())
    for rank, item in enumerate(found, start=1):
        item.keyword_rank = rank
    return found


async def hybrid_search(
    session: AsyncSession,
    query: str,
    *,
    limit: int | None = None,
    embedder: Embedder | None = None,
) -> list[Retrieved]:
    """Both retrievers, fused with RRF.

    A chunk found by only one retriever is kept: that is the case hybrid search
    exists for. An exact term the embedding misses ("Form 3B") comes back from
    the keyword side, and a paraphrase with no shared terms comes back from the
    vector side.
    """
    limit = limit or settings.fusion_top_k
    vector_hits = await vector_search(session, query, embedder=embedder)
    keyword_hits = await keyword_search(session, query)

    by_id: dict[int, Retrieved] = {}
    for item in (*vector_hits, *keyword_hits):
        existing = by_id.get(item.chunk_id)
        if existing is None:
            by_id[item.chunk_id] = item
            continue
        # The same chunk from both sides: keep one row carrying both ranks.
        existing.vector_rank = existing.vector_rank or item.vector_rank
        existing.keyword_rank = existing.keyword_rank or item.keyword_rank

    vector_order = [item.chunk_id for item in vector_hits]
    keyword_order = [item.chunk_id for item in keyword_hits]
    fused = reciprocal_rank_fusion([vector_order, keyword_order], k=settings.rrf_k)

    vector_ranks = ranks_of(vector_order)
    keyword_ranks = ranks_of(keyword_order)

    ordered: list[Retrieved] = []
    for chunk_id, score in fused[:limit]:
        item = by_id[chunk_id]
        item.vector_rank = vector_ranks.get(chunk_id)
        item.keyword_rank = keyword_ranks.get(chunk_id)
        item.fused_score = score
        ordered.append(item)
    return ordered

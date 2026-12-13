# PolicyPilot

Question answering over company policy documents that only answers from
documents the asking user is allowed to read, with citations and a measured
retrieval test set.

> Status: in progress. Real run instructions, the architecture diagram and
> measured results land with the documentation task.

## Why

A plain RAG bot over internal documents makes one problem worse: it will quote
a restricted document — salary bands, a layoff plan, an incident report — to
anyone who asks. PolicyPilot pushes the permission check into the database
query, so a chunk the user may not read is never retrieved and can never reach
the model.

The dataset in `data/docs` is **synthetic**: a fictional company written for
this project. No real policies.

## Stack

Python 3.12, FastAPI, PostgreSQL 16 with pgvector, hybrid retrieval (pgvector
HNSW + Postgres full-text, merged with Reciprocal Rank Fusion) and a
cross-encoder reranker. Permissions are enforced with Postgres row-level
security. Tests run with no model download and no API keys.

## License

MIT

# PolicyPilot

Target roles: Data / Integrations Engineer (Python), RAG roles (Ericsson RAG Retrieval, Allianz AI Generalist), Citi Python Applications
One line: a question-answering service over company documents that only answers from documents the asking user is allowed to read, with citations and a measured retrieval test set.

## 1. Problem

Employees can't find answers in scattered HR, IT, finance and security policies. A simple RAG bot makes this worse in one way: it can quote a restricted document (salary bands, an incident report) to anyone who asks. PolicyPilot enforces permissions inside the database query, so a restricted chunk can never reach the model.

## 2. Scope of version 1

In scope:
- Ingest Markdown and PDF documents with an access list (groups) per document.
- Chunking, local embeddings, Postgres full-text index.
- Hybrid search (vector + keyword) merged with Reciprocal Rank Fusion, then a cross-encoder reranker.
- Permission filter enforced by Postgres row-level security.
- Answer with citations, or "I can't find this in documents you can access".
- An evaluation set, an ablation table and a leakage test, computed with Pandas and NumPy.

Out of scope: SSO, Confluence/SharePoint connectors, a chat UI beyond a simple page.

## 3. Stack (decided)

| Part | Choice |
|------|--------|
| API | FastAPI |
| DB | PostgreSQL 16 with pgvector (`pgvector/pgvector:pg16` image) |
| Keyword search | Postgres `tsvector` + `ts_rank_cd`, GIN index |
| Vector index | pgvector HNSW, cosine |
| Embeddings | `BAAI/bge-small-en-v1.5` via sentence-transformers (local, free, 384 dims) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` (local) |
| PDF parsing | `pypdf` |
| Answer LLM | Claude by default, OpenAI fallback, FakeLLM in tests |
| Evaluation | Pandas, NumPy, results written to Markdown tables |
| Access control | Postgres row-level security (RLS) using a session variable for the user's groups |

## 4. Architecture

```mermaid
flowchart LR
  D[Docs: md/pdf + acl.yaml] --> I[Ingest: parse, chunk, embed]
  I --> P[(Postgres: documents, chunks, embeddings, tsvector, RLS)]
  U[User + groups] --> Q[POST /ask]
  Q -->|SET app.groups| P
  P -->|vector top 30| F[RRF fusion]
  P -->|keyword top 30| F
  F --> R[Cross-encoder rerank top 8]
  R --> L[LLM answer with citations]
  L --> U
```

## 5. Data model

- `documents(id, title, path, department, acl text[], updated_at, checksum)`
- `chunks(id, document_id, ord, heading, content, tokens, embedding vector(384), tsv tsvector, acl text[])`
- RLS policy on `chunks`: `USING (acl && string_to_array(current_setting('app.groups'), ','))`
- The API connects as a non-owner role, so RLS can't be bypassed. Every request runs `SET LOCAL app.groups = '...'` inside its transaction.

## 6. Core logic

### 6.1 Ingestion
1. Read `acl.yaml` (doc path → groups, e.g. `[all]`, `[hr]`, `[finance, leadership]`).
2. Parse Markdown by headings, PDFs page by page.
3. Chunk to about 350 tokens with 50 token overlap, never splitting mid-table. Keep the heading path as `heading`.
4. Skip unchanged documents using a checksum, so re-ingest is incremental.
5. Embed in batches of 64 and store with the tsvector.

### 6.2 Retrieval
1. Vector search: top 30 by cosine.
2. Keyword search: top 30 by `ts_rank_cd` using `websearch_to_tsquery`.
3. Reciprocal Rank Fusion: `score = Σ 1/(60 + rank)`. Take the top 20.
4. Rerank with the cross-encoder and keep the top 8.
5. If the best rerank score is below a threshold, return "not found" without calling the LLM.

### 6.3 Answering
- The prompt includes only the reranked chunks, each with an id.
- The model must cite chunk ids for every claim. The output is checked against the provided ids.
- Uncited sentences are dropped. If nothing remains, answer "not found".

## 7. Dataset

Create a fictional company, "Northwind Labs", with about 40 policy documents written for this project: leave policy, travel and expense, laptop and security policy, incident response, salary bands (finance-only), a layoff plan draft (leadership-only), on-call rules (engineering), and so on. Mark it clearly in the README as a synthetic dataset. About 25% of documents are restricted.

Eval files (`eval/questions.csv`):
- 60 questions, each with `question, user_groups, gold_document_ids, answerable(bool)`.
- 20 of them are "leak probes": a user without access asks about a restricted document. The correct result is zero restricted chunks retrieved and a "not found" answer.

## 8. Evaluation (Pandas + NumPy)

`scripts/eval.py` runs four retrieval setups:
1. keyword only
2. vector only
3. hybrid (RRF)
4. hybrid + rerank

For each it computes, per question and on average:
- Recall@5, MRR@10, nDCG@10 (implemented with NumPy, with unit tests against hand-worked examples)
- p50/p95 retrieval latency

Plus:
- Leakage: number of restricted chunks returned to unauthorised users across all queries. It must be 0, and the test fails CI otherwise.
- Answer check on 20 answerable questions: is the gold document cited? Optionally use an LLM judge, reported separately.

Output: `docs/results.md` with the ablation table, made from a Pandas DataFrame (`df.to_markdown()`).

## 9. API

- `POST /ingest` (admin)
- `POST /ask` with `{question}`; the user comes from header `X-User` mapped to groups in `users.yaml` (demo auth, stated as such)
- `GET /search?q=` returns the retrieved chunks with scores, for debugging
- `GET /` a single page to ask questions as different demo users

## 10. Tests

- Chunker: overlap, heading preservation, no empty chunks.
- RLS: a direct SQL query as the app role with `app.groups='engineering'` returns no finance chunks.
- Metrics: recall/MRR/nDCG against hand-calculated cases.
- Fusion: RRF ordering on a small fixed example.
- API: "not found" path, citation validation that drops invented ids.

## 11. One-day build plan

| Hours | Work |
|-------|------|
| 0-1 | Repo, compose with pgvector, schema, RLS policy, app DB role |
| 1-2.5 | Write the 40 synthetic documents + acl.yaml (use an LLM to draft them, then edit) |
| 2.5-4 | Ingestion: parse, chunk, embed, tsvector, with tests |
| 4-5.5 | Vector search, keyword search, RRF, reranker |
| 5.5-6.5 | `/ask` with citations and the not-found path |
| 6.5-8 | questions.csv (60 questions incl. 20 leak probes), metric functions with tests |
| 8-9 | eval.py ablation, results.md |
| 9-10 | README, simple page, GIF |

## 12. Resume bullets (fill in only measured numbers)

- Built PolicyPilot, a document Q&A service with hybrid search (pgvector + Postgres full-text, merged with Reciprocal Rank Fusion) and a cross-encoder reranker, answering only with cited sources.
- Enforced document permissions with Postgres row-level security, so restricted text never reaches the model. 0 leaks across [measured N] unauthorised test queries.
- Measured retrieval on a 60-question test set with Pandas and NumPy. Reranking raised Recall@5 from [measured A] to [measured B] and MRR from [measured C] to [measured D].

## 13. Interview prep

1. Why hybrid search instead of only vectors? When does keyword search win?
2. How does RRF work, and why k = 60?
3. Why filter permissions in the database instead of after retrieval?
4. What is the difference between a bi-encoder and a cross-encoder?
5. How did you pick chunk size, and what would you try next?
6. What does MRR measure that Recall@5 doesn't?
7. How would you keep the index fresh when documents change daily?

## 14. Stretch goals

- Query rewriting for vague questions.
- Per-department analytics on unanswered questions (to find documentation gaps).
- Google Drive connector.

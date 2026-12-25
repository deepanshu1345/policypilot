# PolicyPilot

PolicyPilot is a document question-answering demo that retrieves fictional Northwind Labs policies using PostgreSQL row-level security, hybrid search and cited answers.

The corpus contains 40 synthetic documents (36 Markdown and 4 PDFs), ten restricted documents and 60 labeled questions. In the default offline demo, a hashing embedder and lexical reranker replace downloaded models, and an extractive answerer quotes text rather than generating it. The optional model backend is a separate configuration and has not been evaluated in the published ablation.

**Demo identity is not authentication.** Anyone who can call the API can select a demo user via `X-User`. Do not use this setup to protect real documents. The names, policies and amounts are fictional.

## What it looks like

The same question, asked by two demo users. Carol is in finance and gets a cited answer; Erin holds only the all-staff group and gets a refusal, because the salary document never leaves the database for her.

| Carol (finance) | Erin (all staff) |
| --- | --- |
| ![Carol gets the salary band with a citation](docs/access-allowed.png) | ![Erin is told it is not in her documents](docs/access-denied.png) |

To reproduce either view, open `http://127.0.0.1:8011/?user=carol&q=What+is+the+S2+salary+planning+band%3F` (or `user=erin`) once the server is running.

## How it works

```mermaid
flowchart LR
    A[Policy documents and ACL] --> B[Parse, chunk and embed]
    B --> C[(PostgreSQL: documents, chunks, RLS)]
    U[Demo user and question] --> API[FastAPI]
    API -->|Transaction-local groups| C
    C --> K[Keyword candidates]
    C --> V[Vector candidates]
    K --> F[Reciprocal rank fusion]
    V --> F
    F --> R[Reranker]
    R --> L[Answer with checked citations]
    L --> U
```

Access control lives in the database, not the application: each request sets the user's groups with a transaction-local `set_config`, and a row-level security policy filters every chunk query by them. A request that forgets to set groups reads nothing. More detail in [architecture](docs/architecture.md).

## Results

From [the latest bounded evaluation](docs/v1-evaluation.md), 60 labelled questions against the 40-document corpus, offline backends:

| Mode | Recall@5 | MRR@10 | nDCG@10 |
| --- | --- | --- | --- |
| keyword | 0.975 | 0.871 | 0.898 |
| vector | 0.950 | 0.825 | 0.856 |
| hybrid | 0.975 | 0.929 | 0.947 |
| rerank | 0.725 | 0.725 | 0.725 |

- Unauthorized retrieval results or citations: **0**.
- Restricted probes refused: 18 of 20. Out-of-scope questions refused: 6 of 6.
- Hybrid fusion improves ranking over either retriever alone (MRR@10 0.929 vs 0.871 and 0.825); it does not improve Recall@5 over keyword search on this corpus.

## Limitations

- **Two restricted probes are answered** (q049, q056). Neither leaks restricted text; each is answered from a permitted document. The answer may still be irrelevant, which citation validation does not catch, since it checks cited IDs rather than whether the answer addresses the question.
- **The rerank mode refuses too often.** Its coverage gate trades answerable-question recall for safer refusals, which is why its Recall@5 drops to 0.725. Choosing that threshold means trading one failure for the other; the sweep is in [results](docs/results.md).
- **The default backends are stand-ins.** A hashing embedder and lexical reranker replace downloaded models, and the answerer quotes extracts rather than generating. These numbers say nothing about real embedding or LLM quality.
- **Small, synthetic dataset.** 40 documents and 60 questions are enough to catch regressions, not to claim general retrieval quality.
- **Demo identity is not authentication**, as noted above.

## What I would do next

1. Run the same evaluation with the real embedding model and cross-encoder (`make models`) and publish both sets of numbers side by side.
2. Add an answer-relevance check alongside citation validation, so an answer from the wrong but permitted document is caught.
3. Replace the `X-User` header with real authentication (OIDC) that maps identity-provider groups to ACL groups.
4. Grow the evaluation set with real-shaped questions and paraphrases before tuning the reranker threshold any further.

## Run locally

Requirements: Python 3.12, `uv`, Docker with Compose, and Git.

```sh
uv sync
docker compose up -d db
uv run alembic upgrade head
uv run python scripts/ingest.py
uv run uvicorn policypilot.api.main:app --port 8011
```

Open http://127.0.0.1:8011/ and choose a demo user. PostgreSQL is exposed locally on port 55433. Leave the server running in one terminal and use another for tests or evaluation:

```sh
uv run pytest -q
uv run python scripts/check_leakage.py
uv run python scripts/eval.py --base-url http://127.0.0.1:8011 --backend-description 'hashing embeddings; lexical reranker; demo answerer'
```

The evaluation writes `docs/latest-evaluation.md` and exits nonzero if restricted content is returned or a restricted probe gets an answer rather than the dataset's expected refusal. An answer based only on permitted content is not a restricted-data leak, but it can still be irrelevant. See [the latest bounded evaluation](docs/v1-evaluation.md): two of 20 restricted probes received answers instead of the expected refusal, while no unauthorized results or citations were observed. Citation validation checks cited IDs, not whether an answer actually addresses the question.

The application role is a non-owner subject to row-level security. Tests use a separate disposable database; do not set `TEST_DATABASE_NAME` to a database containing data you need. The direct RLS security check fails if its test is skipped.

See [architecture](docs/architecture.md), [evaluation method](docs/evaluation.md), [local RLS check](docs/rls-check.md), and [project specification](docs/spec.md).

## License

MIT

# PolicyPilot

PolicyPilot is a document question-answering demo that retrieves fictional Northwind Labs policies using PostgreSQL row-level security, hybrid search and cited answers.

The corpus contains 40 synthetic documents (36 Markdown and 4 PDFs), ten restricted documents and 60 labeled questions. In the default offline demo, a hashing embedder and lexical reranker replace downloaded models, and an extractive answerer quotes text rather than generating it. The optional model backend is a separate configuration and has not been evaluated in the published ablation.

**Demo identity is not authentication.** Anyone who can call the API can select a demo user via `X-User`. Do not use this setup to protect real documents. The names, policies and amounts are fictional.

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

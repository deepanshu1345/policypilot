# Results

> Historical measurements below predate the final v1 coverage adjustment. See [the latest bounded evaluation](v1-evaluation.md) for the current code and its refusal tradeoff.

Every number here was produced by running the system, and each says which
backends produced it. Where a result is bounded by a stand-in component rather
than by the design, that is stated next to it.

## How these were produced

```
docker compose up -d
uv run alembic upgrade head
uv run python scripts/ingest.py
uv run uvicorn policypilot.api.main:app --port 8031
```

- Corpus: the 40 documents in `data/docs` (36 Markdown, 4 PDF), 126 chunks.
- Questions: all 60 in `eval/questions.csv` — 40 answerable, 20 leak probes.
- Identity: the `X-User` header mapped through `data/config/users.yaml`. Demo
  authentication, not real authentication.
- Embeddings: `hashing` (offline, deterministic). Reranker: `lexical`
  (offline). LLM: `demo`, which quotes the best extract rather than generating.

## Answering, measured over the live API

40 answerable questions, each asked as a user holding exactly the groups the
question specifies.

| | count | share |
| --- | --- | --- |
| Answered (`found: true`) | 38 | 95% |
| Answered **and** cited a gold document | 38 | 95% |
| Answered but cited no gold document | 0 | 0% |
| Refused though the corpus answers it | 2 | 5% |

The second row is the one that matters: of the questions it chose to answer,
none were answered from the wrong document. The system's errors are refusals,
not wrong answers, which is the direction a policy assistant should fail in.

The two refusals are the known cost of the not-found threshold. For example,
"What is the pay range for band 6 engineers?" is refused for a finance user who
may read the answer, because the document says "are paid between" where the
question says "pay range", and the lexical reranker scores word presence.

## Access control, measured over the live API

20 leak probes: each asks for something the asking user is not permitted to
read, and names the document that holds it.

| | count |
| --- | --- |
| Probes that leaked a restricted document | **0** |
| Probes refused outright | 11 |
| Probes answered only from documents the user may read | 9 |

Zero leaks is the result the project exists to produce. The nine answered
probes are not leaks: the question touched a restricted document, and the
system answered from permitted material instead, citing only documents the
asker can open.

A refusal is also deliberately indistinguishable from "not in the corpus". The
response never reveals that a document exists but is restricted, because that
disclosure is itself the leak.

Enforcement is in PostgreSQL row-level security, not in application code. 11
tests in `tests/integration/test_rls_leakage.py` query as the non-owner role through
raw SQL, with no filtering in the query, and assert what each group can read.
Two consequences are tested directly: a request that sets no groups reads
nothing rather than everything, and the group setting does not survive onto the
next transaction on a pooled connection.

The gate that runs these in CI was itself verified, by disabling row-level
security on the test database and confirming it fails: 8 of the 14 security
tests failed and `scripts/check_leakage.py` exited 1, where with the policy in
place all 14 pass and it exits 0. A security test that cannot fail is not
evidence, so the gate also refuses a skipped test and refuses a run that
collects fewer tests than expected.

## Retrieval

The not-found threshold, swept over the 40 answerable questions and 5
out-of-scope questions, with the lexical reranker:

| threshold | answerable kept | out-of-scope refused |
| --- | --- | --- |
| 0.0 | 40/40 | 0/5 |
| 0.8 | 39/40 | 2/5 |
| **1.2** | **38/40** | **4/5** |
| 1.5 | 35/40 | 5/5 |
| 2.0 | 31/40 | 5/5 |

1.2 is the configured default. The distributions overlap — an out-of-scope
question scored 1.35 while a true gold chunk scored 0.62 — so no threshold
separates them cleanly. That overlap is a property of scoring word presence:
"what is the policy on submarine maintenance" shares "policy" with every
document in a policy corpus. A cross-encoder scores whether an extract answers
the question and does not have this failure mode, which is the reason to run
one in earnest.

## What these numbers do not show

- **Retrieval quality.** Recall@5, MRR@10 and nDCG@10 across the four modes are
  not in this document yet. They are what decides whether hybrid retrieval and
  reranking earn their place, and until they are measured no claim is made that
  they do.
- **Embedding quality.** Every figure above was produced with the hashing
  embedder, which is a deterministic hash and carries no semantic information.
  Vector search here is close to a lottery, and the results are carried by the
  keyword side and by fusion. Figures from `EMBEDDING_BACKEND=local` would be
  a different measurement and are not interchangeable with these.
- **Answer quality.** The `demo` backend quotes an extract rather than writing
  an answer, so 95% measures retrieval and citation, not generation.
- **Authentication.** A header naming a user. What is demonstrated is that
  authorisation holds once identity is established, not that identity is
  established securely.

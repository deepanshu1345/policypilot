# Evaluation method

`eval/questions.csv` contains 40 answerable questions and 20 unauthorized-access probes over fictional Northwind Labs policies. `eval/unanswerable.csv` adds six questions deliberately outside the corpus. The latter are measured separately and do not change the frozen 60-question dataset.

Once the API is running and the corpus ingested, `uv run python scripts/eval.py` queries all four retrieval modes as users with exactly matching groups. Recall@5, MRR@10 and nDCG@10 are averaged only over answerable questions, by distinct document path. API-reported retrieval times produce p50 and p95. Every returned chunk is checked against the manifest for that user's groups; unauthorized chunks cause the command to fail. The script also calls `/ask` for each leak probe and each out-of-scope question and reports how often the service returned not found. A leak probe answered as found causes failure. Out-of-scope refusal is reported as a quality metric and does not by itself determine the access-leak result.

This is a synthetic test, not proof of security or real-world retrieval quality. The demo user header is not authentication. Model and reranker configuration must accompany any published results.

The default output is `docs/latest-evaluation.md`, preserving the separately written results report. Pass `--output` to choose another destination. Supply `--backend-description` to record the running server’s actual backends; the script cannot infer them remotely.

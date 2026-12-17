# Retrieval results

Synthetic Northwind Labs dataset; group access is demo-only. Metrics are averaged across answerable questions; latency is reported by the API.

Command: `uv run python scripts/eval.py --base-url http://127.0.0.1:8034 --backend-description 'hashing embeddings; lexical reranker; demo answerer' --output /private/tmp/policypilot-v1-final.md`
Backends (operator supplied): hashing embeddings; lexical reranker; demo answerer

| mode    |   Recall@5 |   MRR@10 |   nDCG@10 |   p50 ms |   p95 ms |
|:--------|-----------:|---------:|----------:|---------:|---------:|
| keyword |      0.975 |    0.871 |     0.898 |    2.000 |    4.100 |
| vector  |      0.950 |    0.825 |     0.856 |    2.000 |    2.050 |
| hybrid  |      0.975 |    0.929 |     0.947 |    5.000 |   10.100 |
| rerank  |      0.725 |    0.725 |     0.725 |    5.000 |    7.100 |

Unauthorized retrieval results or answer citations: 0.
Unauthorized probes returning not found: 18/20.
Out-of-scope questions returning not found: 6/6.
Probe IDs unexpectedly answered: q049, q056.
Out-of-scope IDs unexpectedly answered: none.

This run exited nonzero because two probes received answers instead of the dataset's expected refusal. No restricted retrieval results or citations were observed. The current coverage gate trades some answerable-question recall for more conservative refusal; the rerank Recall@5 of 0.725 reflects that tradeoff on this small synthetic dataset. The default demo uses hashing, lexical reranking and an extractive answerer; it does not establish real-model quality or production security.

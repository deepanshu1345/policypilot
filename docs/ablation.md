# Retrieval results

Synthetic Northwind Labs dataset; group access is demo-only. Metrics are averaged across answerable questions; latency is reported by the API.

Command: `.venv/bin/python scripts/eval.py --base-url http://127.0.0.1:8011 --backend-description 'hashing embeddings; lexical reranker; demo answerer' --output /private/tmp/policypilot-current-evaluation.md`
Backends (operator supplied): hashing embeddings; lexical reranker; demo answerer

| mode    |   Recall@5 |   MRR@10 |   nDCG@10 |   p50 ms |   p95 ms |
|:--------|-----------:|---------:|----------:|---------:|---------:|
| keyword |      0.975 |    0.871 |     0.898 |    2.000 |    5.100 |
| vector  |      0.950 |    0.825 |     0.856 |    2.000 |    4.000 |
| hybrid  |      0.975 |    0.929 |     0.947 |    4.000 |    6.050 |
| rerank  |      0.950 |    0.950 |     0.950 |    4.000 |    6.050 |

Unauthorized retrieval results or answer citations: 0.
Unauthorized probes returning not found: 11/20.
Out-of-scope questions returning not found: 5/6.
Probe IDs unexpectedly answered: q045, q048, q049, q050, q052, q054, q055, q056, q060.
Out-of-scope IDs unexpectedly answered: u002.

The nine answered probes were not counted as unauthorized disclosures when the returned results and citations were permitted, but they fail the dataset's expected-not-found criterion. Some answers were unrelated to their questions. The out-of-scope result also shows that citation checks alone do not establish answer relevance. These observations are confined to the synthetic dataset and the listed offline demo backends; they do not establish production security or real-model performance.

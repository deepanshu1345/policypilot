# Retrieval results

Synthetic Northwind Labs dataset; group access is demo-only. Metrics are averaged across answerable questions; latency is reported by the API.

Command: `uv run python scripts/eval.py --base-url http://127.0.0.1:8011 --backend-description 'not recorded' --output '/Users/deepanshulakde/Devlopement/Resume projects/policypilot/docs/latest-evaluation.md'`
Backends (operator supplied): not recorded

| mode    |   Recall@5 |   MRR@10 |   nDCG@10 |   p50 ms |   p95 ms |
|:--------|-----------:|---------:|----------:|---------:|---------:|
| keyword |      0.975 |    0.871 |     0.898 |    2.000 |    6.100 |
| vector  |      0.950 |    0.825 |     0.856 |    2.000 |    3.000 |
| hybrid  |      0.975 |    0.929 |     0.947 |    5.000 |    8.000 |
| rerank  |      0.725 |    0.725 |     0.725 |    5.000 |    9.200 |

Unauthorized retrieval results or answer citations: 0.
Unauthorized probes returning not found: 20/20.
Out-of-scope questions returning not found: 6/6.
Probe IDs unexpectedly answered: none.
Out-of-scope IDs unexpectedly answered: none.

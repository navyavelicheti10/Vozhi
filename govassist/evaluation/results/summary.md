# Retrieval experiment

Dataset: snapshot-seed-v1; valid source records: 46; queries: 58.

| Retriever | Recall@3 | Recall@5 | Recall@10 | Precision@5 | MRR@10 | P50 ms | P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| keyword | 0.8846 | 0.8846 | 0.8846 | 0.1769 | 0.8558 | 2.7580 | 16.8997 |
| dense-baseline | 0.9038 | 0.9231 | 0.9231 | 0.1846 | 0.8990 | 117.4766 | 247.2166 |
| dense | 0.9231 | 0.9231 | 0.9231 | 0.1846 | 0.9135 | 137.5955 | 212.1588 |
| hybrid | 0.9231 | 0.9231 | 0.9231 | 0.1846 | 0.9135 | 167.5084 | 458.0495 |

## Limitations

- 58 manually authored seed examples (52 answerable, 6 negative/clarification); generated query variations are not independent test users.
- Relevance labels verified against shipped scraped source content and source URL, not current official policy. No eligibility claims are inferred.
- Single positive labels are intentionally conservative and incomplete; other schemes may also be relevant. Precision should not be treated as exhaustive relevance quality.
- Small source corpus has extraction errors and no last-verified dates. Madilu Kit is excluded from labels due to content mismatch.
- English BM25 runs on original multilingual text without online translation; multilingual failure results must be reported.
- No parameter tuning or claims of improvement are based on this seed set; a separately curated held-out set is required.

Failures and per-language measurements are recorded in retrieval_results.json. No dense/hybrid numbers are reported when their dependencies or index are unavailable.

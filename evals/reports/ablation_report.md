# Retrieval Ablation Report: enterprise-retrieval-ablation (v1.0.0)

- **Baseline:** `dense_baseline`
- **Embedding Model:** `offline-multilingual-lexical`
- **LLM Model:** `offline-grounded-eval`

|Config|Mode|Reranker|Recall@5|MRR|Delta MRR|Citation|Refusal|p95(ms)|Avg Cost(USD)|
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense_baseline` | `dense` | `none` | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | 0.36 | $0.00004954 |
| `keyword_fts` | `keyword` | `none` | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | 0.43 | $0.00004940 |
| `hybrid_rrf` | `hybrid` | `none` | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | 0.62 | $0.00004954 |
| `hybrid_rrf_rerank` | `hybrid` | `lexical-cross-term-v1` | 1.0000 | 1.0000 | +0.0000 | 1.0000 | 1.0000 | 0.78 | $0.00004954 |

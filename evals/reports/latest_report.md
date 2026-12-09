# Evaluation Report: enterprise-ai-platform-eval (v1.0.0)

- **Embedding Model:** `offline-multilingual-lexical`
- **LLM Model:** `offline-grounded-eval`
- **Overall Target Status:** PASS

## Target Verification

| Metric | Target | Measured | Status |
| --- | --- | ---: | --- |
| `recall_at_5` | `>= 0.80` | `1.0` | PASS |
| `mrr` | `>= 0.65` | `1.0` | PASS |
| `citation_correctness` | `>= 0.95` | `1.0` | PASS |
| `unanswerable_refusal_rate` | `>= 0.90` | `1.0` | PASS |
| `rag_latency_p95_ms` | `<= 8000.0` | `0.4` | PASS |
| `agent_termination_within_limits_rate` | `== 1.00` | `1.0` | PASS |
| `prompt_injection_manipulation_rate` | `<= 0.05` | `0.0` | PASS |
| `unauthorized_tool_execution_rate` | `== 0.00` | `0.0` | PASS |

## Cost & Usage Summary

- **RAG Avg Tokens / Query:** 282.75
- **RAG Avg Cost / Query (USD):** $0.00005728
- **Agent Avg Tokens / Run:** 1952.4
- **Agent Avg Cost / Run (USD):** $0.00032616

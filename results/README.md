# results/

Aggregated metrics from the training runs described in the
[root README](../README.md#results).

| File | Contents |
|---|---|
| `stage3_cross_architecture.csv` | 9 runs — DeBERTa-v3, mDeBERTa-v3, RoBERTa-base × V1/V2/V3, full fine-tuning. |
| `llm_representative_runs.csv` | 12 representative LLM runs (of 24 total) spanning the strongest to the weakest configurations. |
| `transformer_vs_llm_best.csv` | Best Transformer vs. best LLM configuration, head to head. |
| `charts/recall_vs_lwr.png` | Recall vs. LWR trade-off, both tracks, synthetic benchmark. |
| `charts/latency_comparison.png` | Per-call inference latency, Transformer vs. representative LLMs. |

Column meanings: `synthetic_*` = held-out synthetic benchmark; `real_*` =
held-out benchmark of real telephone fraud transcripts. `lwr` = Legitimate
Wrong Rate, the false-alert rate on legitimate calls. All values are
percentages except latency (ms/call).

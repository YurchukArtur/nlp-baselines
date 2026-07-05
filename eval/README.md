# eval/

Evaluation scripts for checkpoints produced by `train/`.

| Script | Purpose |
|---|---|
| `eval_benchmarks.py` | Runs a checkpoint against a full held-out benchmark JSONL and reports accuracy, recall, precision, F1-macro, LWR (false-alert rate on legitimate calls), and per-call latency. |
| `predict.py` | Single-example inference — one text in, one label/score/latency out. |

Benchmarks live in [`../datasets/benchmarks`](../datasets/benchmarks).
See the [root README](../README.md#script-reference) for what each metric
means and [Running it](../README.md#running-it) for example commands/output.

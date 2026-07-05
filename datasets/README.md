# datasets/

| Path | Contents |
|---|---|
| `prepare_dataset.py` | Builds the V1/V2/V3 splits from raw sources (merge, dedupe, split). |
| `sources.md` | Where each raw source comes from, its license, and attribution. |
| `v1/`, `v2/`, `v3/` | Ready-to-use `train.jsonl` / `val.jsonl` / `test.jsonl` for each dataset version — see the [root README](../README.md#data) for what distinguishes V1/V2/V3. |
| `benchmarks/` | Four held-out evaluation sets used by `eval/eval_benchmarks.py`. |
| `raw/` | Empty by design — expected location for a local JSONL copy of each raw source before running `prepare_dataset.py`. Not versioned because these are third-party files; see `sources.md` for where to get them. |

Every JSONL file in this project uses the same two-field schema:

```json
{"text": "Caller: ...", "label": "fraud"}
```

`label` is always `"fraud"` or `"not_fraud"` — source-specific label
vocabularies (`scam`/`not_scam`, `fraud`/`normal`, etc.) are normalized
during `prepare_dataset.py` (see `LABEL_ALIASES`).

# Source Datasets

All raw sources are public. `prepare_dataset.py` expects a local JSONL copy
of each under `datasets/raw/<name>.jsonl` with at least a `text` and a
`label` field.

| Key | Dataset | Host | Type | Labels | License |
|---|---|---|---|---|---|
| `masc` | Multi-Agent Scam Conversations | HuggingFace | Synthetic, multi-turn | `scam` / `not_scam` | Apache 2.0 |
| `ssc` | Scammer-Conversation | HuggingFace | Synthetic, multi-turn | `scam` / `not_scam` | Apache 2.0 |
| `ssd` | Scam Dialogue | HuggingFace | Synthetic, multi-turn | `scam` / `not_scam` | Apache 2.0 |
| `sasc` | Single-Agent Scam Conversations | HuggingFace | Synthetic, multi-turn | `scam` / `not_scam` | Apache 2.0 |
| `teleantifraud` | TeleAntiFraud-28k | ModelScope | Real telephone fraud transcripts | `fraud` / `normal` (source), normalized to `fraud` / `not_fraud` | Apache 2.0 |

All five sources are Apache 2.0 — confirmed directly on each dataset's page.
`teleantifraud` is the only real-world source; the rest are synthetic
scam-dialogue generations. Labels are normalized to `fraud` / `not_fraud`
before merging (see `LABEL_ALIASES` in `prepare_dataset.py`). Processed
derivatives of all five are redistributed in `v1/`, `v2/`, `v3/`.

## Attribution

- **Multi-Agent Scam Conversations** — https://huggingface.co/datasets/BothBosu/multi-agent-scam-conversation (Apache 2.0)
- **Scammer-Conversation** — https://huggingface.co/datasets/BothBosu/Scammer-Conversation (Apache 2.0)
- **Scam Dialogue** — https://huggingface.co/datasets/BothBosu/scam-dialogue (Apache 2.0)
- **Single-Agent Scam Conversations** — https://huggingface.co/datasets/BothBosu/single-agent-scam-conversations (Apache 2.0)
- **TeleAntiFraud-28k** — https://www.modelscope.cn/datasets/JimmyMa99/TeleAntiFraud-28k
  Owner: JimmyMa99. Licensed under Apache License 2.0. Original transcripts
  are in Mandarin Chinese; the English text included here is a translated and
  processed derivative (caller-only extraction, merged into V1/V2 splits).
  Redistributed under the terms of Apache 2.0 with attribution to the original
  author. See the dataset page for the full license text.

  A related dataset by the same author, `JimmyMa99/TeleAntiFraud`, is also
  published on HuggingFace (huggingface.co/datasets/JimmyMa99/TeleAntiFraud,
  Apache 2.0) but with a different structure (audio+text, `fraud`/`normal`
  labels, no split matching the 13,543-row subset used here) — it appears to
  be a distinct release rather than a mirror of the ModelScope version.

The full Apache 2.0 attribution notice for all four redistributed derivatives
is in [`../NOTICE`](../NOTICE).

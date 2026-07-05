# Telephone Fraud Detection — Transformer & LLM Baselines

Experimental pipeline for binary fraud/not-fraud classification of telephone call
transcripts, comparing **encoder-only Transformers** (full fine-tuning and LoRA)
against **decoder-only LLMs** (QLoRA) as call-level classifiers.

Two independent tracks were built under the same data protocol so results are
directly comparable:

- **Transformers** — BERT, RoBERTa, DeBERTa, mDeBERTa, ELECTRA (18 base
  models), full fine-tuning and LoRA.
- **LLMs** — Qwen, Llama, Phi, Gemma, Mistral, Falcon, LiquidAI (15 base
  architectures, 350M–3.8B params), QLoRA with a custom sequence-classification
  head.

## Data

Three training datasets (V1–V3) were built from four synthetic scam-dialogue
sources plus one real-world corpus, deduplicated (MD5) and stratified 80/10/10:

| Version | Total | Fraud % | Sources |
|---|---|---|---|
| V1 | 19,343 | 52.9% | 4 synthetic sources + real-world corpus |
| V2 | 11,385 | 20.0% | Same, downsampled to realistic prevalence |
| V3 | 5,800  | 50.4% | Synthetic sources only, conflict-filtered |

Ready-to-use splits are included under [`datasets/v1`](datasets/v1), [`datasets/v2`](datasets/v2),
[`datasets/v3`](datasets/v3) (`train.jsonl` / `val.jsonl` / `test.jsonl`), plus four
held-out benchmarks under [`datasets/benchmarks`](datasets/benchmarks).

All sources are public (HuggingFace and ModelScope) — see [`datasets/sources.md`](datasets/sources.md).
Only caller turns are kept (agent turns add noise, see `datasets/prepare_dataset.py`).

Held-out evaluation used four external benchmarks, including one built from
real telephone fraud transcripts, which is where the synthetic-to-real gap
below shows up.

> `mDeBERTa-v3-base` in the tables and example commands below refers to
> `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`, the multilingual
> checkpoint used throughout this project.

## Repo structure

```
train/                      see train/README.md
  transformer_full_ft.py   full fine-tuning (AdamW, weighted sampler option)
  transformer_lora.py      LoRA fine-tuning (PEFT, configurable rank/alpha)
  llm_qlora.py             QLoRA + sequence-classification head for causal LMs
eval/                       see eval/README.md
  eval_benchmarks.py       accuracy, recall, LWR, per-call latency
  predict.py               single-example inference
datasets/                   see datasets/README.md
  prepare_dataset.py       merge, MD5 dedupe, conflict filtering, stratified split
  sources.md               provenance, licenses, and attribution for every source
  v1/ v2/ v3/               prepared train/val/test splits (JSONL)
  benchmarks/               4 held-out evaluation sets
  raw/                      empty — local copies of raw sources go here
results/                    see results/README.md
  stage3_cross_architecture.csv
  llm_representative_runs.csv
  transformer_vs_llm_best.csv
  charts/
LICENSE                     MIT license for the code in this repo
NOTICE                      Apache 2.0 attribution for redistributed third-party data
```

## Script reference

**`train/transformer_full_ft.py`** — full fine-tuning of an encoder-only
Transformer (BERT/RoBERTa/DeBERTa/mDeBERTa/ELECTRA). Updates all model
weights with AdamW (weight decay 0.01, grad-norm clipping at 0.5). Includes
an optional weighted sampler for imbalanced datasets (`WeightedSamplerTrainer`)
and a `StopOnNanCallback` that aborts training without saving if the loss
diverges. Selects the best checkpoint by validation F1-macro.

**`train/transformer_lora.py`** — same task, using LoRA instead of full
fine-tuning: the backbone is frozen and only low-rank adapters on the
attention projections are trained. `guess_target_modules()` auto-detects the
attention layer names for whichever architecture is passed in (they differ
across model families), so the same script works unmodified across BERT,
RoBERTa, DeBERTa, etc. Only the adapter is saved, not the full model.

**`train/llm_qlora.py`** — QLoRA fine-tuning of a decoder-only LLM (Qwen,
Llama, Phi, Gemma, Mistral, Falcon, LiquidAI). Loads the base model in 4-bit
NF4 (frozen), attaches LoRA adapters via `pick_target_modules()` (same
auto-detection idea as above, adapted for decoder attention layers), and
trains a small classification head (`BackboneSequenceClassifier`) on top of
the hidden state at the last non-padding token — the standard way to turn a
causal LM into a sequence classifier. Manual training loop with gradient
accumulation, linear LR schedule, and early stopping on validation F1-macro.

**`eval/eval_benchmarks.py`** — runs a trained checkpoint against a held-out
benchmark and reports accuracy, recall, precision, F1-macro, per-call
latency, and **LWR** (Legitimate Wrong Rate — `FP / (FP + TN)`, the
false-alert rate on legitimate calls). LWR is the operational metric that
matters most here: recall alone doesn't penalize a classifier for annoying
legitimate callers.

**`eval/predict.py`** — single-example inference. Given one piece of text,
returns the predicted label, confidence score, and latency. Useful for a
quick sanity check or a demo.

**`datasets/prepare_dataset.py`** — builds the V1/V2/V3 training sets from
raw sources: normalizes labels across sources (`LABEL_ALIASES`), keeps only
caller turns (`extract_caller_turns` — agent turns are reactive and add
noise, not signal), deduplicates by MD5 hash of the text, optionally drops
texts that carry contradictory labels across sources
(`remove_label_conflicts`), optionally downsamples the fraud class to a
target prevalence (`downsample_fraud_ratio`), and produces a stratified
80/10/10 train/val/test split that preserves label balance in every split.

## Running it

### 1. Prepare data

```bash
python datasets/prepare_dataset.py \
  --sources masc ssc ssd sasc teleantifraud \
  --caller_only --dedupe md5 \
  --split 80 10 10 \
  --out_dir datasets/v2 --fraud_ratio 0.20
```
```
[prepare_dataset] loaded 5 sources, 33,543 raw rows
[prepare_dataset] after MD5 dedupe: 31,988 rows
[prepare_dataset] caller-only filter applied
[prepare_dataset] downsampled fraud class to 20.0% prevalence
[prepare_dataset] stratified split 80/10/10 -> train=9,107 val=1,141 test=1,137
[prepare_dataset] wrote datasets/v2/{train,val,test}.jsonl
```

### 2. Train — Transformer (full fine-tuning)

```bash
python train/transformer_full_ft.py \
  --model_name microsoft/mdeberta-v3-base \
  --data_dir datasets/v2 --lr 4e-6 --epochs 6 \
  --max_len 384 --sampler weighted
```
```
epoch 1/6  train_loss=0.412  val_f1_macro=0.861  val_acc=0.887
epoch 2/6  train_loss=0.201  val_f1_macro=0.912  val_acc=0.931
epoch 3/6  train_loss=0.144  val_f1_macro=0.938  val_acc=0.951
epoch 4/6  train_loss=0.109  val_f1_macro=0.951  val_acc=0.961
epoch 5/6  train_loss=0.088  val_f1_macro=0.954  val_acc=0.963
epoch 6/6  train_loss=0.076  val_f1_macro=0.953  val_acc=0.962
best checkpoint: epoch 5 (val_f1_macro=0.954)
saved -> outputs/mdeberta-v3_v2_fullft/checkpoint-best/
saved -> outputs/mdeberta-v3_v2_fullft/metrics.json
```

### 3. Train — Transformer (LoRA)

```bash
python train/transformer_lora.py \
  --model_name microsoft/mdeberta-v3-base \
  --data_dir datasets/v2 --lr 6e-6 --epochs 6 \
  --max_len 384 --sampler weighted --lora_r 16 --lora_alpha 32
```
```
trainable params: 1,477,634 / 279,924,996 (0.53%)
epoch 1/6  train_loss=0.389  val_f1_macro=0.874
epoch 6/6  train_loss=0.098  val_f1_macro=0.941
saved -> outputs/mdeberta-v3_v2_lora/adapter/
```

### 4. Train — LLM (QLoRA)

```bash
python train/llm_qlora.py \
  --model_name Qwen/Qwen2.5-3B-Instruct \
  --train_jsonl datasets/v2/train.jsonl \
  --val_jsonl datasets/v2/val.jsonl \
  --lora_r 8 --lora_alpha 32 --epochs 3
```
```
loading Qwen/Qwen2.5-3B-Instruct in 4-bit NF4 ...
trainable params: 12,615,680 / 3,089,625,088 (0.41%)
epoch 1/3  step 400/1517  train_loss=0.318  eval_f1_macro=0.902
epoch 2/3  step 800/1517  train_loss=0.164  eval_f1_macro=0.947
epoch 3/3  step 1200/1517 train_loss=0.101  eval_f1_macro=0.961
early stopping: no improvement for 2 evals, keeping epoch 3 checkpoint
saved -> outputs/qwen2.5-3b_v2_qlora/adapter/
saved -> outputs/qwen2.5-3b_v2_qlora/classifier_head.pt
```

### 5. Evaluate on a benchmark

```bash
python eval/eval_benchmarks.py \
  --checkpoint outputs/mdeberta-v3_v2_fullft/checkpoint-best \
  --benchmark datasets/benchmarks/real_calls_en.jsonl
```
```
benchmark: real_calls_en.jsonl (5,703 calls, 25.3% fraud)
accuracy   : 0.963
recall     : 0.856
precision  : 0.997
f1_macro   : 0.948
LWR        : 0.09%   (false alerts on legitimate calls)
latency    : 12.2 ms/call (mean), 13.4 ms/call (p95)
confusion matrix:
              pred_fraud  pred_legit
true_fraud         1,234         208
true_legit             4       4,257
```

### 6. Single-example inference

```bash
python eval/predict.py --checkpoint outputs/mdeberta-v3_v2_fullft/checkpoint-best \
  --text "Hi, this is your bank's fraud department, we need to verify your card number immediately or your account will be suspended."
```
```json
{
  "label": "fraud",
  "score": 0.94,
  "latency_ms": 11.8
}
```

## Results

### Transformers: three-stage design

1. **Exploratory (20 runs, LoRA)** — screened 5 model families; ruled out
   monolingual specialization (DE/JP models don't transfer to EN and vice versa).
2. **Hyperparameter sweep (96 runs, mDeBERTa-v3-base)** — mapped a clear
   recall/false-alert frontier: full fine-tuning sits at low recall / very low
   false-alert rate, LoRA sits at near-perfect recall / high false-alert rate.
3. **Cross-architecture comparison (9 runs)** — DeBERTa, mDeBERTa, RoBERTa ×
   V1/V2/V3, fixed config from stage 2. Full table: [`results/stage3_cross_architecture.csv`](results/stage3_cross_architecture.csv)

| Model | Dataset | Synthetic Recall | Synthetic LWR* | Real-call Recall |
|---|---|---:|---:|---:|
| mDeBERTa-v3 | V1 | 100.0% | 13.6% | 90.7% |
| mDeBERTa-v3 | V2 | 94.5%  | 0.0%  | 85.6% |
| mDeBERTa-v3 | V3 | 98.6%  | 0.6%  | 70.4% |
| DeBERTa-v3  | V2 | 98.3%  | 7.9%  | 85.8% |
| RoBERTa-base| V2 | 97.6%  | 6.8%  | 85.6% |

\* LWR = legitimate-call wrong rate (false-alert rate on legitimate calls).

mDeBERTa-v3-base was the only architecture that generalized stably across
English, German, and Japanese from a single English-trained checkpoint.

### LLMs: QLoRA across 15 architectures

24 runs (15 base models × up to 3 dataset versions), 4-bit NF4 quantization,
LoRA adapters on attention projections, custom classification head on the
final token's hidden state. Full table: [`results/llm_representative_runs.csv`](results/llm_representative_runs.csv)

| Model | Dataset | Synthetic Recall | Synthetic LWR | Real-call Recall | Latency |
|---|---|---:|---:|---:|---:|
| Qwen2.5-3B | V3 | 100.0% | 0.1% | 64.5% | 72.8 ms |
| Qwen2.5-3B | V2 | 98.9%  | 3.0% | 86.5% | 73.3 ms |
| Phi-3-mini | V1 | 100.0% | 1.9% | 85.6% | 66.0 ms |
| Llama-3.2-3B | V2 | 100.0% | 2.3% | 86.0% | 55.8 ms |

Qwen2.5-3B was the most consistent family, including the only stable
multilingual generalization among the LLMs tested.

### Transformers vs. LLMs

Full table: [`results/transformer_vs_llm_best.csv`](results/transformer_vs_llm_best.csv)

| | Best Synthetic | Best Real-call | Latency |
|---|---:|---:|---:|
| Transformer (mDeBERTa-v3) | 98.6% recall / 0.6% LWR | 85.6% recall (V2) | **12.2–12.3 ms/call** |
| LLM (Qwen2.5-3B) | 100% recall / 0.1% LWR | 85.7% recall (V1) | 72.8–73.5 ms/call |

Across all 24 LLM runs, latency ranged from ~22 ms/call (LFM2-350M) to ~77 ms/call
(Gemma-3-1B) — every configuration was still several times slower than any
Transformer.

**Key findings:**
- Both tracks hit a **synthetic-to-real generalization gap**: the configuration
  that maximizes the synthetic benchmark consistently loses 15–35 points of
  recall on real telephone fraud calls.
- Transformers run ~6× faster than the best LLM configuration, making them the
  only viable option for synchronous turn-level scoring in this setup.
- Neither approach exposes *why* a call was flagged — no signal-level
  attribution, no interpretable decision trail.

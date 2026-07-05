#!/usr/bin/env python3
"""Merge, clean, and split raw scam/fraud conversation sources into a
training-ready dataset.

Steps: label normalization -> caller-only turn extraction -> MD5 dedupe ->
optional fraud-class downsampling -> optional conflicting-label removal ->
stratified train/val/test split.

Example:
    python datasets/prepare_dataset.py \
        --sources masc ssc ssd sasc teleantifraud \
        --caller_only --dedupe md5 \
        --split 80 10 10 \
        --out_dir datasets/v2 --fraud_ratio 0.20
"""
import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

LABEL_ALIASES = {
    "not_fraud": "not_fraud", "not fraud": "not_fraud", "not-fraud": "not_fraud",
    "non_fraud": "not_fraud", "legit": "not_fraud", "legitimate": "not_fraud",
    "not_scam": "not_fraud", "ham": "not_fraud", "normal": "not_fraud",
    "fraud": "fraud", "scam": "fraud", "phishing": "fraud", "smishing": "fraud",
}

# Each entry points to a local copy of a public HuggingFace dataset — see sources.md
SOURCE_PATHS = {
    "masc": "raw/masc.jsonl",
    "ssc": "raw/ssc.jsonl",
    "ssd": "raw/ssd.jsonl",
    "sasc": "raw/sasc.jsonl",
    "teleantifraud": "raw/teleantifraud.jsonl",
}


def load_source(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def extract_caller_turns(conversation_text, caller_marker="Caller:"):
    """Keep only caller utterances; agent turns add reactive noise, not signal."""
    lines = [ln.strip() for ln in conversation_text.splitlines() if ln.strip()]
    caller_lines = [ln for ln in lines if ln.startswith(caller_marker)]
    return " ".join(caller_lines) if caller_lines else conversation_text


def normalize_label(raw_label):
    key = str(raw_label).strip().lower()
    if key not in LABEL_ALIASES:
        raise ValueError(f"Unrecognized label: {raw_label!r}")
    return LABEL_ALIASES[key]


def md5_dedupe(rows):
    seen, out = set(), []
    for r in rows:
        h = hashlib.md5(r["text"].encode("utf-8")).hexdigest()
        if h not in seen:
            seen.add(h)
            out.append(r)
    return out


def remove_label_conflicts(rows):
    """Drop texts that appear under both labels across the merged sources."""
    by_text = {}
    for r in rows:
        by_text.setdefault(r["text"], set()).add(r["label"])
    conflicting = {t for t, labels in by_text.items() if len(labels) > 1}
    return [r for r in rows if r["text"] not in conflicting]


def downsample_fraud_ratio(rows, target_ratio, seed):
    rng = random.Random(seed)
    fraud = [r for r in rows if r["label"] == "fraud"]
    legit = [r for r in rows if r["label"] == "not_fraud"]
    # solve for the fraud count that yields target_ratio given the legit pool size
    target_fraud_n = int(len(legit) * target_ratio / (1 - target_ratio))
    if target_fraud_n < len(fraud):
        rng.shuffle(fraud)
        fraud = fraud[:target_fraud_n]
    return fraud + legit


def stratified_split(rows, ratios, seed):
    rng = random.Random(seed)
    by_label = {}
    for r in rows:
        by_label.setdefault(r["label"], []).append(r)

    train, val, test = [], [], []
    for label_rows in by_label.values():
        rng.shuffle(label_rows)
        n = len(label_rows)
        n_train = int(n * ratios[0] / 100)
        n_val = int(n * ratios[1] / 100)
        train.extend(label_rows[:n_train])
        val.extend(label_rows[n_train:n_train + n_val])
        test.extend(label_rows[n_train + n_val:])

    for split in (train, val, test):
        rng.shuffle(split)
    return train, val, test


def write_jsonl(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"text": r["text"], "label": r["label"]}) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", nargs="+", required=True, choices=list(SOURCE_PATHS))
    ap.add_argument("--caller_only", action="store_true")
    ap.add_argument("--dedupe", choices=["none", "md5"], default="md5")
    ap.add_argument("--remove_conflicts", action="store_true")
    ap.add_argument("--fraud_ratio", type=float, default=None, help="e.g. 0.20 to downsample fraud prevalence")
    ap.add_argument("--split", nargs=3, type=int, default=[80, 10, 10], metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    assert sum(args.split) == 100, "--split must sum to 100"

    raw_rows = []
    for name in args.sources:
        raw_rows.extend(load_source(SOURCE_PATHS[name]))
    print(f"[prepare_dataset] loaded {len(args.sources)} sources, {len(raw_rows):,} raw rows")

    rows = [{"text": r["text"], "label": normalize_label(r["label"])} for r in raw_rows]

    if args.caller_only:
        rows = [{"text": extract_caller_turns(r["text"]), "label": r["label"]} for r in rows]
        print("[prepare_dataset] caller-only filter applied")

    if args.dedupe == "md5":
        rows = md5_dedupe(rows)
        print(f"[prepare_dataset] after MD5 dedupe: {len(rows):,} rows")

    if args.remove_conflicts:
        rows = remove_label_conflicts(rows)
        print(f"[prepare_dataset] after conflict removal: {len(rows):,} rows")

    if args.fraud_ratio is not None:
        rows = downsample_fraud_ratio(rows, args.fraud_ratio, args.seed)
        actual = 100 * sum(r["label"] == "fraud" for r in rows) / len(rows)
        print(f"[prepare_dataset] downsampled fraud class to {actual:.1f}% prevalence")

    train, val, test = stratified_split(rows, args.split, args.seed)
    print(f"[prepare_dataset] stratified split {args.split[0]}/{args.split[1]}/{args.split[2]} -> "
          f"train={len(train):,} val={len(val):,} test={len(test):,}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(train, out_dir / "train.jsonl")
    write_jsonl(val, out_dir / "val.jsonl")
    write_jsonl(test, out_dir / "test.jsonl")
    print(f"[prepare_dataset] wrote {out_dir}/{{train,val,test}}.jsonl")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Evaluate a trained checkpoint on a held-out benchmark.

Reports accuracy, recall, precision, F1-macro, LWR (Legitimate Wrong Rate —
the false-alert rate on legitimate calls), and per-call latency.

Example:
    python eval/eval_benchmarks.py \
        --checkpoint outputs/mdeberta-v3_v2_fullft/checkpoint-best \
        --benchmark datasets/benchmarks/real_calls_en.jsonl
"""
import argparse
import json
import time

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score

LABEL2ID = {"not_fraud": 0, "fraud": 1}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--batch_size", type=int, default=32)
    args = ap.parse_args()

    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(args.checkpoint)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    rows = load_jsonl(args.benchmark)
    fraud_pct = 100 * sum(r["label"] == "fraud" for r in rows) / len(rows)
    print(f"benchmark: {args.benchmark.split('/')[-1]} ({len(rows)} calls, {fraud_pct:.1f}% fraud)")

    y_true, y_pred, latencies = [], [], []
    with torch.no_grad():
        for i in range(0, len(rows), args.batch_size):
            batch = rows[i:i + args.batch_size]
            enc = tokenizer([r["text"] for r in batch], truncation=True, padding=True,
                             max_length=384, return_tensors="pt").to(device)
            t0 = time.perf_counter()
            logits = model(**enc).logits
            elapsed = (time.perf_counter() - t0) / len(batch)
            probs = torch.softmax(logits, dim=-1)[:, LABEL2ID["fraud"]].cpu().numpy()
            preds = (probs >= args.threshold).astype(int)
            y_pred.extend(preds.tolist())
            y_true.extend([LABEL2ID[r["label"]] for r in batch])
            latencies.extend([elapsed * 1000] * len(batch))

    y_true, y_pred = np.array(y_true), np.array(y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    accuracy = (tp + tn) / len(y_true)
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    lwr = fp / (fp + tn) if (fp + tn) else 0.0  # false alerts on legitimate calls
    f1_macro = f1_score(y_true, y_pred, average="macro")

    print(f"accuracy   : {accuracy:.3f}")
    print(f"recall     : {recall:.3f}")
    print(f"precision  : {precision:.3f}")
    print(f"f1_macro   : {f1_macro:.3f}")
    print(f"LWR        : {100 * lwr:.2f}%   (false alerts on legitimate calls)")
    print(f"latency    : {np.mean(latencies):.1f} ms/call (mean), {np.percentile(latencies, 95):.1f} ms/call (p95)")
    print("confusion matrix:")
    print(f"              pred_fraud  pred_legit")
    print(f"true_fraud    {tp:>10,}  {fn:>10,}")
    print(f"true_legit    {fp:>10,}  {tn:>10,}")


if __name__ == "__main__":
    main()

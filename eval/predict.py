#!/usr/bin/env python3
"""Single-example inference against a trained checkpoint.

Example:
    python eval/predict.py --checkpoint outputs/mdeberta-v3_v2_fullft/checkpoint-best \
        --text "Hi, this is your bank's fraud department, we need to verify your card
                number immediately or your account will be suspended."
"""
import argparse
import json
import time

import torch

LABEL2ID = {"not_fraud": 0, "fraud": 1}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--max_len", type=int, default=384)
    args = ap.parse_args()

    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(args.checkpoint)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    enc = tokenizer(args.text, truncation=True, max_length=args.max_len, return_tensors="pt").to(device)

    with torch.no_grad():
        t0 = time.perf_counter()
        logits = model(**enc).logits
        latency_ms = (time.perf_counter() - t0) * 1000

    probs = torch.softmax(logits, dim=-1)[0]
    pred_id = int(probs.argmax())

    result = {
        "label": ID2LABEL[pred_id],
        "score": round(float(probs[pred_id]), 2),
        "latency_ms": round(latency_ms, 1),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

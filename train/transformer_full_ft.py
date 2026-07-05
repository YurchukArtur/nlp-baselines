#!/usr/bin/env python3
"""Full fine-tuning of an encoder-only Transformer for binary fraud classification.

Example:
    python train/transformer_full_ft.py \
        --model_name microsoft/mdeberta-v3-base \
        --data_dir datasets/v2 --lr 4e-6 --epochs 6 \
        --max_len 384 --sampler weighted
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import WeightedRandomSampler
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

LABEL2ID = {"not_fraud": 0, "fraud": 1}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


class StopOnNanCallback(TrainerCallback):
    """Aborts training without saving if a NaN/Inf loss is logged."""

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        for k, v in logs.items():
            if isinstance(v, (float, np.floating)) and (np.isnan(v) or np.isinf(v)):
                print(f"[STOP] Detected {k}={v}. Stopping training (no save).", flush=True)
                control.should_training_stop = True
                control.should_save = False


class WeightedSamplerTrainer(Trainer):
    """Trainer variant that draws minority-class examples more often per epoch."""

    def _get_train_sampler(self):
        labels = np.array(self.train_dataset["label"])
        class_counts = np.bincount(labels)
        class_weights = 1.0 / np.clip(class_counts, 1, None)
        sample_weights = class_weights[labels]
        return WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rows.append({"text": row["text"], "label": LABEL2ID[row["label"]]})
    return rows


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_macro": f1_score(labels, preds, average="macro"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--data_dir", required=True, help="dir with train.jsonl / val.jsonl / test.jsonl")
    ap.add_argument("--out_root", default="outputs")
    ap.add_argument("--lr", type=float, default=4e-6)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--max_len", type=int, default=384)
    ap.add_argument("--train_bs", type=int, default=16)
    ap.add_argument("--eval_bs", type=int, default=32)
    ap.add_argument("--sampler", choices=["plain", "weighted"], default="plain")
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--grad_clip", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    data_dir = Path(args.data_dir)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=2, id2label=ID2LABEL, label2id=LABEL2ID
    )

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=args.max_len)

    train_ds = Dataset.from_list(load_jsonl(data_dir / "train.jsonl")).map(tokenize, batched=True)
    val_ds = Dataset.from_list(load_jsonl(data_dir / "val.jsonl")).map(tokenize, batched=True)

    run_name = f"{args.model_name.split('/')[-1]}_{data_dir.name}_fullft"
    out_dir = Path(args.out_root) / run_name

    training_args = TrainingArguments(
        output_dir=str(out_dir),
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.train_bs,
        per_device_eval_batch_size=args.eval_bs,
        weight_decay=args.weight_decay,
        max_grad_norm=args.grad_clip,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        save_total_limit=2,
        logging_steps=50,
        report_to="none",
    )

    trainer_cls = WeightedSamplerTrainer if args.sampler == "weighted" else Trainer
    trainer = trainer_cls(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[StopOnNanCallback()],
    )

    trainer.train()

    metrics = trainer.evaluate()
    out_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(out_dir / "checkpoint-best"))
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"saved -> {out_dir}/checkpoint-best/")
    print(f"saved -> {out_dir}/metrics.json")


if __name__ == "__main__":
    main()

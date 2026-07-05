#!/usr/bin/env python3
"""LoRA fine-tuning of an encoder-only Transformer for binary fraud classification.

Keeps the backbone frozen and trains low-rank adapters on the attention
projection layers via PEFT. Same CLI shape as transformer_full_ft.py plus
--lora_r / --lora_alpha / --lora_dropout.

Example:
    python train/transformer_lora.py \
        --model_name microsoft/mdeberta-v3-base \
        --data_dir datasets/v2 --lr 6e-6 --epochs 6 \
        --max_len 384 --sampler weighted --lora_r 16 --lora_alpha 32
"""
import argparse
import json
from pathlib import Path

import numpy as np
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import WeightedRandomSampler
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

LABEL2ID = {"not_fraud": 0, "fraud": 1}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


class WeightedSamplerTrainer(Trainer):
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


def guess_target_modules(model):
    """Attention projection layer names differ across encoder families."""
    candidates = [
        {"query_proj", "key_proj", "value_proj"},  # DeBERTa / mDeBERTa
        {"query", "key", "value"},  # BERT / ELECTRA
        {"q_lin", "k_lin", "v_lin"},  # DistilBERT
    ]
    module_names = {n.split(".")[-1] for n, _ in model.named_modules()}
    for cand in candidates:
        if cand & module_names:
            return sorted(cand & module_names)
    raise ValueError("Could not auto-detect attention projection module names for this architecture.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_root", default="outputs")
    ap.add_argument("--lr", type=float, default=6e-6)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--max_len", type=int, default=384)
    ap.add_argument("--train_bs", type=int, default=16)
    ap.add_argument("--eval_bs", type=int, default=32)
    ap.add_argument("--sampler", choices=["plain", "weighted"], default="plain")
    ap.add_argument("--lora_r", type=int, default=8)
    ap.add_argument("--lora_alpha", type=int, default=16)
    ap.add_argument("--lora_dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    data_dir = Path(args.data_dir)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    base_model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=2, id2label=ID2LABEL, label2id=LABEL2ID
    )

    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=guess_target_modules(base_model),
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=args.max_len)

    train_ds = Dataset.from_list(load_jsonl(data_dir / "train.jsonl")).map(tokenize, batched=True)
    val_ds = Dataset.from_list(load_jsonl(data_dir / "val.jsonl")).map(tokenize, batched=True)

    run_name = f"{args.model_name.split('/')[-1]}_{data_dir.name}_lora_r{args.lora_r}"
    out_dir = Path(args.out_root) / run_name

    training_args = TrainingArguments(
        output_dir=str(out_dir),
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.train_bs,
        per_device_eval_batch_size=args.eval_bs,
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
    )

    trainer.train()

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir / "adapter"))
    print(f"saved -> {out_dir}/adapter/")


if __name__ == "__main__":
    main()

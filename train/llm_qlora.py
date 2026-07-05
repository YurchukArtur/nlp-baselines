#!/usr/bin/env python3
"""QLoRA fine-tuning of a decoder-only LLM for binary fraud classification.

Loads the base model in 4-bit NF4 (frozen), attaches LoRA adapters to the
attention projection layers, and trains a small classification head on top
of the hidden state at the final (non-padding) token position. Works with
any causal LM exposing hidden states through the HuggingFace interface.

Example:
    python train/llm_qlora.py \
        --model_name Qwen/Qwen2.5-3B-Instruct \
        --train_jsonl datasets/v2/train.jsonl \
        --val_jsonl datasets/v2/val.jsonl \
        --lora_r 8 --lora_alpha 32 --epochs 3
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from transformers import (
    AutoModel,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
    set_seed,
)

LABEL2ID = {"not_fraud": 0, "fraud": 1}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


def get_bnb_config():
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )


def pick_target_modules(model):
    """Attention projection names vary across decoder families (Qwen, Llama, Phi, ...)."""
    candidates = [
        {"q_proj", "k_proj", "v_proj", "o_proj"},
        {"query_key_value"},
        {"Wqkv"},
    ]
    module_names = {n.split(".")[-1] for n, _ in model.named_modules()}
    for cand in candidates:
        hit = cand & module_names
        if hit:
            return sorted(hit)
    raise ValueError("Could not auto-detect attention projection module names for this architecture.")


class BackboneSequenceClassifier(nn.Module):
    """Frozen/quantized causal LM backbone + LoRA adapters + linear classification head."""

    def __init__(self, backbone, hidden_size, num_labels=2):
        super().__init__()
        self.backbone = backbone
        self.classifier = nn.Linear(hidden_size, num_labels)

    def _pool_last_token(self, last_hidden_state, attention_mask):
        if attention_mask is None:
            return last_hidden_state[:, -1, :]
        seq_lens = attention_mask.sum(dim=1) - 1
        batch_idx = torch.arange(last_hidden_state.size(0), device=last_hidden_state.device)
        return last_hidden_state[batch_idx, seq_lens]

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        outputs = self.backbone(
            input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True
        )
        last_hidden_state = outputs.hidden_states[-1]
        pooled = self._pool_last_token(last_hidden_state, attention_mask)
        logits = self.classifier(pooled.to(self.classifier.weight.dtype))
        loss = None
        if labels is not None:
            loss = nn.functional.cross_entropy(logits, labels)
        return {"loss": loss, "logits": logits}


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


def evaluate(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            preds = out["logits"].argmax(dim=-1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(batch["labels"].cpu().tolist())
    return {
        "accuracy": accuracy_score(all_labels, all_preds),
        "f1_macro": f1_score(all_labels, all_preds, average="macro"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", required=True)
    ap.add_argument("--train_jsonl", required=True)
    ap.add_argument("--val_jsonl", required=True)
    ap.add_argument("--out_root", default="outputs")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--train_bs", type=int, default=6)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--lora_r", type=int, default=8)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.1)
    ap.add_argument("--early_stop_patience", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"loading {args.model_name} in 4-bit NF4 ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    backbone = AutoModel.from_pretrained(
        args.model_name, quantization_config=get_bnb_config(), device_map={"": 0} if device == "cuda" else None
    )
    backbone = prepare_model_for_kbit_training(backbone)

    lora_cfg = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=pick_target_modules(backbone),
    )
    backbone = get_peft_model(backbone, lora_cfg)
    print(f"[info] target_modules: {lora_cfg.target_modules}")

    model = BackboneSequenceClassifier(backbone, hidden_size=backbone.config.hidden_size).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

    def tokenize(rows):
        enc = tokenizer([r["text"] for r in rows], truncation=True, max_length=args.max_len)
        return [{"input_ids": ii, "attention_mask": am, "label": r["label"]}
                for ii, am, r in zip(enc["input_ids"], enc["attention_mask"], rows)]

    train_rows = tokenize(load_jsonl(args.train_jsonl))
    val_rows = tokenize(load_jsonl(args.val_jsonl))
    train_ds = Dataset.from_list(train_rows)
    val_ds = Dataset.from_list(val_rows)

    collator = DataCollatorWithPadding(tokenizer)

    def collate(batch):
        labels = torch.tensor([b.pop("label") for b in batch])
        out = collator(batch)
        out["labels"] = labels
        return out

    train_loader = DataLoader(train_ds, batch_size=args.train_bs, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=args.train_bs * 2, collate_fn=collate)

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
    total_steps = (len(train_loader) // args.grad_accum) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)

    best_f1, no_improve = -1.0, 0
    out_dir = Path(args.out_root) / f"{args.model_name.split('/')[-1]}_qlora"
    step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for i, batch in enumerate(train_loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out["loss"] / args.grad_accum
            loss.backward()
            if (i + 1) % args.grad_accum == 0:
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                step += 1

        metrics = evaluate(model, val_loader, device)
        print(f"epoch {epoch}/{args.epochs}  step {step}  train_loss={loss.item():.3f}  "
              f"eval_f1_macro={metrics['f1_macro']:.3f}")

        if metrics["f1_macro"] > best_f1:
            best_f1, no_improve = metrics["f1_macro"], 0
            out_dir.mkdir(parents=True, exist_ok=True)
            model.backbone.save_pretrained(str(out_dir / "adapter"))
            torch.save(model.classifier.state_dict(), out_dir / "classifier_head.pt")
        else:
            no_improve += 1
            if no_improve >= args.early_stop_patience:
                print(f"early stopping: no improvement for {args.early_stop_patience} evals, "
                      f"keeping epoch {epoch - no_improve} checkpoint")
                break

    print(f"saved -> {out_dir}/adapter/")
    print(f"saved -> {out_dir}/classifier_head.pt")


if __name__ == "__main__":
    main()

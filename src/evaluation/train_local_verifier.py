"""
Fase 6: 4-Backbone Local Claim Verifier Trainer (RTX 4070 8GB, bf16).

Fine-tunes four locked encoder architectures on `research/dataset_16k/{train,val}.jsonl`
(4-Class schema: SUPPORTED=0, UNSUPPORTED=1, CONTRADICTED=2, CULTURAL_OVERGEN=3):
  1. indobenchmark/indobert-base-p1 (~124M)
  2. indobenchmark/indobert-large-p1 (~335M, gradient checkpointing)
  3. FacebookAI/xlm-roberta-base (~278M)
  4. microsoft/mdeberta-v3-base (~278M, disentangled attention)

Uses `truncation="only_second"` on (claim_text, evidence_text) so the claim is
never clipped, sqrt-inverse class weights, linear warmup + cosine decay,
bfloat16 Tensor Core acceleration, early best-checkpoint selection by Val Macro-F1,
and post-hoc Temperature Scaling calibration.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from collections import Counter
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

LABELS = ["SUPPORTED", "UNSUPPORTED", "CONTRADICTED", "CULTURAL_OVERGEN"]

BACKBONE_PRESETS: List[Dict[str, Any]] = [
    {
        "slug": "indobert_base",
        "model_name": "indobenchmark/indobert-base-p1",
        "batch_size": 8,
        "grad_accum": 4,
        "lr": 2e-5,
        "epochs": 4,
        "grad_ckpt": False,
    },
    {
        "slug": "indobert_large",
        "model_name": "indobenchmark/indobert-large-p1",
        "batch_size": 4,
        "grad_accum": 8,
        "lr": 1.5e-5,
        "epochs": 4,
        "grad_ckpt": True,
    },
    {
        "slug": "xlmr_base",
        "model_name": "FacebookAI/xlm-roberta-base",
        "batch_size": 8,
        "grad_accum": 4,
        "lr": 2e-5,
        "epochs": 4,
        "grad_ckpt": False,
    },
    {
        "slug": "mdeberta_v3_base",
        "model_name": "microsoft/mdeberta-v3-base",
        "batch_size": 4,
        "grad_accum": 8,
        "lr": 2e-5,
        "epochs": 4,
        "grad_ckpt": False,
        "use_bf16": True,
        "max_length": 512,
    },
]


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


class ClaimDataset(Dataset):
    def __init__(self, rows: List[Dict[str, Any]]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        r = self.rows[idx]
        return {
            "claim": r["claim_text"],
            "evidence": r["evidence_text"],
            "label": int(r["label_id"]),
        }


def _make_collate_fn(tokenizer: Any, max_length: int = 512):
    def collate(batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        enc = tokenizer(
            [b["claim"] for b in batch],
            [b["evidence"] for b in batch],
            padding=True,
            truncation="only_second",
            max_length=max_length,
            return_tensors="pt",
        )
        enc["labels"] = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        return enc

    return collate


def _compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    confidences = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accuracies = (preds == y_true).astype(np.float32)
    ece = 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confidences > lo) & (confidences <= hi)
        if mask.any():
            ece += float(mask.mean()) * abs(float(accuracies[mask].mean()) - float(confidences[mask].mean()))
    return round(ece, 4)


def _fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> Tuple[float, float, float]:
    """Finds optimal scalar temperature T > 0 on validation logits to minimize NLL."""
    logits_t = torch.tensor(logits, dtype=torch.float32)
    labels_t = torch.tensor(y_true, dtype=torch.long)
    ce = nn.CrossEntropyLoss()

    before_probs = torch.softmax(logits_t, dim=-1).numpy()
    ece_before = _compute_ece(before_probs, y_true)

    def nll_loss(temp: float) -> float:
        return float(ce(logits_t / temp, labels_t).item())

    res = minimize_scalar(nll_loss, bounds=(0.3, 4.0), method="bounded")
    best_t = float(res.x)
    after_probs = torch.softmax(logits_t / best_t, dim=-1).numpy()
    ece_after = _compute_ece(after_probs, y_true)
    return round(best_t, 4), ece_before, ece_after


@torch.no_grad()
def _evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_bf16: bool,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    model.eval()
    all_logits: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    for batch in loader:
        labels = batch.pop("labels").numpy()
        batch_dev = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda" and use_bf16)):
            out = model(**batch_dev)
        all_logits.append(out.logits.float().cpu().numpy())
        all_labels.append(labels)

    logits = np.concatenate(all_logits, axis=0)
    y_true = np.concatenate(all_labels, axis=0)
    y_pred = logits.argmax(axis=1)
    probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()

    metrics = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted")), 4),
        "ece": _compute_ece(probs, y_true),
        "per_class": classification_report(y_true, y_pred, target_names=LABELS, output_dict=True, zero_division=0),
    }
    return metrics, logits, y_true


def train_single_backbone(
    model_name: str,
    out_dir: str,
    train_path: str,
    val_path: str,
    batch_size: int = 8,
    grad_accum: int = 4,
    lr: float = 2e-5,
    epochs: int = 4,
    max_length: int = 512,
    use_bf16: bool = True,
    grad_ckpt: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    _set_seed(seed)
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        use_bf16 = False

    train_rows = [json.loads(l) for l in open(train_path, encoding="utf-8") if l.strip()]
    val_rows = [json.loads(l) for l in open(val_path, encoding="utf-8") if l.strip()]

    # Sqrt-inverse class weights capped at 3.0
    counts = Counter(int(r["label_id"]) for r in train_rows)
    max_c = max(counts.values())
    weights = torch.tensor(
        [min(3.0, math.sqrt(max_c / max(1, counts.get(i, 1)))) for i in range(len(LABELS))],
        dtype=torch.float32,
        device=device,
    )
    print(f"\n[Train] {model_name} | device={device} bf16={use_bf16} | train={len(train_rows)} val={len(val_rows)} | weights={[round(float(x), 3) for x in weights]}", flush=True)

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(LABELS),
        id2label={i: lbl for i, lbl in enumerate(LABELS)},
        label2id={lbl: i for i, lbl in enumerate(LABELS)},
        use_kernels=False,
        dtype=torch.float32,
    )
    if grad_ckpt:
        model.gradient_checkpointing_enable()
    model.to(device)

    collate_fn = _make_collate_fn(tokenizer, max_length=max_length)
    train_loader = DataLoader(ClaimDataset(train_rows), batch_size=batch_size, shuffle=True, collate_fn=collate_fn, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(ClaimDataset(val_rows), batch_size=max(batch_size * 2, 16), shuffle=False, collate_fn=collate_fn, pin_memory=(device.type == "cuda"))

    total_optim_steps = math.ceil(len(train_loader) / grad_accum) * epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.10 * total_optim_steps)),
        num_training_steps=max(1, total_optim_steps),
    )
    loss_fn = nn.CrossEntropyLoss(weight=weights)

    best_f1 = -1.0
    best_epoch = 0
    best_logits: np.ndarray = np.empty((0, len(LABELS)))
    best_y: np.ndarray = np.empty((0,))
    history: List[Dict[str, Any]] = []
    t_start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        e_start = time.time()

        for step, batch in enumerate(train_loader, start=1):
            labels = batch.pop("labels").to(device, non_blocking=True)
            inputs = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda" and use_bf16)):
                logits = model(**inputs).logits
                loss = loss_fn(logits, labels) / grad_accum
            loss.backward()
            running_loss += float(loss.item()) * grad_accum

            if step % grad_accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        avg_loss = round(running_loss / max(1, len(train_loader)), 4)
        val_metrics, val_logits, val_y = _evaluate(model, val_loader, device, use_bf16)
        ep_time = round(time.time() - e_start, 1)
        ep_rec = {
            "epoch": epoch,
            "train_loss": avg_loss,
            "val_accuracy": val_metrics["accuracy"],
            "val_balanced_accuracy": val_metrics["balanced_accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_ece": val_metrics["ece"],
            "epoch_seconds": ep_time,
        }
        history.append(ep_rec)
        print(f"  Epoch {epoch}/{epochs} ({ep_time}s) | loss={avg_loss:.4f} | val_acc={val_metrics['accuracy']:.4f} | val_macro_f1={val_metrics['macro_f1']:.4f}", flush=True)

        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            best_logits = val_logits
            best_y = val_y
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)

    temp, ece_before, ece_after = _fit_temperature(best_logits, best_y)
    total_time = round(time.time() - t_start, 1)
    summary = {
        "model_name": model_name,
        "out_dir": out_dir,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_f1,
        "temperature_scaling_T": temp,
        "val_ece_before_T": ece_before,
        "val_ece_after_T": ece_after,
        "total_train_seconds": total_time,
        "hyperparams": {"batch_size": batch_size, "grad_accum": grad_accum, "lr": lr, "epochs": epochs, "bf16": use_bf16, "grad_ckpt": grad_ckpt, "seed": seed},
        "history": history,
    }
    with open(os.path.join(out_dir, "training_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Free GPU cleanly for sequential multi-backbone runs
    del model, optimizer, scheduler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"  [Done] Best Epoch={best_epoch} Macro-F1={best_f1:.4f} T={temp} (ECE {ece_before}->{ece_after}) in {total_time}s", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Fase 6: Train 4 Local Indonesian Claim Verifiers")
    parser.add_argument("--all-four", action="store_true", help="Train all 4 locked backbones sequentially")
    parser.add_argument("--model", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--train-jsonl", default=os.path.join("research", "dataset_16k", "train.jsonl"))
    parser.add_argument("--val-jsonl", default=os.path.join("research", "dataset_16k", "val.jsonl"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args()

    if args.all_four:
        all_summaries = {}
        for cfg in BACKBONE_PRESETS:
            out_d = os.path.join("research", "models", cfg["slug"])
            ts_file = os.path.join(out_d, "training_summary.json")
            if args.skip_existing and os.path.exists(ts_file):
                print(f"[Skip] {cfg['slug']} already trained ({ts_file}).", flush=True)
                all_summaries[cfg["slug"]] = json.load(open(ts_file, encoding="utf-8"))
                continue
            res = train_single_backbone(
                model_name=cfg["model_name"],
                out_dir=out_d,
                train_path=args.train_jsonl,
                val_path=args.val_jsonl,
                batch_size=cfg["batch_size"],
                grad_accum=cfg["grad_accum"],
                lr=cfg["lr"],
                epochs=cfg["epochs"],
                max_length=cfg.get("max_length", 512),
                use_bf16=cfg.get("use_bf16", True),
                grad_ckpt=cfg["grad_ckpt"],
                seed=args.seed,
            )
            all_summaries[cfg["slug"]] = res
        os.makedirs(os.path.join("research", "results"), exist_ok=True)
        with open(os.path.join("research", "results", "verifier_training_logs.json"), "w", encoding="utf-8") as f:
            json.dump(all_summaries, f, indent=2, ensure_ascii=False)
    else:
        if not args.model or not args.out_dir:
            raise SystemExit("Provide either --all-four or both --model and --out-dir.")
        train_single_backbone(
            model_name=args.model,
            out_dir=args.out_dir,
            train_path=args.train_jsonl,
            val_path=args.val_jsonl,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            lr=args.lr,
            epochs=args.epochs,
            max_length=args.max_length,
            use_bf16=args.bf16,
            grad_ckpt=args.gradient_checkpointing,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()

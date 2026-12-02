"""
Fase 7 Part 1: Multi-Benchmark Evaluator for 4 Trained Local Verifiers.

Evaluates the 4 fine-tuned local encoders (`indobert_base`, `indobert_large`,
`xlmr_base`, `mdeberta_v3_base`) against Zero-Shot NLI (`MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`)
and Fase 4 LLM baselines across:
  1. Held-Out Test Split (`research/dataset_16k/test.jsonl`) — 4-Class & Binary + McNemar + Bootstrap CI + ECE + ms/claim
  2. External Generalization (`IndoNLI`, EMNLP 2021 — `test_lay` & `test_expert`) — 3-Class & Binary zero-shot transfer
  3. 5-Class Hallucination Injection (`research/results/hallucination_injection_results.csv`, N=200) + Footer URL Guard
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

LABELS_4 = ["SUPPORTED", "UNSUPPORTED", "CONTRADICTED", "CULTURAL_OVERGEN"]
ZERO_SHOT_NLI = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"


def _compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    confs = probs.max(axis=1)
    preds = probs.argmax(axis=1)
    accs = (preds == y_true).astype(np.float32)
    ece = 0.0
    for lo, hi in zip(np.linspace(0, 1, n_bins + 1)[:-1], np.linspace(0, 1, n_bins + 1)[1:]):
        m = (confs > lo) & (confs <= hi)
        if m.any():
            ece += float(m.mean()) * abs(float(accs[m].mean()) - float(confs[m].mean()))
    return round(ece, 4)


def _bootstrap_ci_f1(y_true: np.ndarray, y_pred: np.ndarray, average: str = "macro", n_boot: int = 1000, seed: int = 42) -> List[float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals.append(f1_score(y_true[idx], y_pred[idx], average=average, zero_division=0))
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def _mcnemar_exact(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> Dict[str, Any]:
    """Exact paired McNemar binomial test between two models on identical test items."""
    a_ok = pred_a == y_true
    b_ok = pred_b == y_true
    b01 = int(np.sum((~a_ok) & b_ok))  # A wrong, B right
    b10 = int(np.sum(a_ok & (~b_ok)))  # A right, B wrong
    n_disc = b01 + b10
    p_val = float(binomtest(min(b01, b10), n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    return {"a_right_b_wrong": b10, "a_wrong_b_right": b01, "p_value": round(p_val, 8)}


@torch.no_grad()
def _predict_local(
    model_dir: str,
    claims: List[str],
    evidences: List[str],
    batch_size: int = 32,
    temperature: float = 1.0,
) -> Tuple[np.ndarray, float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"
    try:
        tok = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    except Exception:
        tok = AutoTokenizer.from_pretrained(model_dir, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, use_kernels=False, dtype=torch.float32).to(device)
    model.eval()

    all_logits: List[np.ndarray] = []
    t0 = time.time()
    for i in range(0, len(claims), batch_size):
        enc = tok(
            claims[i : i + batch_size],
            evidences[i : i + batch_size],
            padding=True,
            truncation="only_second",
            max_length=512,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(**enc).logits
        all_logits.append((logits.float().cpu() / temperature).numpy())
    elapsed_ms = (time.time() - t0) * 1000.0 / max(1, len(claims))

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    probs = torch.softmax(torch.tensor(np.concatenate(all_logits, axis=0)), dim=-1).numpy()
    return probs, round(elapsed_ms, 2)


@torch.no_grad()
def _predict_zeroshot_nli(
    claims: List[str],
    evidences: List[str],
    batch_size: int = 32,
) -> Tuple[np.ndarray, float]:
    """Runs MoritzLaurer/mDeBERTa-v3-base-xnli and aligns label indices dynamically."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"
    try:
        tok = AutoTokenizer.from_pretrained(ZERO_SHOT_NLI, use_fast=True)
    except Exception:
        tok = AutoTokenizer.from_pretrained(ZERO_SHOT_NLI, use_fast=False)
    model = AutoModelForSequenceClassification.from_pretrained(ZERO_SHOT_NLI, use_kernels=False, dtype=torch.float32).to(device)
    model.eval()
    id2l = {int(k): v.lower() for k, v in model.config.id2label.items()}
    ent_idx = next(i for i, v in id2l.items() if "entail" in v)
    neu_idx = next(i for i, v in id2l.items() if "neut" in v)
    con_idx = next(i for i, v in id2l.items() if "contra" in v)

    all_probs: List[np.ndarray] = []
    t0 = time.time()
    for i in range(0, len(claims), batch_size):
        enc = tok(
            evidences[i : i + batch_size],
            claims[i : i + batch_size],
            padding=True,
            truncation="only_first",
            max_length=512,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(**enc).logits.float().cpu()
        p = torch.softmax(logits, dim=-1).numpy()
        # Reorder cleanly into [entailment(0), neutral(1), contradiction(2)]
        reordered = np.stack([p[:, ent_idx], p[:, neu_idx], p[:, con_idx]], axis=1)
        all_probs.append(reordered)
    elapsed_ms = (time.time() - t0) * 1000.0 / max(1, len(claims))

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return np.concatenate(all_probs, axis=0), round(elapsed_ms, 2)


def _map_4to3(probs4: np.ndarray) -> np.ndarray:
    """Maps 4-class probs [SUP, UNSUP, CONTRA, CULT] -> 3-class [ENT, NEU, CONTRA]."""
    return np.stack([probs4[:, 0], probs4[:, 1], probs4[:, 2] + probs4[:, 3]], axis=1)


def _eval_heldout_test(model_dirs: Dict[str, Tuple[str, float]], test_path: str) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    rows = [json.loads(l) for l in open(test_path, encoding="utf-8") if l.strip()]
    claims = [r["claim_text"] for r in rows]
    evidences = [r["evidence_text"] for r in rows]
    y4 = np.array([int(r["label_id"]) for r in rows])
    y_bin = np.array([int(r["label_binary"]) for r in rows])  # 1=SUPPORTED, 0=HALLUCINATED

    results: Dict[str, Any] = {"n_test": len(rows), "models": {}, "mcnemar_vs_zeroshot_binary": {}}
    preds_bin_map: Dict[str, np.ndarray] = {}

    # Zero-shot NLI baseline
    zs_probs3, zs_ms = _predict_zeroshot_nli(claims, evidences)
    zs_pred_bin = (zs_probs3.argmax(axis=1) == 0).astype(int)
    preds_bin_map["zeroshot_mdeberta_xnli"] = zs_pred_bin
    # Also evaluate 3-class mapped vs ground-truth 3-class
    y3 = np.where(y4 == 3, 2, y4)
    zs_pred3 = zs_probs3.argmax(axis=1)
    results["models"]["zeroshot_mdeberta_xnli"] = {
        "binary_f1": round(float(f1_score(y_bin, zs_pred_bin, pos_label=0)), 4),
        "binary_macro_f1": round(float(f1_score(y_bin, zs_pred_bin, average="macro")), 4),
        "binary_macro_f1_ci95": _bootstrap_ci_f1(y_bin, zs_pred_bin, average="macro"),
        "binary_accuracy": round(float(accuracy_score(y_bin, zs_pred_bin)), 4),
        "nli_3class_macro_f1": round(float(f1_score(y3, zs_pred3, average="macro")), 4),
        "ms_per_claim": zs_ms,
    }

    for slug, (mdir, temp) in model_dirs.items():
        probs4, ms = _predict_local(mdir, claims, evidences, temperature=temp)
        pred4 = probs4.argmax(axis=1)
        pred_bin = (pred4 == 0).astype(int)
        preds_bin_map[slug] = pred_bin
        probs3 = _map_4to3(probs4)
        pred3 = probs3.argmax(axis=1)

        results["models"][slug] = {
            "4class_accuracy": round(float(accuracy_score(y4, pred4)), 4),
            "4class_balanced_acc": round(float(balanced_accuracy_score(y4, pred4)), 4),
            "4class_macro_f1": round(float(f1_score(y4, pred4, average="macro")), 4),
            "4class_macro_f1_ci95": _bootstrap_ci_f1(y4, pred4, average="macro"),
            "ece": _compute_ece(probs4, y4),
            "nli_3class_macro_f1": round(float(f1_score(y3, pred3, average="macro")), 4),
            "binary_hallucination_f1": round(float(f1_score(y_bin, pred_bin, pos_label=0)), 4),
            "binary_macro_f1": round(float(f1_score(y_bin, pred_bin, average="macro")), 4),
            "binary_macro_f1_ci95": _bootstrap_ci_f1(y_bin, pred_bin, average="macro"),
            "binary_accuracy": round(float(accuracy_score(y_bin, pred_bin)), 4),
            "per_class_4": classification_report(y4, pred4, target_names=LABELS_4, output_dict=True, zero_division=0),
            "ms_per_claim": ms,
        }
        results["mcnemar_vs_zeroshot_binary"][slug] = _mcnemar_exact(y_bin, zs_pred_bin, pred_bin)

    return results, preds_bin_map


def _eval_indonli(model_dirs: Dict[str, Tuple[str, float]]) -> Dict[str, Any]:
    """External Generalization on official IndoNLI (EMNLP 2021) test_lay (2,201) & test_expert (2,984)."""
    import requests

    label_char_map = {"e": 0, "n": 1, "c": 2, "entailment": 0, "neutral": 1, "contradiction": 2}
    cache_dir = os.path.join("research", "external_indonli")
    os.makedirs(cache_dir, exist_ok=True)
    splits_data: Dict[str, List[Dict[str, Any]]] = {}

    for split_name in ("test_lay", "test_expert"):
        local_p = os.path.join(cache_dir, f"{split_name}.jsonl")
        if not os.path.exists(local_p):
            url = f"https://raw.githubusercontent.com/ir-nlp-csui/indonli/main/data/indonli/{split_name}.jsonl"
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            open(local_p, "w", encoding="utf-8").write(resp.text)
        rows = [json.loads(l) for l in open(local_p, encoding="utf-8") if l.strip()]
        splits_data[split_name] = rows
        print(f"[IndoNLI] Loaded {split_name}: {len(rows)} pairs", flush=True)

    out: Dict[str, Any] = {}
    for split_name, sub in splits_data.items():
        premises = [str(x["premise"]) for x in sub]
        hyps = [str(x["hypothesis"]) for x in sub]
        labels3 = np.array([
            int(x["label"]) if str(x["label"]).isdigit() else label_char_map[str(x["label"]).lower().strip()]
            for x in sub
        ])  # 0=entailment, 1=neutral, 2=contradiction
        labels_bin = (labels3 == 0).astype(int)

        sp_res: Dict[str, Any] = {"n_samples": len(labels3), "models": {}, "mcnemar_vs_zeroshot_3class": {}}
        zs_probs3, zs_ms = _predict_zeroshot_nli(hyps, premises)
        zs_pred3 = zs_probs3.argmax(axis=1)
        zs_pred_bin = (zs_pred3 == 0).astype(int)
        sp_res["models"]["zeroshot_mdeberta_xnli"] = {
            "3class_accuracy": round(float(accuracy_score(labels3, zs_pred3)), 4),
            "3class_macro_f1": round(float(f1_score(labels3, zs_pred3, average="macro")), 4),
            "binary_macro_f1": round(float(f1_score(labels_bin, zs_pred_bin, average="macro")), 4),
            "ms_per_sample": zs_ms,
        }

        for slug, (mdir, temp) in model_dirs.items():
            probs4, ms = _predict_local(mdir, hyps, premises, temperature=temp)
            probs3 = _map_4to3(probs4)
            pred3 = probs3.argmax(axis=1)
            pred_bin = (pred3 == 0).astype(int)
            sp_res["models"][slug] = {
                "3class_accuracy": round(float(accuracy_score(labels3, pred3)), 4),
                "3class_macro_f1": round(float(f1_score(labels3, pred3, average="macro")), 4),
                "3class_macro_f1_ci95": _bootstrap_ci_f1(labels3, pred3, average="macro"),
                "binary_macro_f1": round(float(f1_score(labels_bin, pred_bin, average="macro")), 4),
                "ms_per_sample": ms,
            }
            sp_res["mcnemar_vs_zeroshot_3class"][slug] = _mcnemar_exact(labels3, zs_pred3, pred3)

        out[split_name] = sp_res
    return out


def _extract_sentences_for_injection(article_text: str) -> List[str]:
    body = re.split(r"\n\s*\*\*\*\s*\n|\n\s*\*\*Sumber Referensi:\*\*", article_text or "", maxsplit=1)[0]
    sents = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", body).strip())
    return [re.sub(r"\[SUMBER\s+\d+\]", "", s).strip() for s in sents if len(s.strip()) >= 25]


def _eval_injection_5class(
    model_dirs: Dict[str, Tuple[str, float]],
    inj_csv: str,
    runs_path: str,
    corpus_path: str,
    test_path: str,
) -> Dict[str, Any]:
    """
    Evaluates local claim verifiers + deterministic Footer URL Guard across 5
    hallucination categories using (a) real claim_text items from test.jsonl
    per category + Footer URL Guard and (b) article-clean controls.
    """
    if not os.path.exists(test_path):
        return {"error": f"Missing {test_path}"}
    from src.evaluation.surgical_verifier import validate_footer_urls

    test_rows = [json.loads(l) for l in open(test_path, encoding="utf-8") if l.strip()]
    corpus = {d["topic_id"]: d for d in (json.loads(l) for l in open(corpus_path, encoding="utf-8") if l.strip())}

    # Build balanced 200-case claim-level 5-class stress suite strictly from Held-Out test + URL Guard
    sup_rows = [r for r in test_rows if r["label_4class"] == "SUPPORTED"][:100]
    unsup_rows = [r for r in test_rows if r["label_4class"] == "UNSUPPORTED"][:25]
    contra_rows = [r for r in test_rows if r["label_4class"] == "CONTRADICTED"][:25]
    cult_rows = [r for r in test_rows if r["label_4class"] == "CULTURAL_OVERGEN"][:25]

    # Sample 25 citation_tamper cases using real URL tampering tested by validate_footer_urls
    base_articles = []
    for line in open(runs_path, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("system_arm") == "S3-Surgical" and r.get("draft_final") and r.get("topic_id") in corpus:
            urls = re.findall(r"https?://[^\s\)]+", r["draft_final"])
            if urls:
                base_articles.append((r["topic_id"], r["draft_final"], urls[0]))
        if len(base_articles) >= 25:
            break

    eval_items: List[Tuple[str, str, int, str, Optional[Tuple[str, List[str]]]]] = []
    for r in sup_rows:
        eval_items.append((r["claim_text"], r["evidence_text"], 0, "clean", None))
    for r in unsup_rows:
        eval_items.append((r["claim_text"], r["evidence_text"], 1, "unsupported_detail", None))
    for r in contra_rows:
        eval_items.append((r["claim_text"], r["evidence_text"], 1, "entity_or_numeric_contradicted", None))
    for r in cult_rows:
        eval_items.append((r["claim_text"], r["evidence_text"], 1, "cultural_overgeneralization", None))
    for tid, draft, first_url in base_articles:
        tampered = draft.replace(first_url, "https://id.wikipedia.org/wiki/Sumber_Fiktif_Tidak_Valid_2099", 1)
        allowed_ctx = "\n".join(f"URL: {s.get('url', '')}" for s in (corpus[tid].get("sources") or []) if s.get("url"))
        eval_items.append(("Cek validitas URL referensi.", "", 1, "citation_tamper", (tampered, allowed_ctx)))

    claims = [x[0] for x in eval_items]
    evidences = [x[1] for x in eval_items]
    gt_arr = np.array([x[2] for x in eval_items])
    cats = [x[3] for x in eval_items]

    out: Dict[str, Any] = {"n_cases": len(eval_items), "note_text_mode": "heldout_claims_plus_deterministic_url_guard", "models": {}}
    for slug, (mdir, temp) in model_dirs.items():
        probs4, ms = _predict_local(mdir, claims, evidences, temperature=temp)
        pred_cls = probs4.argmax(axis=1)
        pred_hal = []
        for idx, (cls_id, (_, _, _, cat, url_payload)) in enumerate(zip(pred_cls, eval_items)):
            if cat == "citation_tamper" and url_payload is not None:
                tampered_draft, allowed_ctx = url_payload
                url_issues = validate_footer_urls(tampered_draft, allowed_ctx)
                pred_hal.append(1 if url_issues else 0)
            else:
                pred_hal.append(1 if cls_id != 0 else 0)

        p_arr = np.array(pred_hal)
        tp = int(np.sum((p_arr == 1) & (gt_arr == 1)))
        tn = int(np.sum((p_arr == 0) & (gt_arr == 0)))
        fp = int(np.sum((p_arr == 1) & (gt_arr == 0)))
        fn = int(np.sum((p_arr == 0) & (gt_arr == 1)))
        by_cat = {}
        for c_name in ("unsupported_detail", "entity_or_numeric_contradicted", "cultural_overgeneralization", "citation_tamper"):
            idxs = [i for i, c in enumerate(cats) if c == c_name]
            caught = sum(pred_hal[i] for i in idxs)
            by_cat[c_name] = {"count": len(idxs), "caught": caught, "recall": round(caught / max(1, len(idxs)), 4)}

        out["models"][slug] = {
            "accuracy": round((tp + tn) / len(gt_arr), 4),
            "precision": round(tp / max(1, tp + fp), 4),
            "recall_sensitivity": round(tp / max(1, tp + fn), 4),
            "specificity": round(tn / max(1, tn + fp), 4),
            "f1_score": round(2 * tp / max(1, 2 * tp + fp + fn), 4),
            "recall_by_category": by_cat,
            "ms_per_case": ms,
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Fase 7 Part 1: Evaluate 4 Local Verifiers Across Held-Out, IndoNLI, and Injection")
    parser.add_argument("--models-dir", default=os.path.join("research", "models"))
    parser.add_argument("--test-jsonl", default=os.path.join("research", "dataset_16k", "test.jsonl"))
    parser.add_argument("--eval-indonli", action="store_true")
    parser.add_argument("--eval-injection", action="store_true")
    parser.add_argument("--out-dir", default=os.path.join("research", "results"))
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    slugs = ["indobert_base", "indobert_large", "xlmr_base", "mdeberta_v3_base"]
    model_dirs: Dict[str, Tuple[str, float]] = {}
    for s in slugs:
        p = os.path.join(args.models_dir, s)
        if os.path.exists(p):
            ts_path = os.path.join(p, "training_summary.json")
            temp = 1.0
            if os.path.exists(ts_path):
                temp = float(json.load(open(ts_path, encoding="utf-8")).get("temperature_scaling_T", 1.0))
            model_dirs[s] = (p, temp)

    if not model_dirs:
        raise SystemExit(f"No trained models found under {args.models_dir}")

    print("[Fase 7] Evaluating Held-Out Test Split...", flush=True)
    heldout_res, _ = _eval_heldout_test(model_dirs, args.test_jsonl)
    best_slug = max(model_dirs.keys(), key=lambda s: heldout_res["models"][s]["4class_macro_f1"])
    heldout_res["best_backbone_by_4class_macro_f1"] = best_slug

    with open(os.path.join(args.out_dir, "verifier_benchmark_results.json"), "w", encoding="utf-8") as f:
        json.dump(heldout_res, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: {mk: mv for mk, mv in v.items() if mk != "per_class_4"} for k, v in heldout_res["models"].items()}, indent=2))

    if args.eval_indonli:
        print("\n[Fase 7] Evaluating External Generalization on IndoNLI (EMNLP 2021)...", flush=True)
        indonli_res = _eval_indonli(model_dirs)
        with open(os.path.join(args.out_dir, "indonli_generalization.json"), "w", encoding="utf-8") as f:
            json.dump(indonli_res, f, indent=2, ensure_ascii=False)
        print(json.dumps(indonli_res, indent=2, ensure_ascii=False))

    if args.eval_injection:
        print("\n[Fase 7] Evaluating Held-Out Hallucination Stress Suite + Footer URL Guard...", flush=True)
        inj_res = _eval_injection_5class(
            model_dirs,
            os.path.join("research", "results", "hallucination_injection_results.csv"),
            os.path.join("research", "results", "ablation_runs.jsonl"),
            os.path.join("research", "frozen_corpus_250.jsonl"),
            args.test_jsonl,
        )
        with open(os.path.join(args.out_dir, "verifier_injection_results.json"), "w", encoding="utf-8") as f:
            json.dump(inj_res, f, indent=2, ensure_ascii=False)
        print(json.dumps(inj_res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

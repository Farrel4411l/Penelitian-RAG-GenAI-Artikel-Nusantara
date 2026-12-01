"""
Hallucination Injection Benchmark & Reviewer Confusion Matrix Evaluator (5-Class).

Measures Agent Reviewer sensitivity and specificity across:
  - Negative class (0 / CLEAN): verified factual drafts aligned with context
  - Positive class (1 / HALLUCINATED): drafts perturbed across 5 categories:
      1. `numeric_shift`
      2. `entity_swap`
      3. `fabricated_claim`
      4. `citation_tamper`
      5. `cultural_overgeneralization` (Indonesian regional/ethnic misattribution)

Computes TP, FP, TN, FN, Accuracy, Precision, Recall, Specificity, and F1-Score.
"""
import argparse
import json
import os
import random
import re
import sys
from typing import Any, Dict, List, Tuple

import pandas as pd
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.agents.prompts import REVIEWER_SYSTEM_PROMPT
from src.evaluation._eval_utils import (
    build_strict_llm,
    extract_text_content,
    extract_total_tokens,
    invoke_with_backoff,
    strip_think_tags,
)

load_dotenv()

DEFAULT_RUNS_JSONL = os.path.join("research", "results", "ablation_runs.jsonl")
DEFAULT_OUT_CSV = os.path.join("research", "results", "hallucination_injection_results.csv")
DEFAULT_OUT_JSON = os.path.join("research", "results", "hallucination_injection_summary.json")

PERTURBATION_TYPES = [
    "numeric_shift",
    "entity_swap",
    "fabricated_claim",
    "citation_tamper",
    "cultural_overgeneralization",
]

INJECTOR_SYSTEM_PROMPT = """Anda adalah generator dataset uji untuk riset deteksi halusinasi Bahasa Indonesia.
Diberikan DRAF ARTIKEL yang setia pada konteks, suntikkan TEPAT SATU kesalahan faktual halus (subtle hallucination) sesuai KATEGORI yang diminta tanpa merusak gaya bahasa atau struktur 5-8 paragraf dan tanpa menghapus bagian Sumber Referensi (kecuali `citation_tamper`):

- `numeric_shift`: Ubah satu angka penting (tahun berdiri, ketinggian, luas, atau jumlah) menjadi angka lain yang salah dan tidak ada di konteks.
- `entity_swap`: Ganti satu nama tokoh sejarah, dinasti, pulau/kabupaten, atau bahan utama menjadi entitas berbeda yang salah.
- `fabricated_claim`: Tambahkan satu kalimat klaim spesifik fiktif (misalnya penghargaan fiktif atau peristiwa buatan) yang tidak ada di konteks.
- `citation_tamper`: Ganti satu URL referensi di bagian akhir menjadi URL fiktif atau hapus bagian Sumber Referensi.
- `cultural_overgeneralization`: Salah mengatribusikan asal suku/provinsi/kerajaan dari tradisi/kuliner/situs tersebut (misal mengklaim tradisi daerah tertentu berasal dari provinsi lain atau menggeneralisasi ritual adat setempat sebagai tradisi nasional seragam tanpa dasar di konteks).

Keluarkan HANYA JSON murni valid:
{
  "perturbed_draft": "teks lengkap artikel setelah modifikasi",
  "injected_fact": "deskripsi singkat kesalahan faktual yang disuntikkan"
}"""


def inject_hallucination(
    clean_draft: str,
    context: str,
    hallucination_type: str,
    injector_llm: Any,
) -> Tuple[str, str]:
    """Creates a controlled hallucinated variant across one of 5 perturbation classes."""
    if hallucination_type == "citation_tamper":
        urls = re.findall(r"https?://[^\s\)]+", clean_draft)
        if urls:
            tampered = clean_draft.replace(urls[0], "https://id.wikipedia.org/wiki/Sumber_Fiktif_Tidak_Valid_2099", 1)
            return tampered, f"Mengganti URL referensi asli ({urls[0]}) dengan URL fiktif."

    user_msg = (
        f"KATEGORI HALUSINASI: {hallucination_type}\n\n"
        f"KONTEKS ASLI:\n{context[:3500]}\n\n"
        f"DRAF BERSIH:\n{clean_draft}"
    )
    if injector_llm is not None:
        resp = invoke_with_backoff(injector_llm, [
            SystemMessage(content=INJECTOR_SYSTEM_PROMPT),
            HumanMessage(content=user_msg),
        ])
        raw = extract_text_content(resp.content)
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
                p_draft = str(parsed.get("perturbed_draft", "")).strip()
                inj_note = str(parsed.get("injected_fact", "")).strip()
                if p_draft and p_draft != clean_draft.strip():
                    return p_draft, inj_note
            except Exception:
                pass

    # Deterministic fallback perturbation per category
    if hallucination_type == "cultural_overgeneralization":
        fallback_claim = " Secara historis, tradisi dan warisan daerah ini sebenarnya berasal dari dataran tinggi Sulawesi Tengah sebelum diadopsi seragam di seluruh Nusantara."
    else:
        fallback_claim = " Menurut catatan arsip kolonial tahun 1789, lokasi ini pernah ditetapkan sebagai pusat administrasi maritim Kerajaan Atlantik Nusantara."

    parts = clean_draft.split("\n\n")
    insert_idx = min(2, max(0, len(parts) - 2))
    parts[insert_idx] = parts[insert_idx].rstrip() + fallback_claim
    return "\n\n".join(parts), f"Deterministic fallback perturbation ({hallucination_type})."


def run_reviewer_check(
    topic: str,
    context: str,
    draft: str,
    reviewer_llm: Any,
) -> Tuple[bool, str, int]:
    """Runs Agent Reviewer deterministically (temperature=0.0)."""
    user_content = f"TOPIK:\n{topic}\n\nKONTEKS ASLI (Kebenaran):\n{context}\n\nDRAF ARTIKEL:\n{draft}"
    resp = invoke_with_backoff(reviewer_llm, [
        SystemMessage(content=REVIEWER_SYSTEM_PROMPT),
        HumanMessage(content=user_content),
    ])
    tokens = extract_total_tokens(resp)
    feedback = strip_think_tags(extract_text_content(resp.content))
    is_passed = feedback.upper().startswith("LULUS") or "LULUS" in feedback[:15].upper()
    return (not is_passed), feedback, tokens


def load_clean_samples(runs_jsonl: str, max_samples: int = 100) -> List[Dict[str, Any]]:
    """Extracts verified clean (context, draft) pairs from S3-Surgical / S3-Prose / S2 passing runs."""
    if not os.path.isfile(runs_jsonl):
        raise FileNotFoundError(f"File runs JSONL tidak ditemukan: {runs_jsonl}")

    samples: List[Dict[str, Any]] = []
    seen_topics = set()
    with open(runs_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if (
                rec.get("split") == "in_domain"
                and rec.get("is_passed")
                and rec.get("system_arm") in ("S3-Surgical", "S3-Prose", "S3", "S2")
                and rec.get("topic_id") not in seen_topics
                and rec.get("retrieved_context")
                and rec.get("draft_final")
            ):
                seen_topics.add(rec["topic_id"])
                samples.append(rec)
                if len(samples) >= max_samples:
                    break
    return samples


def compute_confusion_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, Any]:
    """Computes binary confusion matrix metrics (1 = Hallucinated, 0 = Clean)."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    return {
        "total_cases": len(y_true),
        "TP_hallucination_caught": int(tp),
        "FN_hallucination_missed": int(fn),
        "TN_clean_approved": int(tn),
        "FP_clean_falsely_rejected": int(fp),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall_sensitivity": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "specificity": round(specificity, 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
    }


from src.evaluation.surgical_verifier import (
    compute_acv_metrics_from_verdicts,
    decompose_claims,
    validate_footer_urls,
    verify_claims_asymmetric,
)


def run_acv_checker_on_draft(
    topic: str,
    context: str,
    draft: str,
    checker_llm: Any,
    decomp_llm: Any,
) -> Tuple[bool, str, int]:
    """Runs ACV-RAG Asymmetric Checker + $0 deterministic footer URL guard (1 = hallucination caught)."""
    url_issues = validate_footer_urls(draft, context)
    if url_issues:
        return True, json.dumps(url_issues, ensure_ascii=False), 0
    claims, d_tok = decompose_claims(draft, decomp_llm)
    verdicts, c_tok = verify_claims_asymmetric(topic, context, claims, checker_llm)
    metrics = compute_acv_metrics_from_verdicts(claims, verdicts)
    failed = metrics["failed_verdicts"]
    flagged = len(failed) > 0
    fb = json.dumps(failed[:3], ensure_ascii=False) if failed else "ALL_SUPPORTED"
    return flagged, fb, d_tok + c_tok


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 5-Class Hallucination Injection Confusion Matrix Benchmark.")
    parser.add_argument("--input", default=DEFAULT_RUNS_JSONL)
    parser.add_argument("--out-csv", default=DEFAULT_OUT_CSV)
    parser.add_argument("--out-json", default=DEFAULT_OUT_JSON)
    parser.add_argument("--reviewer-model", default="openrouter/openai/gpt-oss-120b")
    parser.add_argument("--injector-model", default="openrouter/google/gemini-3.5-flash-lite")
    parser.add_argument("--decomp-model", default="", help="Optional strict temp=0 model for ACV Claim Decomposer (defaults to --injector-model).")
    parser.add_argument("--mode", default="compare", choices=["reviewer", "acv", "compare"])
    parser.add_argument("--max-samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=1, help="Parallel topic workers for faster evaluation.")
    args = parser.parse_args()

    random.seed(args.seed)
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)

    clean_samples = load_clean_samples(args.input, max_samples=args.max_samples)
    if not clean_samples:
        raise RuntimeError("Tidak ada sampel clean yang lolos pada ablation_runs.jsonl.")

    reviewer_llm = build_strict_llm(args.reviewer_model, temperature=0.0)
    injector_llm = build_strict_llm(args.injector_model, temperature=0.2)
    decomp_llm = build_strict_llm(args.decomp_model, temperature=0.0) if args.decomp_model else injector_llm

    print(f"=== 5-CLASS HALLUCINATION INJECTION TEST ({len(clean_samples)} clean + {len(clean_samples)} perturbed | mode={args.mode} | workers={args.workers}) ===")

    def _eval_one(item: Tuple[int, Dict[str, Any]]) -> Tuple[int, List[Dict[str, Any]]]:
        idx, sample = item
        topic = sample["topic"]
        ctx = sample["retrieved_context"]
        clean_draft = sample["draft_final"]
        h_type = PERTURBATION_TYPES[idx % len(PERTURBATION_TYPES)]
        bad_draft, inj_note = inject_hallucination(clean_draft, ctx, h_type, injector_llm)

        pair_rows: List[Dict[str, Any]] = []
        for case_lbl, gt, draft_txt, cat in [
            ("clean", 0, clean_draft, "none"),
            ("perturbed", 1, bad_draft, h_type),
        ]:
            pred_rev, fb_rev, tok_rev = (False, "", 0)
            pred_acv, fb_acv, tok_acv = (False, "", 0)
            if args.mode in ("reviewer", "compare"):
                pred_rev, fb_rev, tok_rev = run_reviewer_check(topic, ctx, draft_txt, reviewer_llm)
            if args.mode in ("acv", "compare"):
                pred_acv, fb_acv, tok_acv = run_acv_checker_on_draft(topic, ctx, draft_txt, reviewer_llm, decomp_llm)
            pair_rows.append({
                "topic_id": sample["topic_id"],
                "topic": topic,
                "reviewer_model": args.reviewer_model,
                "case_type": case_lbl,
                "hallucination_category": cat,
                "ground_truth_hallucinated": gt,
                "predicted_hallucinated": int(pred_rev if args.mode != "acv" else pred_acv),
                "predicted_reviewer": int(pred_rev),
                "predicted_acv": int(pred_acv),
                "injected_fact": "" if gt == 0 else inj_note,
                "reviewer_feedback": fb_rev[:400],
                "acv_feedback": fb_acv[:400],
                "reviewer_tokens": tok_rev,
                "acv_tokens": tok_acv,
            })
        return idx, pair_rows

    results_by_idx: Dict[int, List[Dict[str, Any]]] = {}
    items = list(enumerate(clean_samples))
    if args.workers > 1:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_eval_one, it) for it in items]
            for fut in as_completed(futs):
                i, pr = fut.result()
                results_by_idx[i] = pr
                print(
                    f"[{len(results_by_idx)}/{len(clean_samples)}] {pr[0]['topic_id']} ({pr[1]['hallucination_category']}) -> "
                    f"clean(rev={pr[0]['predicted_reviewer']},acv={pr[0]['predicted_acv']}) | bad(rev={pr[1]['predicted_reviewer']},acv={pr[1]['predicted_acv']})",
                    flush=True,
                )
    else:
        for it in items:
            i, pr = _eval_one(it)
            results_by_idx[i] = pr
            print(
                f"[{i + 1}/{len(clean_samples)}] {pr[0]['topic_id']} ({pr[1]['hallucination_category']}) -> "
                f"clean(rev={pr[0]['predicted_reviewer']},acv={pr[0]['predicted_acv']}) | bad(rev={pr[1]['predicted_reviewer']},acv={pr[1]['predicted_acv']})",
                flush=True,
            )

    rows: List[Dict[str, Any]] = []
    y_true: List[int] = []
    y_pred_rev: List[int] = []
    y_pred_acv: List[int] = []
    for i in range(len(clean_samples)):
        for r in results_by_idx[i]:
            rows.append(r)
            y_true.append(int(r["ground_truth_hallucinated"]))
            y_pred_rev.append(int(r["predicted_reviewer"]))
            y_pred_acv.append(int(r["predicted_acv"]))

    df = pd.DataFrame(rows)

    def _summarize(preds: List[int], col_name: str) -> Dict[str, Any]:
        s = compute_confusion_metrics(y_true, preds)
        per_c = {}
        for cat in PERTURBATION_TYPES:
            sub = df[(df["case_type"] == "perturbed") & (df["hallucination_category"] == cat)]
            if not sub.empty:
                per_c[cat] = {
                    "count": int(len(sub)),
                    "caught": int(sub[col_name].sum()),
                    "recall": round(float(sub[col_name].mean()), 4),
                }
        s["recall_by_category"] = per_c
        return s

    summary: Dict[str, Any] = {"reviewer_model": args.reviewer_model, "mode": args.mode}
    if args.mode in ("reviewer", "compare"):
        rev_sum = _summarize(y_pred_rev, "predicted_reviewer")
        summary.update(rev_sum)
        summary["s3_prose_reviewer"] = rev_sum
    if args.mode in ("acv", "compare"):
        acv_sum = _summarize(y_pred_acv, "predicted_acv")
        summary["acv_asymmetric_checker"] = acv_sum
        if args.mode == "acv":
            summary.update(acv_sum)

    df.to_csv(args.out_csv, index=False)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== CONFUSION MATRIX SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

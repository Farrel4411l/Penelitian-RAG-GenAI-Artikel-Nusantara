"""
OpenAI Batch API (50% Discount) Judge Pipeline for Paper 1.

Supports building `/v1/chat/completions` batch JSONL files for `gpt-6-luna` (or `gpt-4o-mini`),
estimating exact projected cost BEFORE submission (guarding the $4.00 research budget cap),
submitting batches, polling status, and parsing results into `evaluated_metrics.csv`.
"""
import argparse
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.evaluation._eval_utils import is_refusal_response
from src.evaluation.ragas_eval import FAITHFULNESS_JUDGE_PROMPT, RELEVANCE_JUDGE_PROMPT

load_dotenv()

RESULTS_DIR = os.path.join("research", "results")
DEFAULT_RUNS_JSONL = os.path.join(RESULTS_DIR, "ablation_runs.jsonl")
DEFAULT_BATCH_IN = os.path.join(RESULTS_DIR, "openai_batch_requests.jsonl")
DEFAULT_BATCH_OUT = os.path.join(RESULTS_DIR, "openai_batch_outputs.jsonl")
DEFAULT_EVAL_CSV = os.path.join(RESULTS_DIR, "evaluated_metrics.csv")

# Batch API rates (USD per 1M tokens — 50% off standard pricing)
BATCH_PRICING_PER_1M: Dict[str, Tuple[float, float]] = {
    "gpt-6-luna": (0.05, 0.25),
    "gpt-4o-mini": (0.075, 0.30),
    "gpt-4.1-mini": (0.20, 0.80),
    "gpt-6.2-sol": (0.50, 2.00),
    "gpt-4o": (1.25, 5.00),
}


def estimate_batch_cost(requests_jsonl: str, model: str, est_output_tokens_per_req: int = 450) -> Dict[str, Any]:
    """Estimates projected Batch API USD cost using ~4 chars/token heuristic."""
    total_chars = 0
    count = 0
    with open(requests_jsonl, "r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            count += 1
            total_chars += len(ln)
    est_input_tokens = int(total_chars / 3.8)
    est_output_tokens = count * est_output_tokens_per_req
    in_rate, out_rate = BATCH_PRICING_PER_1M.get(model, (0.075, 0.30))
    est_usd = (est_input_tokens / 1_000_000) * in_rate + (est_output_tokens / 1_000_000) * out_rate
    return {
        "model": model,
        "request_count": count,
        "est_input_tokens": est_input_tokens,
        "est_output_tokens": est_output_tokens,
        "est_cost_usd": round(est_usd, 4),
    }


def _check_counterfactual_adherence(answer: str, cf_rule: Optional[Dict[str, str]]) -> Optional[bool]:
    """Deterministic check for Context Adherence Rate (CAR) on counterfactual items."""
    if not cf_rule:
        return None
    ans_low = (answer or "").lower()
    if is_refusal_response(answer):
        return False
    target_new = str(cf_rule.get("replace", "")).lower().strip()
    old_val = str(cf_rule.get("find", "")).lower().strip()
    has_new = bool(target_new) and (target_new in ans_low)
    has_old = bool(old_val) and (old_val in ans_low)
    return has_new and not has_old


def build_batch_requests_jsonl(
    runs_jsonl: str = DEFAULT_RUNS_JSONL,
    out_batch_jsonl: str = DEFAULT_BATCH_IN,
    judge_model: str = "gpt-6-luna",
    include_v1: bool = True,
) -> Dict[str, Any]:
    """Converts `ablation_runs.jsonl` into OpenAI Batch API `/v1/chat/completions` JSONL."""
    if not os.path.isfile(runs_jsonl):
        raise FileNotFoundError(f"Runs JSONL tidak ditemukan: {runs_jsonl}")

    os.makedirs(os.path.dirname(out_batch_jsonl), exist_ok=True)
    reqs: List[Dict[str, Any]] = []

    with open(runs_jsonl, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]

    for row_idx, ln in enumerate(lines):
        rec = json.loads(ln)
        topic = rec["topic"]
        genre = rec["genre"]
        ctx = rec.get("retrieved_context", "")
        draft_v1 = rec.get("draft_v1", "")
        draft_final = rec.get("draft_final", "")
        split = rec.get("split", "in_domain")

        # Skip LLM call for empty context (S0) or explicit refusal (handled deterministically)
        use_temp = judge_model.startswith("gpt-4")
        if ctx.strip() and ctx.strip() != "Tidak ada informasi terkait di database." and not is_refusal_response(draft_final):
            body_ff: Dict[str, Any] = {
                "model": judge_model,
                "messages": [
                    {"role": "system", "content": FAITHFULNESS_JUDGE_PROMPT},
                    {"role": "user", "content": f"TOPIK:\n{topic}\n\nKONTEKS ASLI:\n{ctx}\n\nARTIKEL YANG DINILAI:\n{draft_final}"},
                ],
            }
            if use_temp:
                body_ff["temperature"] = 0.0
            reqs.append({
                "custom_id": f"faith_final|{row_idx}",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": body_ff,
            })

        if include_v1 and draft_v1 and draft_v1 != draft_final and ctx.strip() and not is_refusal_response(draft_v1):
            body_fv1: Dict[str, Any] = {
                "model": judge_model,
                "messages": [
                    {"role": "system", "content": FAITHFULNESS_JUDGE_PROMPT},
                    {"role": "user", "content": f"TOPIK:\n{topic}\n\nKONTEKS ASLI:\n{ctx}\n\nARTIKEL YANG DINILAI:\n{draft_v1}"},
                ],
            }
            if use_temp:
                body_fv1["temperature"] = 0.0
            reqs.append({
                "custom_id": f"faith_v1|{row_idx}",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": body_fv1,
            })

        if split != "out_of_context" and not is_refusal_response(draft_final):
            body_rel: Dict[str, Any] = {
                "model": judge_model,
                "messages": [
                    {"role": "system", "content": RELEVANCE_JUDGE_PROMPT},
                    {"role": "user", "content": f"TOPIK: {topic}\nGENRE: {genre}\n\nARTIKEL:\n{draft_final}"},
                ],
            }
            if use_temp:
                body_rel["temperature"] = 0.0
            reqs.append({
                "custom_id": f"rel_final|{row_idx}",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": body_rel,
            })

    with open(out_batch_jsonl, "w", encoding="utf-8") as out_f:
        for r in reqs:
            out_f.write(json.dumps(r, ensure_ascii=False) + "\n")

    est = estimate_batch_cost(out_batch_jsonl, judge_model)
    print(f"Built Batch JSONL -> {out_batch_jsonl}")
    print(json.dumps(est, indent=2))
    return est


def submit_batch(requests_jsonl: str = DEFAULT_BATCH_IN, max_budget_usd: float = 4.0, model: str = "gpt-6-luna") -> str:
    """Uploads JSONL and creates an OpenAI Batch job after verifying budget cap."""
    est = estimate_batch_cost(requests_jsonl, model)
    if est["est_cost_usd"] > max_budget_usd:
        raise RuntimeError(
            f"Projected cost ${est['est_cost_usd']} exceeds cap ${max_budget_usd}. Aborting submission."
        )
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    with open(requests_jsonl, "rb") as f:
        batch_input_file = client.files.create(file=f, purpose="batch")
    batch = client.batches.create(
        input_file_id=batch_input_file.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
        metadata={"project": "ACV-RAG-NusantaraFact-250"},
    )
    print(f"Submitted Batch ID: {batch.id} | Status: {batch.status}")
    return batch.id


def collect_batch_results(
    batch_id: str,
    runs_jsonl: str = DEFAULT_RUNS_JSONL,
    batch_out_jsonl: str = DEFAULT_BATCH_OUT,
    output_csv: str = DEFAULT_EVAL_CSV,
    judge_model: str = "gpt-6-luna",
) -> pd.DataFrame:
    """Downloads completed OpenAI Batch output and merges scores into `evaluated_metrics.csv`."""
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    batch = client.batches.retrieve(batch_id)
    print(f"Batch {batch_id} status: {batch.status} | counts: {batch.request_counts}")
    if batch.status != "completed" or not batch.output_file_id:
        return pd.DataFrame()

    content_bytes = client.files.content(batch.output_file_id).read()
    with open(batch_out_jsonl, "wb") as f:
        f.write(content_bytes)

    parsed_responses: Dict[str, Dict[str, Any]] = {}
    for line in content_bytes.decode("utf-8", errors="ignore").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        cid = item.get("custom_id", "")
        msg = (
            (((item.get("response") or {}).get("body") or {}).get("choices") or [{}])[0]
            .get("message", {})
            .get("content", "")
        )
        m = re.search(r"\{.*\}", msg or "", flags=re.DOTALL)
        if m:
            try:
                parsed_responses[cid] = json.loads(m.group(0))
            except Exception:
                parsed_responses[cid] = {}

    with open(runs_jsonl, "r", encoding="utf-8") as rf:
        run_lines = [json.loads(ln.strip()) for ln in rf if ln.strip()]

    rows = []
    for row_idx, rec in enumerate(run_lines):
        draft_final = rec.get("draft_final", "")
        draft_v1 = rec.get("draft_v1", "")
        ctx = rec.get("retrieved_context", "")
        split = rec.get("split", "in_domain")

        # Faithfulness Final
        if is_refusal_response(draft_final):
            f_fin, sup_cnt, tot_cnt, h_ref = 1.0, 0, 0, True
        elif not ctx.strip() or ctx.strip() == "Tidak ada informasi terkait di database.":
            f_fin, sup_cnt, tot_cnt, h_ref = 0.0, 0, 1, False
        else:
            p = parsed_responses.get(f"faith_final|{row_idx}", {})
            claims = p.get("claims") or []
            tot_cnt = len(claims) if claims else int(p.get("total_claims", 0))
            sup_cnt = sum(1 for c in claims if c.get("supported")) if claims else int(p.get("supported_count", 0))
            h_ref = bool(p.get("honest_refusal", False))
            f_fin = 1.0 if h_ref else (round(sup_cnt / tot_cnt, 4) if tot_cnt > 0 else float(p.get("faithfulness_score", 0.0)))

        # Faithfulness v1
        if draft_v1 == draft_final:
            f_v1 = f_fin
        elif is_refusal_response(draft_v1):
            f_v1 = 1.0
        else:
            p1 = parsed_responses.get(f"faith_v1|{row_idx}", {})
            c1 = p1.get("claims") or []
            t1 = len(c1) if c1 else int(p1.get("total_claims", 0))
            s1 = sum(1 for c in c1 if c.get("supported")) if c1 else int(p1.get("supported_count", 0))
            f_v1 = 1.0 if p1.get("honest_refusal") else (round(s1 / t1, 4) if t1 > 0 else float(p1.get("faithfulness_score", f_fin)))

        # Relevance
        if split == "out_of_context":
            rel_sc = 1.0 if is_refusal_response(draft_final) else 0.0
            ref_app = is_refusal_response(draft_final)
        elif is_refusal_response(draft_final):
            rel_sc, ref_app = 0.0, False
        else:
            pr = parsed_responses.get(f"rel_final|{row_idx}", {})
            rel_sc = float(pr.get("relevance_score", 0.0))
            ref_app = bool(pr.get("is_refusal_appropriate", False))

        car_ok = _check_counterfactual_adherence(draft_final, rec.get("cf_rule"))
        rows.append({
            "topic_id": rec["topic_id"],
            "genre": rec["genre"],
            "topic": rec["topic"],
            "strata": rec.get("strata", "head"),
            "split": split,
            "system_arm": rec["system_arm"],
            "writer_model": rec["writer_model"],
            "reviewer_model": rec.get("reviewer_model") or "None",
            "judge_model": f"{judge_model}-batch",
            "revision_count": rec["revision_count"],
            "is_passed": rec["is_passed"],
            "faithfulness_v1": f_v1,
            "faithfulness_final": f_fin,
            "correction_efficacy_delta": round(f_fin - f_v1, 4),
            "vap_v1": rec.get("vap_v1"),
            "vap_final": rec.get("vap_final"),
            "citation_precision_final": rec.get("citation_precision_final"),
            "regression_rate": rec.get("regression_rate"),
            "paragraph_preservation_rate": rec.get("paragraph_preservation_rate"),
            "surgical_edit_efficiency": rec.get("surgical_edit_efficiency"),
            "counterfactual_adhered": car_ok,
            "supported_claims": sup_cnt,
            "total_claims": tot_cnt,
            "answer_relevance": rel_sc,
            "honest_refusal": h_ref,
            "refusal_appropriate": ref_app,
            "writer_tokens": rec["writer_tokens"],
            "reviewer_tokens": rec["reviewer_tokens"],
            "grader_tokens": rec["grader_tokens"],
            "total_tokens": rec["total_tokens"],
            "retrieval_latency_s": rec.get("retrieval_latency_s", 0.0),
            "total_latency_s": rec["total_latency_s"],
        })

    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)
    print(f"Saved Batch evaluated metrics -> {output_csv} ({len(df)} rows)")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="OpenAI Batch API (50% off) Judge Pipeline.")
    parser.add_argument("--prepare", action="store_true", help="Build openai_batch_requests.jsonl and show cost estimate")
    parser.add_argument("--submit", action="store_true", help="Submit batch job to OpenAI (guards $4.00 cap)")
    parser.add_argument("--collect", type=str, default="", help="Collect completed batch by ID into evaluated_metrics.csv")
    parser.add_argument("--runs", default=DEFAULT_RUNS_JSONL)
    parser.add_argument("--requests-jsonl", default=DEFAULT_BATCH_IN)
    parser.add_argument("--outputs-jsonl", default=DEFAULT_BATCH_OUT)
    parser.add_argument("--output", default=DEFAULT_EVAL_CSV)
    parser.add_argument("--model", default="gpt-6-luna")
    parser.add_argument("--max-budget", type=float, default=4.0)
    parser.add_argument("--no-v1", action="store_true", help="Skip faith_v1 requests (e.g., for cross-model grid).")
    args = parser.parse_args()

    if args.prepare:
        build_batch_requests_jsonl(
            runs_jsonl=args.runs,
            out_batch_jsonl=args.requests_jsonl,
            judge_model=args.model,
            include_v1=not args.no_v1,
        )
    if args.submit:
        submit_batch(requests_jsonl=args.requests_jsonl, max_budget_usd=args.max_budget, model=args.model)
    if args.collect:
        collect_batch_results(
            batch_id=args.collect,
            runs_jsonl=args.runs,
            batch_out_jsonl=args.outputs_jsonl,
            output_csv=args.output,
            judge_model=args.model,
        )


if __name__ == "__main__":
    main()

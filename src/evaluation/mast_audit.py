"""
MAST Failure Taxonomy, Batch Audit & 3-Judge Triangulation Analyzer (Paper 1).

Aggregates strictly observed evidence across:
  1. 60-day live production telemetry (`production_longitudinal_articles.csv`)
  2. Tier 1 N=250 + Tier 2 N=80 + Cross-Model 3x3 N=360 runs & Batch evaluations
  3. 3-Judge Triangulation (`gpt-6-luna` Batch vs `gpt-6.2-sol` Cal-60 vs `mDeBERTa` NLI)
  4. Exact OpenAI Batch API token counts, USD spend, and JSON parse failure rate.

Outputs `research/results/mast_taxonomy_summary.json`.
"""
import argparse
import json
import math
import os
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import stats

RESULTS_DIR = os.path.join("research", "results")

# Official Batch API pricing per 1M tokens (50% batch discount; sync = 2x Batch)
PRICING_PER_M = {
    "gpt-6-luna": {"in": 0.05, "out": 0.25},
    "gpt-6-luna-sync": {"in": 0.10, "out": 0.50},
    "gpt-6.2-sol": {"in": 0.50, "out": 2.00},
    "gpt-4o-mini": {"in": 0.075, "out": 0.30},
}


def _safe_float(v: Any) -> float:
    try:
        x = float(v)
        return x if not math.isnan(x) else float("nan")
    except Exception:
        return float("nan")


def _pearson_spearman(x: pd.Series, y: pd.Series) -> Dict[str, Any]:
    df = pd.DataFrame({"x": pd.to_numeric(x, errors="coerce"), "y": pd.to_numeric(y, errors="coerce")}).dropna()
    if len(df) < 3 or df["x"].nunique() < 2 or df["y"].nunique() < 2:
        return {"n": int(len(df)), "pearson_r": None, "pearson_p": None, "spearman_rho": None, "spearman_p": None, "mae": None}
    pr, pp = stats.pearsonr(df["x"], df["y"])
    sr, sp = stats.spearmanr(df["x"], df["y"])
    mae = float((df["x"] - df["y"]).abs().mean())
    return {
        "n": int(len(df)),
        "pearson_r": round(float(pr), 4),
        "pearson_p": float(f"{pp:.4e}"),
        "spearman_rho": round(float(sr), 4),
        "spearman_p": float(f"{sp:.4e}"),
        "mae": round(mae, 4),
    }


def audit_batch_jsonl(path: str, model_key: str) -> Dict[str, Any]:
    if not os.path.isfile(path):
        return {"exists": False}
    reqs = 0
    http_err = 0
    json_parse_err = 0
    in_tok = 0
    out_tok = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            reqs += 1
            obj = json.loads(line)
            resp = obj.get("response") or {}
            if obj.get("error") or resp.get("status_code") != 200:
                http_err += 1
                continue
            body = resp.get("body") or {}
            usage = body.get("usage") or {}
            in_tok += int(usage.get("prompt_tokens", 0))
            out_tok += int(usage.get("completion_tokens", 0))
            choices = body.get("choices") or []
            txt = ((choices[0].get("message") or {}).get("content", "")) if choices else ""
            try:
                import re
                m = re.search(r"\{.*\}", txt or "", flags=re.DOTALL)
                if not m:
                    json_parse_err += 1
                else:
                    json.loads(m.group(0))
            except Exception:
                json_parse_err += 1
    p = PRICING_PER_M.get(model_key, {"in": 0.05, "out": 0.25})
    usd = (in_tok / 1e6) * p["in"] + (out_tok / 1e6) * p["out"]
    return {
        "exists": True,
        "model": model_key,
        "requests": reqs,
        "http_errors": http_err,
        "json_parse_errors": json_parse_err,
        "parse_error_rate_pct": round((http_err + json_parse_err) / max(1, reqs) * 100.0, 4),
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "usd_cost": round(usd, 4),
    }


def analyze_mast_and_triangulation(
    prod_csv: str = os.path.join(RESULTS_DIR, "production_longitudinal_articles.csv"),
    tier1_runs: str = os.path.join(RESULTS_DIR, "ablation_runs.jsonl"),
    tier1_eval: str = os.path.join(RESULTS_DIR, "evaluated_metrics.csv"),
    tier2_eval: str = os.path.join(RESULTS_DIR, "tier2_evaluated_metrics.csv"),
    cm_runs: str = os.path.join(RESULTS_DIR, "cross_model_all_360.jsonl"),
    cal_eval: str = os.path.join(RESULTS_DIR, "calibration_60_gpt62sol.csv"),
    nli_t1: str = os.path.join(RESULTS_DIR, "nli_judge_scores.csv"),
    nli_t2: str = os.path.join(RESULTS_DIR, "tier2_nli_scores.csv"),
    out_json: str = os.path.join(RESULTS_DIR, "mast_taxonomy_summary.json"),
) -> Dict[str, Any]:
    report: Dict[str, Any] = {}

    # 1. Production MAST Failure Study (N=60)
    if os.path.isfile(prod_csv):
        dp = pd.read_csv(prod_csv)
        rev_loop = int((dp["fact_check_revisions"] >= 2).sum())
        max_rev = int((dp["fact_check_revisions"] >= 3).sum())
        fc_fail = dp[dp["fact_check_passed"] == False]
        cohere_fail = int(
            fc_fail["writer_model"].astype(str).str.contains("cohere", case=False).sum()
            + fc_fail["reviewer_model"].astype(str).str.contains("cohere", case=False).sum()
        )
        bypass = int((fc_fail["final_check_passed"] == True).sum())
        token_bloat = int((dp["total_tokens"] >= 35000).sum())
        report["production_mast"] = {
            "total_articles": int(len(dp)),
            "clean_iter1_pass": int((dp["fact_check_revisions"] == 1).sum()),
            "revised_eventually_passed": int(((dp["fact_check_revisions"] > 1) & (dp["fact_check_passed"] == True)).sum()),
            "fact_check_failed_max_retries": int(len(fc_fail)),
            "multi_revision_overhead_pct": round(rev_loop / len(dp) * 100.0, 2),
            "max_retry_exhaustion_pct": round(max_rev / len(dp) * 100.0, 2),
            "cohere_involved_in_failures": cohere_fail,
            "gate_bypass_published_despite_fc_fail": bypass,
            "extreme_token_bloat_ge_35k": token_bloat,
            "peak_tokens": int(dp["total_tokens"].max()),
            "mean_tokens": round(float(dp["total_tokens"].mean()), 1),
            "mean_latency_s": round(float(dp["total_latency"].mean()), 1),
            "mast_categories_counts": {
                "MAST-StepBudget/Max-Retry Escalation (rev=3)": max_rev,
                "MAST-Model Heterogeneity Looping (Cohere pair fail)": int(
                    ((dp["writer_model"].astype(str).str.contains("cohere")) | (dp["reviewer_model"].astype(str).str.contains("cohere"))).loc[fc_fail.index].sum()
                ),
                "MAST-Gate Bypass (FC Fail -> Final Check >=92 Pass)": bypass,
                "MAST-Token Bloat (>=35k tokens/article)": token_bloat,
            },
        }

    # 2. Experimental MAST Modes (Retrieval Miss, Rewrite Regression, Surgical Near-Miss/Ping-Pong, Cross-Model)
    exp_mast: Dict[str, Any] = {}
    if os.path.isfile(tier1_runs):
        df_r = pd.DataFrame([json.loads(l) for l in open(tier1_runs, encoding="utf-8") if l.strip()])
        ind = df_r[df_r["strata"] != "out_of_context"]
        false_ref = {}
        for arm, g in ind.groupby("system_arm"):
            m = g["draft_final"].astype(str).str.contains(
                "tidak terdapat informasi|tidak tersedia dalam konteks|tidak ditemukan dalam konteks", case=False, na=False
            )
            false_ref[arm] = {"count": int(m.sum()), "total_in_domain": int(len(g)), "pct": round(float(m.mean() * 100.0), 2)}
        surg = df_r[df_r["system_arm"] == "S3-Surgical"]
        s_fail = surg[surg["is_passed"] == False]
        dropped = (s_fail["vap_final"].fillna(1.0) < s_fail["vap_v1"].fillna(1.0) - 1e-4)
        near_miss_clean = int(((s_fail["vap_final"].fillna(0) >= 0.90) & (~dropped)).sum())
        ping_pong = int(dropped.sum())
        sub_threshold = int(((s_fail["vap_final"].fillna(0) < 0.90) & (~dropped)).sum())
        exp_mast["retrieval_induced_false_refusal"] = false_ref
        exp_mast["acv_surgical_exit_breakdown"] = {
            "total": int(len(surg)),
            "passed": int((surg["is_passed"] == True).sum()),
            "max_retry_failed": int(len(s_fail)),
            "near_miss_vap_ge_090_monotonic": near_miss_clean,
            "late_stage_regression_vap_drop": ping_pong,
            "low_initial_vap_lt_090": sub_threshold,
        }

    reg_arms: Dict[str, Any] = {}
    for p in (tier1_eval, tier2_eval):
        if os.path.isfile(p):
            de = pd.read_csv(p)
            for arm in ("B3", "S2", "S3-Prose", "S3-Surgical"):
                sub = de[de["system_arm"] == arm]
                if sub.empty or "correction_efficacy_delta" not in sub.columns:
                    continue
                neg = int((pd.to_numeric(sub["correction_efficacy_delta"], errors="coerce") < -1e-4).sum())
                pos = int((pd.to_numeric(sub["correction_efficacy_delta"], errors="coerce") > 1e-4).sum())
                reg_arms[arm] = {
                    "n": int(len(sub)),
                    "improved_count": pos,
                    "regressed_faithfulness_count": neg,
                    "regressed_faithfulness_pct": round(neg / len(sub) * 100.0, 2),
                }
    exp_mast["rewrite_faithfulness_regression"] = reg_arms

    if os.path.isfile(cm_runs):
        dcm = pd.DataFrame([json.loads(l) for l in open(cm_runs, encoding="utf-8") if l.strip()])
        cm_fail = []
        for (w, r), g in dcm.groupby(["writer_model", "reviewer_model"]):
            cm_fail.append({
                "writer": w.split("/")[-1],
                "reviewer": r.split("/")[-1],
                "n": int(len(g)),
                "pass_rate_pct": round(float((g["is_passed"] == True).mean() * 100.0), 2),
                "mean_tokens": round(float(g["total_tokens"].mean()), 1),
                "mean_revisions": round(float(g["revision_count"].mean()), 2),
            })
        exp_mast["cross_model_verification_failure_modes"] = cm_fail

    report["experimental_mast"] = exp_mast

    # 3. 3-Judge Triangulation
    tri: Dict[str, Any] = {}
    if os.path.isfile(cal_eval):
        dcal = pd.read_csv(cal_eval)
        dcal_non_ooc = dcal[dcal["split"] != "out_of_context"]
        tri["gpt62sol_summary_n60"] = (
            dcal.groupby("system_arm")[["faithfulness_final", "answer_relevance"]]
            .mean().round(4).to_dict(orient="index")
        )
        if os.path.isfile(tier1_eval):
            dt1 = pd.read_csv(tier1_eval)
            merged_cal = dcal.merge(
                dt1[["topic_id", "system_arm", "faithfulness_final", "answer_relevance"]],
                on=["topic_id", "system_arm"], suffixes=("_gpt62sol", "_gpt6luna"),
            )
            m_no_ooc = merged_cal[merged_cal["split"] != "out_of_context"]
            tri["gpt6luna_vs_gpt62sol_all60"] = _pearson_spearman(
                merged_cal["faithfulness_final_gpt6luna"], merged_cal["faithfulness_final_gpt62sol"]
            )
            tri["gpt6luna_vs_gpt62sol_non_ooc"] = _pearson_spearman(
                m_no_ooc["faithfulness_final_gpt6luna"], m_no_ooc["faithfulness_final_gpt62sol"]
            )
            if os.path.isfile(nli_t1):
                dn1 = pd.read_csv(nli_t1)
                m_nli_cal = dcal.merge(dn1[["topic_id", "system_arm", "nli_entail_ratio"]], on=["topic_id", "system_arm"])
                m_nc_no_ooc = m_nli_cal[m_nli_cal["split"] != "out_of_context"]
                tri["gpt62sol_vs_mdeberta_nli_non_ooc"] = _pearson_spearman(
                    m_nc_no_ooc["faithfulness_final"], m_nc_no_ooc["nli_entail_ratio"]
                )

    if os.path.isfile(tier1_eval) and os.path.isfile(nli_t1):
        dt1 = pd.read_csv(tier1_eval)
        dn1 = pd.read_csv(nli_t1)
        m1 = dt1.merge(dn1[["topic_id", "system_arm", "nli_entail_ratio"]], on=["topic_id", "system_arm"])
        m1_no_ooc = m1[m1["split"] != "out_of_context"]
        tri["tier1_gpt6luna_vs_mdeberta_nli_all"] = _pearson_spearman(m1["faithfulness_final"], m1["nli_entail_ratio"])
        tri["tier1_gpt6luna_vs_mdeberta_nli_non_ooc"] = _pearson_spearman(m1_no_ooc["faithfulness_final"], m1_no_ooc["nli_entail_ratio"])

    if os.path.isfile(tier2_eval) and os.path.isfile(nli_t2):
        dt2 = pd.read_csv(tier2_eval)
        dn2 = pd.read_csv(nli_t2)
        m2 = dt2.merge(dn2[["topic_id", "system_arm", "nli_entail_ratio"]], on=["topic_id", "system_arm"])
        m2_no_ooc = m2[(m2["split"] != "out_of_context") & (m2["system_arm"] != "B0")]
        tri["tier2_gpt6luna_vs_mdeberta_nli_rag_non_ooc"] = _pearson_spearman(m2_no_ooc["faithfulness_final"], m2_no_ooc["nli_entail_ratio"])

    report["three_judge_triangulation"] = tri

    # 4. OpenAI Batch Audit
    cm_batch_p = os.path.join(RESULTS_DIR, "cross_model_batch_outputs.jsonl")
    cm_sync_p = os.path.join(RESULTS_DIR, "cross_model_sync_outputs.jsonl")
    batches = {
        "cal60_gpt62sol": audit_batch_jsonl(os.path.join(RESULTS_DIR, "cal_batch_outputs.jsonl"), "gpt-6.2-sol"),
        "tier1_gpt6luna": audit_batch_jsonl(os.path.join(RESULTS_DIR, "batch_outputs.jsonl"), "gpt-6-luna"),
        "tier2_gpt6luna": audit_batch_jsonl(os.path.join(RESULTS_DIR, "tier2_batch_outputs.jsonl"), "gpt-6-luna"),
        "crossmodel_gpt6luna": (
            audit_batch_jsonl(cm_batch_p, "gpt-6-luna")
            if os.path.isfile(cm_batch_p)
            else audit_batch_jsonl(cm_sync_p, "gpt-6-luna-sync")
        ),
    }
    total_usd = sum(b.get("usd_cost", 0.0) for b in batches.values() if b.get("exists"))
    total_reqs = sum(b.get("requests", 0) for b in batches.values() if b.get("exists"))
    total_errs = sum(b.get("http_errors", 0) + b.get("json_parse_errors", 0) for b in batches.values() if b.get("exists"))
    report["openai_batch_audit"] = {
        "batches": batches,
        "total_requests": total_reqs,
        "total_errors": total_errs,
        "overall_error_rate_pct": round(total_errs / max(1, total_reqs) * 100.0, 4),
        "total_usd_cost": round(total_usd, 4),
    }

    os.makedirs(os.path.dirname(out_json) or ".", exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="MAST Failure Taxonomy & 3-Judge Triangulation Audit")
    parser.add_argument("--out-json", default=os.path.join(RESULTS_DIR, "mast_taxonomy_summary.json"))
    args = parser.parse_args()
    rep = analyze_mast_and_triangulation(out_json=args.out_json)
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

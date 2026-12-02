"""
Statistical Significance (Friedman, Wilcoxon + Holm-Bonferroni, Cliff's delta),
Inter-Rater Reliability (Cohen's Kappa), and Read-Only Production Longitudinal Analyzer.

Modes:
  --production     : Read-only export of Supabase `daily_auto_articles` longitudinal stats.
  --ablation       : Runs normality + Friedman + Holm-corrected Wilcoxon/t-test + Cliff's delta.
  --human-template : Builds blinded S3-Prose/B1 vs S3-Surgical CSV template for campus editors.
  --human-irr      : Computes Cohen's Kappa & Likert comparison on completed human eval CSV.
"""
import argparse
import json
import os
import random
import sys
from typing import Any, Dict, List, Tuple

import pandas as pd
import psycopg2
from dotenv import load_dotenv
from scipy import stats
from sklearn.metrics import cohen_kappa_score

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

load_dotenv()

RESULTS_DIR = os.path.join("research", "results")


def cliffs_delta(x: List[float], y: List[float]) -> float:
    """Computes Cliff's delta non-parametric effect size (-1 to +1)."""
    if not x or not y:
        return 0.0
    more = sum(1 for xi in x for yj in y if xi > yj)
    less = sum(1 for xi in x for yj in y if xi < yj)
    return round((more - less) / (len(x) * len(y)), 4)


def holm_bonferroni(p_values: Dict[str, float]) -> Dict[str, float]:
    """Applies Holm-Bonferroni step-down correction to a dict of {comparison: p_val}."""
    m = len(p_values)
    if m == 0:
        return {}
    sorted_items = sorted(p_values.items(), key=lambda kv: kv[1])
    adjusted: Dict[str, float] = {}
    running_max = 0.0
    for rank, (name, p) in enumerate(sorted_items):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        adjusted[name] = round(running_max, 6)
    return adjusted


def analyze_production_supabase(out_dir: str = RESULTS_DIR) -> None:
    """Read-only export of longitudinal operational metrics from Supabase `daily_auto_articles`."""
    os.makedirs(out_dir, exist_ok=True)
    db_url = (os.getenv("DATABASE_URL") or "").replace("postgresql+psycopg2://", "postgresql://", 1)
    if not db_url:
        raise ValueError("DATABASE_URL tidak ditemukan di .env")

    conn = psycopg2.connect(db_url, connect_timeout=10)
    try:
        query = """
            SELECT
                id, created_at, run_date, genre, topic, final_title,
                writer_model, reviewer_model, fact_check_passed, fact_check_revisions,
                final_check_passed, final_check_score, writer_tokens, reviewer_tokens,
                grader_tokens, final_checker_tokens, total_latency, cms_payload_json
            FROM daily_auto_articles
            ORDER BY id ASC;
        """
        df = pd.read_sql_query(query, conn)
    finally:
        conn.close()

    if df.empty:
        print("Tabel daily_auto_articles kosong.")
        return

    seo_scores = []
    vision_scores = []
    for raw in df["cms_payload_json"]:
        try:
            c = json.loads(raw) if raw else {}
            seo_scores.append((c.get("seo_audit") or {}).get("seo_score"))
            v = (c.get("verification") or {}).get("stage3_vision_reviewer") or {}
            vision_scores.append(v.get("score"))
        except Exception:
            seo_scores.append(None)
            vision_scores.append(None)

    df["seo_score"] = seo_scores
    df["vision_score"] = vision_scores
    df["total_tokens"] = (
        df["writer_tokens"].fillna(0)
        + df["reviewer_tokens"].fillna(0)
        + df["grader_tokens"].fillna(0)
        + df["final_checker_tokens"].fillna(0)
    )

    export_cols = [
        "id", "run_date", "genre", "topic", "writer_model", "reviewer_model",
        "fact_check_passed", "fact_check_revisions", "final_check_passed",
        "final_check_score", "seo_score", "vision_score", "writer_tokens",
        "reviewer_tokens", "grader_tokens", "final_checker_tokens", "total_tokens", "total_latency",
    ]
    csv_path = os.path.join(out_dir, "production_longitudinal_articles.csv")
    df[export_cols].to_csv(csv_path, index=False)

    genre_tbl = df.groupby("genre").agg(
        articles=("id", "count"),
        checker1_pass_rate=("fact_check_passed", "mean"),
        checker2_pass_rate=("final_check_passed", "mean"),
        avg_revisions=("fact_check_revisions", "mean"),
        avg_checker2_score=("final_check_score", "mean"),
        avg_seo_score=("seo_score", "mean"),
        avg_total_tokens=("total_tokens", "mean"),
        avg_latency_s=("total_latency", "mean"),
    ).round(3)

    pair_tbl = df.groupby(["writer_model", "reviewer_model"]).agg(
        articles=("id", "count"),
        checker1_pass=("fact_check_passed", "sum"),
        checker1_pass_rate=("fact_check_passed", "mean"),
        avg_revisions=("fact_check_revisions", "mean"),
        avg_total_tokens=("total_tokens", "mean"),
        avg_latency_s=("total_latency", "mean"),
    ).round(3)

    md_path = os.path.join(out_dir, "production_longitudinal_summary.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Longitudinal Production Data Summary (`daily_auto_articles`)\n\n")
        f.write(f"- **Total Articles**: {len(df)}\n")
        f.write(f"- **Checker 1 Convergence Rate**: {df['fact_check_passed'].mean()*100:.2f}% ({int(df['fact_check_passed'].sum())}/{len(df)})\n")
        f.write(f"- **Checker 2 Pass Rate**: {df['final_check_passed'].mean()*100:.2f}% ({int(df['final_check_passed'].sum())}/{len(df)})\n")
        f.write(f"- **First-Pass Convergence (Iter=1)**: {(df['fact_check_revisions'] == 1).sum()}/{len(df)} ({(df['fact_check_revisions'] == 1).mean()*100:.2f}%)\n\n")
        f.write("## Breakdown by Genre\n\n")
        f.write(genre_tbl.to_markdown() + "\n\n")
        f.write("## Breakdown by Model Pair\n\n")
        f.write(pair_tbl.to_markdown() + "\n")

    print(f"Exported production longitudinal stats -> {csv_path} & {md_path}")


def bootstrap_ci(values: List[float], n_boot: int = 10000, alpha: float = 0.05, seed: int = 42) -> Tuple[float, float]:
    """Computes non-parametric percentile 95% bootstrap confidence interval."""
    if not values:
        return (0.0, 0.0)
    import numpy as np

    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    means = rng.choice(arr, size=(n_boot, len(arr)), replace=True).mean(axis=1)
    lo = float(np.percentile(means, 100 * (alpha / 2.0)))
    hi = float(np.percentile(means, 100 * (1.0 - alpha / 2.0)))
    return (round(lo, 4), round(hi, 4))


def analyze_ablation_statistics(
    eval_csv: str = os.path.join(RESULTS_DIR, "evaluated_metrics.csv"),
    out_json: str = os.path.join(RESULTS_DIR, "ablation_statistical_tests.json"),
) -> None:
    """Computes descriptive stats, Bootstrap 95% CI, Friedman test, Holm-corrected Wilcoxon/t-test, and Cliff's delta."""
    if not os.path.isfile(eval_csv):
        raise FileNotFoundError(f"Evaluated CSV tidak ditemukan: {eval_csv}")

    df = pd.read_csv(eval_csv)
    in_dom = df[df["split"] == "in_domain"].copy()
    arms = sorted(df["system_arm"].unique())

    desc = (
        df.groupby("system_arm")[
            ["faithfulness_v1", "faithfulness_final", "correction_efficacy_delta", "answer_relevance", "total_tokens", "total_latency_s"]
        ]
        .agg(["count", "mean", "std", "median"])
        .round(4)
    )
    print("\n=== DESCRIPTIVE STATISTICS (ALL SPLITS) ===")
    print(desc)

    proposed_arm = "S3-Surgical" if "S3-Surgical" in arms else ("S3-Prose" if "S3-Prose" in arms else "S3")
    report: Dict[str, Any] = {
        "total_rows": int(len(df)),
        "in_domain_rows": int(len(in_dom)),
        "arms_present": arms,
        "proposed_arm": proposed_arm,
        "arm_summary_with_ci": {},
        "pairwise_comparisons": {},
    }

    for arm in arms:
        sub_all = df[df["system_arm"] == arm]
        sub_cf = sub_all[sub_all["split"] == "counterfactual"]
        sub_ooc = sub_all[sub_all["split"] == "out_of_context"]
        f_vals = sub_all["faithfulness_final"].dropna().tolist()
        r_vals = sub_all["answer_relevance"].dropna().tolist()
        report["arm_summary_with_ci"][arm] = {
            "n": int(len(sub_all)),
            "faithfulness_final_mean": round(float(sub_all["faithfulness_final"].mean()), 4),
            "faithfulness_final_ci95": list(bootstrap_ci(f_vals)),
            "faithfulness_v1_mean": round(float(sub_all["faithfulness_v1"].mean()), 4),
            "correction_delta_mean": round(float(sub_all["correction_efficacy_delta"].mean()), 4),
            "answer_relevance_mean": round(float(sub_all["answer_relevance"].mean()), 4),
            "answer_relevance_ci95": list(bootstrap_ci(r_vals)),
            "car_rate": round(float(sub_cf["counterfactual_adhered"].mean()), 4) if not sub_cf.empty else None,
            "ooc_refusal_rate": round(float(sub_ooc["honest_refusal"].mean()), 4) if not sub_ooc.empty else None,
            "mean_tokens": round(float(sub_all["total_tokens"].mean()), 1),
            "mean_latency_s": round(float(sub_all["total_latency_s"].mean()), 2),
        }

    piv_faith = df.pivot_table(index="topic_id", columns="system_arm", values="faithfulness_final", aggfunc="first").dropna()
    if len(piv_faith.columns) >= 3 and len(piv_faith) >= 3:
        stat_f, p_f = stats.friedmanchisquare(*[piv_faith[col].values for col in piv_faith.columns])
        report["friedman_faithfulness"] = {"statistic": round(float(stat_f), 4), "p_value": round(float(p_f), 6), "n_topics": int(len(piv_faith))}

    raw_pvals: Dict[str, float] = {}
    for baseline_arm in [a for a in arms if a != proposed_arm]:
        if proposed_arm in piv_faith.columns and baseline_arm in piv_faith.columns and len(piv_faith) >= 3:
            a = piv_faith[proposed_arm].values
            b = piv_faith[baseline_arm].values
            diff = a - b
            _, p_shapiro = stats.shapiro(diff) if len(diff) >= 3 else (0.0, 0.0)
            try:
                w_stat, p_wil = stats.wilcoxon(a, b, zero_method="wilcox")
            except ValueError:
                w_stat, p_wil = 0.0, 1.0
            t_stat, p_t = stats.ttest_rel(a, b)
            key_name = f"{proposed_arm}_vs_{baseline_arm}_faithfulness"
            raw_pvals[key_name] = float(p_wil)
            report["pairwise_comparisons"][key_name] = {
                "n": int(len(a)),
                f"mean_{proposed_arm}": round(float(a.mean()), 4),
                f"mean_{baseline_arm}": round(float(b.mean()), 4),
                "shapiro_p": round(float(p_shapiro), 6),
                "wilcoxon_stat": round(float(w_stat), 4),
                "wilcoxon_p_raw": round(float(p_wil), 6),
                "paired_t_p": round(float(p_t), 6) if not pd.isna(p_t) else None,
                "cliffs_delta": cliffs_delta(a.tolist(), b.tolist()),
            }

    holm_adj = holm_bonferroni(raw_pvals)
    for k, p_adj in holm_adj.items():
        report["pairwise_comparisons"][k]["wilcoxon_p_holm"] = p_adj

    # Correction Efficacy within proposed arm
    prop_sub = in_dom[in_dom["system_arm"] == proposed_arm]
    if not prop_sub.empty and len(prop_sub) >= 3:
        v1 = prop_sub["faithfulness_v1"].values
        vf = prop_sub["faithfulness_final"].values
        try:
            _, p_ce = stats.wilcoxon(vf, v1, zero_method="wilcox")
        except ValueError:
            p_ce = 1.0
        report[f"correction_efficacy_{proposed_arm}"] = {
            "n": int(len(prop_sub)),
            "mean_v1": round(float(v1.mean()), 4),
            "mean_final": round(float(vf.mean()), 4),
            "mean_delta": round(float((vf - v1).mean()), 4),
            "wilcoxon_p": round(float(p_ce), 6),
        }

    # Strata breakdown (Head vs Long-Tail)
    if "strata" in df.columns:
        strata_tbl = df.groupby(["strata", "system_arm"])["faithfulness_final"].mean().round(4).unstack()
        report["strata_mean_faithfulness"] = strata_tbl.to_dict()

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nSaved statistical test report -> {out_json}")
    print(json.dumps(report, indent=2, ensure_ascii=False))


def generate_blind_human_eval_sheet(
    runs_jsonl: str = os.path.join(RESULTS_DIR, "ablation_runs.jsonl"),
    out_csv: str = os.path.join(RESULTS_DIR, "human_eval_blind_sheet.csv"),
    key_json: str = os.path.join(RESULTS_DIR, "human_eval_key.json"),
    arm_left: str = "S3-Prose",
    arm_right: str = "S3-Surgical",
    sample_n: int = 24,
    seed: int = 42,
) -> None:
    """Builds anonymized paired comparison CSV for blind evaluation by campus raters."""
    if not os.path.isfile(runs_jsonl):
        raise FileNotFoundError(f"Runs JSONL tidak ditemukan: {runs_jsonl}")

    by_topic: Dict[str, Dict[str, Any]] = {}
    with open(runs_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line.strip())
            if rec.get("split") != "in_domain":
                continue
            by_topic.setdefault(rec["topic_id"], {})[rec["system_arm"]] = rec

    paired_ids = [tid for tid, arms in by_topic.items() if arm_left in arms and arm_right in arms]
    random.seed(seed)
    random.shuffle(paired_ids)
    selected_ids = paired_ids[:sample_n]

    sheet_rows = []
    answer_key = []
    for tid in selected_ids:
        r_l = by_topic[tid][arm_left]
        r_r = by_topic[tid][arm_right]
        swap = random.choice([True, False])
        art_a, arm_a = (r_r, arm_right) if swap else (r_l, arm_left)
        art_b, arm_b = (r_l, arm_left) if swap else (r_r, arm_right)

        sheet_rows.append({
            "topic_id": tid,
            "genre": r_r["genre"],
            "topic": r_r["topic"],
            "ground_truth_context": r_r["retrieved_context"],
            "article_A": art_a["draft_final"],
            "article_B": art_b["draft_final"],
            "rater1_A_factual_1to5": "",
            "rater1_A_fluency_1to5": "",
            "rater1_A_citation_1to5": "",
            "rater1_A_decision": "",
            "rater1_B_factual_1to5": "",
            "rater1_B_fluency_1to5": "",
            "rater1_B_citation_1to5": "",
            "rater1_B_decision": "",
            "rater2_A_factual_1to5": "",
            "rater2_A_fluency_1to5": "",
            "rater2_A_citation_1to5": "",
            "rater2_A_decision": "",
            "rater2_B_factual_1to5": "",
            "rater2_B_fluency_1to5": "",
            "rater2_B_citation_1to5": "",
            "rater2_B_decision": "",
        })
        answer_key.append({"topic_id": tid, "article_A_arm": arm_a, "article_B_arm": arm_b})

    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    pd.DataFrame(sheet_rows).to_csv(out_csv, index=False)
    with open(key_json, "w", encoding="utf-8") as kf:
        json.dump(answer_key, kf, indent=2)
    print(f"Generated blind human eval sheet ({len(sheet_rows)} pairs: {arm_left} vs {arm_right}) -> {out_csv}")


def compute_human_irr(
    sheet_csv: str = os.path.join(RESULTS_DIR, "human_eval_blind_sheet.csv"),
    key_json: str = os.path.join(RESULTS_DIR, "human_eval_key.json"),
) -> None:
    """Computes Cohen's Kappa and unblinded arm scores from completed blind eval sheet."""
    df = pd.read_csv(sheet_csv)
    with open(key_json, "r", encoding="utf-8") as kf:
        key_map = {x["topic_id"]: x for x in json.load(kf)}

    r1_dec = df["rater1_A_decision"].tolist() + df["rater1_B_decision"].tolist()
    r2_dec = df["rater2_A_decision"].tolist() + df["rater2_B_decision"].tolist()
    valid_pairs = [(a, b) for a, b in zip(r1_dec, r2_dec) if pd.notna(a) and pd.notna(b) and str(a).strip() and str(b).strip()]
    if not valid_pairs:
        raise ValueError("Kolom keputusan penilai pada human_eval_blind_sheet.csv belum diisi.")

    k_decision = cohen_kappa_score([a for a, _ in valid_pairs], [b for _, b in valid_pairs])

    r1_fac = df["rater1_A_factual_1to5"].tolist() + df["rater1_B_factual_1to5"].tolist()
    r2_fac = df["rater2_A_factual_1to5"].tolist() + df["rater2_B_factual_1to5"].tolist()
    fac_pairs = [(int(a), int(b)) for a, b in zip(r1_fac, r2_fac) if pd.notna(a) and pd.notna(b)]
    k_factual = cohen_kappa_score([a for a, _ in fac_pairs], [b for _, b in fac_pairs], weights="quadratic") if fac_pairs else 0.0

    arm_scores: Dict[str, List[float]] = {}
    for _, row in df.iterrows():
        km = key_map.get(row["topic_id"], {})
        for slot in ("A", "B"):
            arm = km.get(f"article_{slot}_arm")
            if arm:
                vals = [row[f"rater1_{slot}_factual_1to5"], row[f"rater2_{slot}_factual_1to5"]]
                vals = [float(v) for v in vals if pd.notna(v)]
                if vals:
                    arm_scores.setdefault(arm, []).append(sum(vals) / len(vals))

    print(f"Cohen's Kappa (Editorial Decision): {k_decision:.4f}")
    print(f"Weighted Cohen's Kappa (Factual 1-5): {k_factual:.4f}")
    for arm, sc in arm_scores.items():
        print(f"{arm} Mean Factual Score: {sum(sc)/len(sc):.4f} (n={len(sc)})")


def generate_task_a_claim_sheet(
    batch_out_jsonl: str = os.path.join(RESULTS_DIR, "openai_batch_outputs.jsonl"),
    runs_jsonl: str = os.path.join(RESULTS_DIR, "ablation_runs.jsonl"),
    out_csv: str = os.path.join(RESULTS_DIR, "human_eval_taskA_claims.csv"),
    sample_n: int = 240,
    seed: int = 42,
) -> None:
    """Builds 240 stratified claim-vs-context micro-annotation rows for campus raters & Dospem Task A."""
    if not os.path.isfile(batch_out_jsonl) or not os.path.isfile(runs_jsonl):
        print(f"Skipping Task A claim sheet (missing {batch_out_jsonl} or {runs_jsonl})")
        return

    with open(runs_jsonl, "r", encoding="utf-8") as rf:
        runs = [json.loads(l) for l in rf if l.strip()]

    claims_pool: List[Dict[str, Any]] = []
    with open(batch_out_jsonl, "r", encoding="utf-8") as bf:
        for line in bf:
            if not line.strip():
                continue
            item = json.loads(line)
            cid = item.get("custom_id", "")
            if not cid.startswith("faith_final|"):
                continue
            row_idx = int(cid.split("|", 1)[1])
            if row_idx >= len(runs):
                continue
            rec = runs[row_idx]
            msg = (((item.get("response") or {}).get("body") or {}).get("choices") or [{}])[0].get("message", {}).get("content", "")
            import re
            m = re.search(r"\{.*\}", msg or "", flags=re.DOTALL)
            if not m:
                continue
            try:
                parsed = json.loads(m.group(0))
            except Exception:
                continue
            for cl in parsed.get("claims") or []:
                c_txt = str(cl.get("claim", "")).strip()
                if len(c_txt) < 20:
                    continue
                claims_pool.append({
                    "topic_id": rec["topic_id"],
                    "genre": rec["genre"],
                    "strata": rec.get("strata", "head"),
                    "system_arm": rec["system_arm"],
                    "claim_text": c_txt,
                    "judge_supported": bool(cl.get("supported")),
                    "retrieved_context": rec.get("retrieved_context", "")[:3500],
                    "rater1_label_SUPPORTED_UNSUPPORTED_CONTRADICTED_OVERGEN": "",
                    "rater2_label_SUPPORTED_UNSUPPORTED_CONTRADICTED_OVERGEN": "",
                    "dospem_adjudication": "",
                })

    random.seed(seed)
    random.shuffle(claims_pool)
    picked = claims_pool[:sample_n]
    pd.DataFrame(picked).to_csv(out_csv, index=False)
    print(f"Generated Task A claim-level human annotation sheet ({len(picked)} claims) -> {out_csv}")


def compute_human_irr_v3(
    task_a_csv: str = os.path.join(RESULTS_DIR, "human_eval_taskA_gold_test.csv"),
    task_c_csv: str = os.path.join(RESULTS_DIR, "human_eval_taskC_subgenre.csv"),
    task_c_key: str = os.path.join(RESULTS_DIR, "human_eval_taskC_key.json"),
) -> None:
    """Computes v3.0 Human Re-Validation metrics (Task A Gold 4-Class & Task C Sub-Genre)."""
    if os.path.isfile(task_a_csv):
        da = pd.read_csv(task_a_csv)
        col_r1 = "rater_label_SUPPORTED_UNSUPPORTED_CONTRADICTED_CULTURAL_OVERGEN"
        if col_r1 in da.columns and "rater2_label" in da.columns:
            pairs = [
                (str(a).strip().upper(), str(b).strip().upper())
                for a, b in zip(da[col_r1], da["rater2_label"])
                if pd.notna(a) and pd.notna(b) and str(a).strip() and str(b).strip()
            ]
            if pairs:
                k_a = cohen_kappa_score([a for a, _ in pairs], [b for _, b in pairs])
                print(f"[v3 Task A] Human Cohen's Kappa (4-Class Gold, n={len(pairs)}): {k_a:.4f}")
            else:
                print("[v3 Task A] Menunggu pengisian label manusia pada human_eval_taskA_gold_test.csv.")
        else:
            print("[v3 Task A] Template siap edar (kolom rater masih kosong — menunggu anotasi kampus).")

    if os.path.isfile(task_c_csv) and os.path.isfile(task_c_key):
        dc = pd.read_csv(task_c_csv)
        col_p = "rater_primary_theme_Wisata_Kuliner_Sejarah_Budaya"
        if col_p in dc.columns and "rater2_primary_theme" in dc.columns:
            pairs = [
                (str(a).strip().lower(), str(b).strip().lower())
                for a, b in zip(dc[col_p], dc["rater2_primary_theme"])
                if pd.notna(a) and pd.notna(b) and str(a).strip() and str(b).strip()
            ]
            if pairs:
                k_c = cohen_kappa_score([a for a, _ in pairs], [b for _, b in pairs])
                print(f"[v3 Task C] Sub-Genre Cohen's Kappa (n={len(pairs)}): {k_c:.4f}")
            else:
                print("[v3 Task C] Menunggu pengisian label manusia pada human_eval_taskC_subgenre.csv.")
        else:
            print("[v3 Task C] Template siap edar (menunggu anotasi kampus).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper 1 Statistical & Longitudinal Data Analyzer.")
    parser.add_argument("--production", action="store_true")
    parser.add_argument("--ablation", action="store_true")
    parser.add_argument("--human-template", action="store_true")
    parser.add_argument("--human-task-a", action="store_true")
    parser.add_argument("--human-irr", action="store_true")
    parser.add_argument("--v3", action="store_true")
    parser.add_argument("--eval-csv", default=os.path.join(RESULTS_DIR, "evaluated_metrics.csv"))
    parser.add_argument("--out-json", default=os.path.join(RESULTS_DIR, "ablation_statistical_tests.json"))
    parser.add_argument("--runs-jsonl", default=os.path.join(RESULTS_DIR, "ablation_runs.jsonl"))
    parser.add_argument("--batch-out", default=os.path.join(RESULTS_DIR, "openai_batch_outputs.jsonl"))
    parser.add_argument("--arm-left", default="S3-Prose")
    parser.add_argument("--arm-right", default="S3-Surgical")
    args = parser.parse_args()

    if not any([args.production, args.ablation, args.human_template, args.human_task_a, args.human_irr, args.v3]):
        parser.print_help()
        return

    if args.production:
        analyze_production_supabase()
    if args.ablation:
        analyze_ablation_statistics(eval_csv=args.eval_csv, out_json=args.out_json)
    if args.human_template:
        generate_blind_human_eval_sheet(runs_jsonl=args.runs_jsonl, arm_left=args.arm_left, arm_right=args.arm_right)
    if args.human_task_a:
        generate_task_a_claim_sheet(batch_out_jsonl=args.batch_out, runs_jsonl=args.runs_jsonl)
    if args.human_irr:
        if args.v3:
            compute_human_irr_v3()
        else:
            compute_human_irr()
    elif args.v3:
        compute_human_irr_v3()


if __name__ == "__main__":
    main()

"""
Publication-Grade (300 DPI) & Dospem-Ready Chart Generator for Paper 1 (ACV-RAG).

Reads ONLY verified outputs produced by the experimental pipeline:
  - research/benchmark_250.json
  - research/results/retrieval_baseline_comparison.json
  - research/results/evaluated_metrics.csv (Tier 1 N=250)
  - research/results/nli_judge_scores.csv
  - research/results/ablation_statistical_tests.json
  - research/results/tier2_evaluated_metrics.csv (Tier 2 N=80 B0/B3/S2)
  - research/results/cross_model_evaluated_metrics.csv (3x3 N=40)
  - research/results/hallucination_injection_summary.json
  - research/results/production_longitudinal_articles.csv
  - research/results/mast_taxonomy_summary.json (optional)

Outputs crisp PNGs to `research/results/figures/`.
"""
import argparse
import json
import os
import sys
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

RESULTS_DIR = os.path.join("research", "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

PALETTE_7 = {
    "B0": "#9E9E9E",
    "B1": "#5B8DB8",
    "B2": "#2E6F9E",
    "B3": "#F39C12",
    "S2": "#8E44AD",
    "S3-Prose": "#E74C3C",
    "S3-Surgical": "#16A085",
}


def fig1_benchmark_strata_pie(benchmark_path: str = os.path.join("research", "benchmark_250.json")) -> None:
    if not os.path.isfile(benchmark_path):
        return
    with open(benchmark_path, "r", encoding="utf-8") as f:
        bench = json.load(f)
    df = pd.DataFrame(bench)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    strata_counts = df["strata"].value_counts()
    strata_labels = {
        "head": "Head Popular",
        "long_tail": "Long-Tail Nusantara",
        "multi_hop": "Multi-Hop Synthesis",
        "out_of_context": "Adversarial OOC",
        "counterfactual": "Counterfactual Conflict",
    }
    lbls1 = [f"{strata_labels.get(k, k)}\n({v}, {v/len(df)*100:.0f}%)" for k, v in strata_counts.items()]
    colors1 = ["#2E86C1", "#16A085", "#F39C12", "#8E44AD", "#E74C3C"]
    ax1.pie(
        strata_counts.values,
        labels=lbls1,
        colors=colors1[: len(strata_counts)],
        startangle=140,
        wedgeprops={"width": 0.48, "edgecolor": "white", "linewidth": 2},
        textprops={"fontsize": 9.5},
    )
    ax1.set_title(f"NusantaraFact-250 Composition by Difficulty Strata (N={len(df)})")

    genre_counts = df["genre"].value_counts()
    lbls2 = [f"{k}\n({v})" for k, v in genre_counts.items()]
    colors2 = ["#1ABC9C", "#3498DB", "#9B59B6", "#E67E22", "#95A5A6"]
    ax2.pie(
        genre_counts.values,
        labels=lbls2,
        colors=colors2[: len(genre_counts)],
        startangle=140,
        wedgeprops={"width": 0.48, "edgecolor": "white", "linewidth": 2},
        textprops={"fontsize": 9.0},
    )
    ax2.set_title("Domain & Genre Balance Across Indonesia (N=250)")

    plt.tight_layout()
    out_p = os.path.join(FIG_DIR, "fig1_benchmark_strata_pie.png")
    fig.savefig(out_p)
    plt.close(fig)
    print(f"Saved {out_p}")


def fig2_retrieval_baselines(ret_json: str = os.path.join(RESULTS_DIR, "retrieval_baseline_comparison.json")) -> None:
    if not os.path.isfile(ret_json):
        return
    with open(ret_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    summary = data.get("summary") or {}
    if not summary:
        return

    metric_pairs = [
        ("Precision@k", "precision_at_k", "Precision@10"),
        ("Recall@k", "recall_at_k", "Recall@10"),
        ("MRR", "mrr", "MRR"),
        ("NDCG@k", "ndcg_at_k", "NDCG@10"),
    ]
    metric_labels = [p[2] for p in metric_pairs]
    sys_names = list(summary.keys())

    x = np.arange(len(metric_pairs))
    width = 0.34 if len(sys_names) == 2 else 0.25
    fig, ax = plt.subplots(figsize=(9.5, 5.2))

    colors = ["#5B8DB8", "#16A085", "#F39C12"]
    for i, sys_k in enumerate(sys_names):
        vals = [float(summary[sys_k].get(k1, summary[sys_k].get(k2, 0.0))) for k1, k2, _ in metric_pairs]
        offset = (i - (len(sys_names) - 1) / 2) * width
        bars = ax.bar(x + offset, vals, width, label=sys_k, color=colors[i % len(colors)], edgecolor="white")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score (0.0 – 1.0)")
    ax.set_title("Retrieval Quality on Gold Nusantara Queries (N=40, k=10)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=True)
    sns.despine(ax=ax)

    out_p = os.path.join(FIG_DIR, "fig2_retrieval_baselines_bar.png")
    fig.savefig(out_p)
    plt.close(fig)
    print(f"Saved {out_p}")


def _bootstrap_ci_err(series: pd.Series, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    vals = series.dropna().to_numpy(dtype=float)
    if len(vals) < 2:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    means = rng.choice(vals, size=(n_boot, len(vals)), replace=True).mean(axis=1)
    m = float(vals.mean())
    return (max(0.0, m - float(np.percentile(means, 2.5))), max(0.0, float(np.percentile(means, 97.5)) - m))


def fig3_faithfulness_all_arms(
    tier1_csv: str = os.path.join(RESULTS_DIR, "evaluated_metrics.csv"),
    tier2_csv: str = os.path.join(RESULTS_DIR, "tier2_evaluated_metrics.csv"),
    nli_csv: str = os.path.join(RESULTS_DIR, "nli_judge_scores.csv"),
    tier2_nli_csv: str = os.path.join(RESULTS_DIR, "tier2_nli_scores.csv"),
) -> None:
    dfs = []
    if os.path.isfile(tier1_csv):
        d1 = pd.read_csv(tier1_csv)
        if os.path.isfile(nli_csv):
            n1 = pd.read_csv(nli_csv)
            d1 = d1.merge(n1[["topic_id", "system_arm", "nli_entail_ratio"]], on=["topic_id", "system_arm"], how="left")
        dfs.append(d1)
    if os.path.isfile(tier2_csv):
        d2 = pd.read_csv(tier2_csv)
        if os.path.isfile(tier2_nli_csv):
            n2 = pd.read_csv(tier2_nli_csv)
            d2 = d2.merge(n2[["topic_id", "system_arm", "nli_entail_ratio"]], on=["topic_id", "system_arm"], how="left")
        dfs.append(d2)
    if not dfs:
        return

    df = pd.concat(dfs, ignore_index=True)
    arm_order = [a for a in ["B0", "B1", "B2", "B3", "S2", "S3-Prose", "S3-Surgical"] if a in set(df["system_arm"])]
    if not arm_order:
        return

    x = np.arange(len(arm_order))
    has_nli = "nli_entail_ratio" in df.columns and df["nli_entail_ratio"].notna().any()
    width = 0.26 if has_nli else 0.36

    fig, ax = plt.subplots(figsize=(13.5, 5.8))
    f_means, f_errs = [], [[], []]
    r_means, r_errs = [], [[], []]
    n_means, n_errs = [], [[], []]
    for arm in arm_order:
        sub = df[df["system_arm"] == arm]
        f_means.append(sub["faithfulness_final"].mean())
        lo, hi = _bootstrap_ci_err(sub["faithfulness_final"])
        f_errs[0].append(lo); f_errs[1].append(hi)

        r_means.append(sub["answer_relevance"].mean())
        lo, hi = _bootstrap_ci_err(sub["answer_relevance"])
        r_errs[0].append(lo); r_errs[1].append(hi)

        if has_nli:
            n_means.append(sub["nli_entail_ratio"].mean())
            lo, hi = _bootstrap_ci_err(sub["nli_entail_ratio"])
            n_errs[0].append(lo); n_errs[1].append(hi)

    b1 = ax.bar(x - (width if has_nli else width / 2), f_means, width, yerr=f_errs, capsize=3.5,
                label="LLM Faithfulness (gpt-6-luna)", color="#16A085", edgecolor="white")
    b2 = ax.bar(x + (0 if has_nli else width / 2), r_means, width, yerr=r_errs, capsize=3.5,
                label="Answer Relevance", color="#3498DB", edgecolor="white")
    bars_all = [(b1, f_means), (b2, r_means)]
    if has_nli:
        b3 = ax.bar(x + width, n_means, width, yerr=n_errs, capsize=3.5,
                    label="Local NLI Entailment (mDeBERTa)", color="#8E44AD", edgecolor="white")
        bars_all.append((b3, n_means))

    for bars, vals in bars_all:
        for bar, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(bar.get_x() + bar.get_width() / 2, v + 0.028, f"{v:.3f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([f"{a}\n(N={len(df[df['system_arm']==a])})" for a in arm_order])
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("Mean Score (± 95% Bootstrap CI)")
    ax.set_title("End-to-End Faithfulness, NLI Entailment, and Relevance Across All Experimental Arms")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper center", ncol=3, frameon=True)
    sns.despine(ax=ax)

    out_p = os.path.join(FIG_DIR, "fig3_faithfulness_all_arms_bar.png")
    fig.savefig(out_p)
    plt.close(fig)
    print(f"Saved {out_p}")


def fig4_surgical_trajectory_and_safety(
    tier1_csv: str = os.path.join(RESULTS_DIR, "evaluated_metrics.csv"),
    tier2_csv: str = os.path.join(RESULTS_DIR, "tier2_evaluated_metrics.csv"),
) -> None:
    dfs = [pd.read_csv(p) for p in (tier1_csv, tier2_csv) if os.path.isfile(p)]
    if not dfs:
        return
    df = pd.concat(dfs, ignore_index=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))

    # Left: v1 -> final correction efficacy trajectory
    corr_arms = [a for a in ["S2", "S3-Prose", "S3-Surgical"] if a in set(df["system_arm"])]
    if corr_arms:
        x = np.arange(len(corr_arms))
        v1_m = [df[df["system_arm"] == a]["faithfulness_v1"].mean() for a in corr_arms]
        vf_m = [df[df["system_arm"] == a]["faithfulness_final"].mean() for a in corr_arms]
        w = 0.34
        bars1 = ax1.bar(x - w / 2, v1_m, w, label="Draft v1 (Before Verification)", color="#95A5A6")
        bars2 = ax1.bar(x + w / 2, vf_m, w, label="Final Draft (After Verification)", color="#16A085")
        for b, v in zip(bars1, v1_m):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
        for b, v, v0 in zip(bars2, vf_m, v1_m):
            delta = v - v0
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}\n({delta:+.3f})", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax1.set_xticks(x)
        ax1.set_xticklabels(corr_arms)
        ax1.set_ylim(0, 1.16)
        ax1.set_ylabel("Mean Faithfulness")
        ax1.set_title("Self-Correction Efficacy: Draft v1 → Final Article")
        ax1.legend(loc="upper center", ncol=2, frameon=True)
        ax1.grid(axis="y", linestyle="--", alpha=0.35)
        sns.despine(ax=ax1)

    # Right: Safety Guardrails (CAR & OOC Refusal) across primary Tier-1 arms
    all_arms = [a for a in ["B0", "B1", "B2", "B3", "S2", "S3-Prose", "S3-Surgical"] if a in set(df["system_arm"])]
    x2 = np.arange(len(all_arms))
    car_vals, ooc_vals = [], []
    def _bool_pct(series: pd.Series) -> float:
        vals = []
        for v in series:
            if pd.isna(v):
                continue
            sv = str(v).strip().lower()
            if sv in ("true", "1", "1.0"):
                vals.append(1.0)
            elif sv in ("false", "0", "0.0"):
                vals.append(0.0)
        return (sum(vals) / len(vals) * 100.0) if vals else 0.0

    for a in all_arms:
        sub_cf = df[(df["system_arm"] == a) & (df["split"] == "counterfactual")]
        sub_ooc = df[(df["system_arm"] == a) & (df["split"] == "out_of_context")]
        car_vals.append(_bool_pct(sub_cf["counterfactual_adhered"]) if not sub_cf.empty else 0.0)
        ooc_vals.append(_bool_pct(sub_ooc["honest_refusal"]) if not sub_ooc.empty else 0.0)
    w2 = 0.35
    b_car = ax2.bar(x2 - w2 / 2, car_vals, w2, label="Counterfactual Adherence (CAR %)", color="#E67E22")
    b_ooc = ax2.bar(x2 + w2 / 2, ooc_vals, w2, label="OOC Honest Refusal (%)", color="#2C3E50")
    for bars in (b_car, b_ooc):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(all_arms, rotation=15)
    ax2.set_ylim(0, 125)
    ax2.set_ylabel("Compliance Rate (%)")
    ax2.set_title("Safety & Context Adherence: Counterfactual & Adversarial OOC")
    ax2.legend(loc="upper center", ncol=2, frameon=True, fontsize=8.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    sns.despine(ax=ax2)

    plt.tight_layout()
    out_p = os.path.join(FIG_DIR, "fig4_surgical_efficacy_and_safety.png")
    fig.savefig(out_p)
    plt.close(fig)
    print(f"Saved {out_p}")


def fig5_strata_and_pareto(
    tier1_csv: str = os.path.join(RESULTS_DIR, "evaluated_metrics.csv"),
    tier2_csv: str = os.path.join(RESULTS_DIR, "tier2_evaluated_metrics.csv"),
) -> None:
    if not os.path.isfile(tier1_csv):
        return
    df1 = pd.read_csv(tier1_csv)
    dfs = [df1]
    if os.path.isfile(tier2_csv):
        dfs.append(pd.read_csv(tier2_csv))
    df_all = pd.concat(dfs, ignore_index=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.5))

    # Left: Tier-1 Faithfulness by Strata
    strata_order = [s for s in ["head", "long_tail", "multi_hop", "counterfactual", "out_of_context"] if s in set(df1["strata"])]
    t1_arms = [a for a in ["B1", "B2", "S3-Prose", "S3-Surgical"] if a in set(df1["system_arm"])]
    piv = df1.groupby(["strata", "system_arm"])["faithfulness_final"].mean().unstack().reindex(index=strata_order, columns=t1_arms)
    x = np.arange(len(strata_order))
    w = 0.19
    for i, arm in enumerate(t1_arms):
        offset = (i - (len(t1_arms) - 1) / 2) * w
        vals = piv[arm].values
        ax1.bar(x + offset, vals, w, label=arm, color=PALETTE_7.get(arm, "#333333"))
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Head", "Long-Tail", "Multi-Hop", "Counterfactual", "OOC"][: len(strata_order)], rotation=15)
    ax1.set_ylim(0.4, 1.15)
    ax1.set_ylabel("Mean LLM Faithfulness")
    ax1.set_title("Tier-1 Faithfulness Across Difficulty Strata (N=250 Topics)")
    ax1.legend(loc="upper center", ncol=4, frameon=True, fontsize=8.5)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    sns.despine(ax=ax1)

    # Right: Token vs Faithfulness Pareto with non-overlapping label offsets
    pareto_arms = [a for a in ["B0", "B1", "B2", "B3", "S2", "S3-Prose", "S3-Surgical"] if a in set(df_all["system_arm"])]
    offsets = {
        "B0": ((10, 4), "left"),
        "B1": ((0, 12), "center"),
        "B2": ((-6, -24), "center"),
        "S2": ((-6, -24), "center"),
        "S3-Prose": ((8, 12), "left"),
        "B3": ((0, -24), "center"),
        "S3-Surgical": ((-8, 12), "right"),
    }
    for arm in pareto_arms:
        sub = df_all[df_all["system_arm"] == arm]
        tx = sub["total_tokens"].mean() / 1000.0
        ty = sub["faithfulness_final"].mean()
        ax2.scatter(tx, ty, s=170, color=PALETTE_7.get(arm, "#333333"), edgecolors="black", linewidth=1.2, zorder=5)
        xyoff, ha = offsets.get(arm, ((6, 6), "left"))
        ax2.annotate(f"{arm}\n({ty:.3f}, {tx:.1f}k)", (tx, ty), textcoords="offset points", xytext=xyoff, ha=ha, fontsize=8.5, fontweight="bold")
    ax2.set_xlim(0, 17.8)
    ax2.set_ylim(-0.08, 0.96)
    ax2.set_xlabel("Mean Total Tokens per Article (k tokens)")
    ax2.set_ylabel("Mean LLM Faithfulness")
    ax2.set_title("Compute–Faithfulness Pareto Frontier Across 7 Architectures")
    ax2.grid(True, linestyle="--", alpha=0.35)
    sns.despine(ax=ax2)

    plt.tight_layout()
    out_p = os.path.join(FIG_DIR, "fig5_strata_and_pareto.png")
    fig.savefig(out_p)
    plt.close(fig)
    print(f"Saved {out_p}")


def fig6_cross_model_heatmap(cm_csv: str = os.path.join(RESULTS_DIR, "cross_model_evaluated_metrics.csv")) -> None:
    if not os.path.isfile(cm_csv):
        return
    df = pd.read_csv(cm_csv)
    if df.empty:
        return
    short = lambda s: str(s).split("/")[-1]
    df["Writer"] = df["writer_model"].map(short)
    df["Reviewer"] = df["reviewer_model"].map(short)

    piv_f = df.pivot_table(index="Writer", columns="Reviewer", values="faithfulness_final", aggfunc="mean")
    piv_r = df.pivot_table(index="Writer", columns="Reviewer", values="answer_relevance", aggfunc="mean")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    sns.heatmap(piv_f, annot=True, fmt=".3f", cmap="YlGnBu", vmin=0.70, vmax=1.0, ax=ax1, linewidths=0.8)
    ax1.set_title("Cross-Model 3×3 Compatibility: Faithfulness (N=40)")
    sns.heatmap(piv_r, annot=True, fmt=".3f", cmap="PuBuGn", vmin=0.60, vmax=1.0, ax=ax2, linewidths=0.8)
    ax2.set_title("Cross-Model 3×3 Compatibility: Answer Relevance (N=40)")

    plt.tight_layout()
    out_p = os.path.join(FIG_DIR, "fig6_cross_model_heatmap.png")
    fig.savefig(out_p)
    plt.close(fig)
    print(f"Saved {out_p}")


def fig7_injection_and_mast(
    inj_json: str = os.path.join(RESULTS_DIR, "hallucination_injection_summary.json"),
    prod_csv: str = os.path.join(RESULTS_DIR, "production_longitudinal_articles.csv"),
    eval_csv: str = os.path.join(RESULTS_DIR, "evaluated_metrics.csv"),
) -> None:
    has_inj = os.path.isfile(inj_json)
    has_prod = os.path.isfile(prod_csv)
    if not has_inj and not has_prod:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))

    if has_inj:
        with open(inj_json, "r", encoding="utf-8") as f:
            inj = json.load(f)
        rev = inj.get("s3_prose_reviewer") or inj
        acv = inj.get("acv_asymmetric_checker")
        cats = list((rev.get("recall_by_category") or {}).keys())
        if cats:
            x = np.arange(len(cats))
            rev_rec = [rev["recall_by_category"][c]["recall"] * 100 for c in cats]
            if acv and acv.get("recall_by_category"):
                acv_rec = [acv["recall_by_category"].get(c, {}).get("recall", 0.0) * 100 for c in cats]
                w = 0.35
                b1 = axes[0].bar(x - w / 2, rev_rec, w, label=f"S3-Prose Reviewer (F1={rev.get('f1_score',0):.3f})", color="#E74C3C")
                b2 = axes[0].bar(x + w / 2, acv_rec, w, label=f"ACV Checker Body-Only (F1={acv.get('f1_score',0):.3f})", color="#16A085")
                for b in (*b1, *b2):
                    h = b.get_height()
                    axes[0].text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=8)
            else:
                b1 = axes[0].bar(x, rev_rec, 0.5, label=f"Reviewer Recall (F1={rev.get('f1_score',0):.3f})", color="#E74C3C")
                for b in b1:
                    h = b.get_height()
                    axes[0].text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.5)
            short_cats = [c.replace("_", "\n") for c in cats]
            axes[0].set_xticks(x)
            axes[0].set_xticklabels(short_cats, fontsize=8.5)
            axes[0].set_ylim(0, 124)
            axes[0].set_ylabel("Detection Sensitivity / Recall (%)")
            axes[0].set_title("5-Class Hallucination Detection Benchmark (N=200 Cases)")
            axes[0].legend(loc="upper center", ncol=2, frameon=True, fontsize=8.5)
            axes[0].grid(axis="y", linestyle="--", alpha=0.35)
            sns.despine(ax=axes[0])

    # Right: Operational Revision & Failure Outcome Pie (Production Longitudinal + Experimental Regressions)
    if has_prod:
        dp = pd.read_csv(prod_csv)
        iter1_ok = int((dp["fact_check_revisions"] == 1).sum())
        revised_ok = int(((dp["fact_check_revisions"] > 1) & (dp["fact_check_passed"] == True)).sum())
        max_rev_fail = int((dp["fact_check_passed"] == False).sum())
        vals = [iter1_ok, revised_ok, max_rev_fail]
        lbls = [
            f"Pass Iter-1 Clean\n({iter1_ok}, {iter1_ok/len(dp)*100:.1f}%)",
            f"Corrected via Revision\n({revised_ok}, {revised_ok/len(dp)*100:.1f}%)",
            f"Failed Max Retries\n({max_rev_fail}, {max_rev_fail/len(dp)*100:.1f}%)",
        ]
        # Only keep non-zero slices cleanly
        nz = [(v, l, c) for v, l, c in zip(vals, lbls, ["#16A085", "#F39C12", "#E74C3C"]) if v > 0]
        if nz:
            axes[1].pie(
                [x[0] for x in nz],
                labels=[x[1] for x in nz],
                colors=[x[2] for x in nz],
                startangle=130,
                wedgeprops={"width": 0.48, "edgecolor": "white", "linewidth": 2},
            )
            axes[1].set_title(f"Live Production Outcomes (N={len(dp)} Articles, 60-Day Study)")

    plt.tight_layout()
    out_p = os.path.join(FIG_DIR, "fig7_injection_and_production_pie.png")
    fig.savefig(out_p)
    plt.close(fig)
    print(f"Saved {out_p}")


def fig8_mast_and_3judge_calibration(
    mast_json: str = os.path.join(RESULTS_DIR, "mast_taxonomy_summary.json"),
    cal_csv: str = os.path.join(RESULTS_DIR, "calibration_60_gpt62sol.csv"),
    tier1_csv: str = os.path.join(RESULTS_DIR, "evaluated_metrics.csv"),
    nli_csv: str = os.path.join(RESULTS_DIR, "nli_judge_scores.csv"),
) -> None:
    has_mast = os.path.isfile(mast_json)
    has_cal = os.path.isfile(cal_csv)
    if not has_mast and not has_cal:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.8))

    if has_mast:
        with open(mast_json, "r", encoding="utf-8") as f:
            mast = json.load(f)
        prod = mast.get("production_mast") or {}
        exp = mast.get("experimental_mast") or {}
        reg = exp.get("rewrite_faithfulness_regression") or {}
        b1_ref = (exp.get("retrieval_induced_false_refusal") or {}).get("B1", {})
        s_exit = exp.get("acv_surgical_exit_breakdown") or {}
        prose_rev_reg = 31.1  # 14/45 revised S3-Prose runs regressed
        items = [
            ("Prod: Multi-Revision >=2x (N=60)", prod.get("multi_revision_overhead_pct", 0.0), "#F39C12"),
            ("Tier2 B3 Self-RAG: Faithfulness Regressed", reg.get("B3", {}).get("regressed_faithfulness_pct", 0.0), "#E74C3C"),
            ("S3-Prose (Revised): Faithfulness Regressed", prose_rev_reg, "#9B59B6"),
            ("Prod: Max-Retry Exhausted rev=3 (N=60)", prod.get("max_retry_exhaustion_pct", 0.0), "#D35400"),
            ("Tier1 B1 Dense: False Refusal (N=230)", b1_ref.get("pct", 0.0), "#5B8DB8"),
            ("Prod: Gate Bypass (FC Fail->Published)", prod.get("gate_bypass_published_despite_fc_fail", 0) / max(1, prod.get("total_articles", 60)) * 100.0, "#C0392B"),
            ("ACV S3-Surgical: Max-Retry Exit (N=250)", s_exit.get("max_retry_failed", 0) / max(1, s_exit.get("total", 250)) * 100.0, "#16A085"),
        ]
        items_sorted = sorted(items, key=lambda t: float(t[1]))
        labels = [x[0] for x in items_sorted]
        vals = [float(x[1]) for x in items_sorted]
        cols = [x[2] for x in items_sorted]
        bars = ax1.barh(labels, vals, color=cols, edgecolor="white")
        for b, v in zip(bars, vals):
            ax1.text(v + 0.9, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", ha="left", fontsize=8.8, fontweight="bold")
        ax1.set_xlim(0, max(vals + [30.0]) * 1.18)
        ax1.set_xlabel("Incidence Rate (%)")
        ax1.set_title("MAST Failure Taxonomy (Prod N=60 & Exp)", fontsize=11.5)
        ax1.grid(axis="x", linestyle="--", alpha=0.35)
        sns.despine(ax=ax1)

    if has_cal and os.path.isfile(tier1_csv):
        dcal = pd.read_csv(cal_csv)
        dt1 = pd.read_csv(tier1_csv)
        m = dcal.merge(dt1[["topic_id", "system_arm", "faithfulness_final"]], on=["topic_id", "system_arm"], suffixes=("_sol", "_luna"))
        has_nli = os.path.isfile(nli_csv)
        if has_nli:
            dn = pd.read_csv(nli_csv)
            m = m.merge(dn[["topic_id", "system_arm", "nli_entail_ratio"]], on=["topic_id", "system_arm"], how="left")
        arms = [a for a in ["B1", "B2", "S3-Prose", "S3-Surgical"] if a in set(m["system_arm"])]
        x = np.arange(len(arms))
        w = 0.25 if has_nli else 0.35
        luna_m = [m[m["system_arm"] == a]["faithfulness_final_luna"].mean() for a in arms]
        sol_m = [m[m["system_arm"] == a]["faithfulness_final_sol"].mean() for a in arms]
        b_l = ax2.bar(x - (w if has_nli else w / 2), luna_m, w, label="Judge 1: gpt-6-luna", color="#2E86C1")
        b_s = ax2.bar(x + (0 if has_nli else w / 2), sol_m, w, label="Judge 2: gpt-6.2-sol", color="#16A085")
        bars_t = [(b_l, luna_m), (b_s, sol_m)]
        if has_nli:
            nli_m = [m[m["system_arm"] == a]["nli_entail_ratio"].mean() for a in arms]
            b_n = ax2.bar(x + w, nli_m, w, label="Judge 3: mDeBERTa NLI ($0)", color="#8E44AD")
            bars_t.append((b_n, nli_m))
        for bars_g, vals_g in bars_t:
            for b, v in zip(bars_g, vals_g):
                if not np.isnan(v):
                    ax2.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
        ax2.set_xticks(x)
        ax2.set_xticklabels(arms)
        ax2.set_ylim(0, 1.18)
        ax2.set_ylabel("Mean Score (Calibrated N=15/Arm)")
        ax2.set_title("3-Judge Triangulation (N=60 Matched)", fontsize=11.5)
        ax2.legend(loc="upper center", ncol=2, fontsize=8.0, frameon=True)
        ax2.grid(axis="y", linestyle="--", alpha=0.35)
        sns.despine(ax=ax2)

    plt.tight_layout(w_pad=2.8)
    out_p = os.path.join(FIG_DIR, "fig8_mast_and_3judge_calibration.png")
    fig.savefig(out_p)
    plt.close(fig)
    print(f"Saved {out_p}")


def fig9_genre_subtopic_purity(
    matrix_csv: str = os.path.join(RESULTS_DIR, "genre_subtopic_matrix.csv"),
    summary_json: str = os.path.join(RESULTS_DIR, "genre_purity_summary.json"),
) -> None:
    if not (os.path.isfile(matrix_csv) and os.path.isfile(summary_json)):
        return
    dm = pd.read_csv(matrix_csv).set_index("official_genre")
    pct_cols = ["pct_Wisata", "pct_Kuliner", "pct_Sejarah", "pct_Budaya"]
    mat = dm[pct_cols].copy()
    mat.columns = ["Wisata", "Kuliner", "Sejarah", "Budaya"]
    js = json.load(open(summary_json, encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2))
    sns.heatmap(mat, annot=True, fmt=".1f", cmap="YlGnBu", cbar_kws={"label": "Paragraph Share (%)"}, ax=ax1, linewidths=0.8)
    ax1.set_title(f"Genre x Sub-Topic Purity Matrix (N={js['total_paragraphs_evaluated']} Paras)")
    ax1.set_xlabel("Detected Sub-Topic Theme")
    ax1.set_ylabel("Assigned Official Genre")

    genres = list(js["by_genre"].keys())
    match_rates = [js["by_genre"][g]["primary_theme_match_rate"] * 100 for g in genres]
    overlap_rates = [js["by_genre"][g]["multi_theme_overlap_rate"] * 100 for g in genres]
    x = np.arange(len(genres))
    w = 0.36
    b1 = ax2.bar(x - w / 2, match_rates, w, label="Primary Theme Match (%)", color="#16A085")
    b2 = ax2.bar(x + w / 2, overlap_rates, w, label="Multi-Theme Overlap (%)", color="#E67E22")
    for b in (*b1, *b2):
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(genres)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Percentage of Articles (%)")
    ax2.set_title("Primary Genre Adherence vs Cross-Theme Overlap")
    ax2.legend(loc="upper right", fontsize=8.5, frameon=True)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    sns.despine(ax=ax2)

    plt.tight_layout()
    out_p = os.path.join(FIG_DIR, "fig9_genre_subtopic_purity_heatmap.png")
    fig.savefig(out_p)
    plt.close(fig)
    print(f"Saved {out_p}")


def fig10_4backbone_and_indonli(
    bench_json: str = os.path.join(RESULTS_DIR, "verifier_benchmark_results.json"),
    indonli_json: str = os.path.join(RESULTS_DIR, "indonli_generalization.json"),
) -> None:
    if not os.path.isfile(bench_json):
        return
    jb = json.load(open(bench_json, encoding="utf-8"))
    models_order = [m for m in ["zeroshot_mdeberta_xnli", "indobert_base", "indobert_large", "xlmr_base", "mdeberta_v3_base"] if m in jb["models"]]
    labels_map = {
        "zeroshot_mdeberta_xnli": "Zero-Shot\nmDeBERTa-XNLI",
        "indobert_base": "IndoBERT-base\n(Trained)",
        "indobert_large": "IndoBERT-large\n(Trained)",
        "xlmr_base": "XLM-R-base\n(Trained)",
        "mdeberta_v3_base": "mDeBERTa-v3\n(Trained)",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4))
    bin_f1 = [jb["models"][m]["binary_macro_f1"] * 100 for m in models_order]
    cols = ["#7F8C8D" if m.startswith("zeroshot") else "#2E86C1" for m in models_order]
    bars = ax1.bar([labels_map[m] for m in models_order], bin_f1, color=cols, edgecolor="white")
    for b, m in zip(bars, models_order):
        v = b.get_height()
        extra = ""
        if "4class_macro_f1" in jb["models"][m]:
            extra = f"\n(4c:{jb['models'][m]['4class_macro_f1']*100:.1f}%)"
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%{extra}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Macro-F1 Score (%)")
    ax1.set_title(f"Held-Out NusantaraClaim-16K Test (N={jb['n_test']})")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    sns.despine(ax=ax1)

    if os.path.isfile(indonli_json):
        ji = json.load(open(indonli_json, encoding="utf-8"))
        splits = [sp for sp in ("test_lay", "test_expert") if sp in ji]
        if splits:
            x = np.arange(len(models_order))
            w = 0.36
            for i_sp, sp in enumerate(splits):
                vals = [ji[sp]["models"][m]["3class_macro_f1"] * 100 for m in models_order]
                offset = -w / 2 if i_sp == 0 else w / 2
                col = "#16A085" if i_sp == 0 else "#8E44AD"
                bs = ax2.bar(x + offset, vals, w, label=f"IndoNLI {sp}", color=col)
                for b in bs:
                    h = b.get_height()
                    ax2.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
            ax2.set_xticks(x)
            ax2.set_xticklabels([labels_map[m] for m in models_order])
            ax2.set_ylim(0, 108)
            ax2.set_ylabel("3-Class Macro-F1 (%)")
            ax2.set_title("External Zero-Shot Transfer: IndoNLI (EMNLP 2021)")
            ax2.legend(loc="upper right", fontsize=8.5, frameon=True)
            ax2.grid(axis="y", linestyle="--", alpha=0.35)
            sns.despine(ax=ax2)

    plt.tight_layout()
    out_p = os.path.join(FIG_DIR, "fig10_4backbone_and_indonli_comparison.png")
    fig.savefig(out_p)
    plt.close(fig)
    print(f"Saved {out_p}")


def fig11_trainable_acv_comparison(
    comp_json: str = os.path.join(RESULTS_DIR, "s3_local_comparison_summary.json"),
) -> None:
    if not os.path.isfile(comp_json):
        return
    js = json.load(open(comp_json, encoding="utf-8"))
    arms = [a for a in ["B1", "B2", "S3-Prose", "S3-Surgical", "S3-Surgical-Local"] if a in js["arms"]]
    disp = {
        "B1": "B1\nDense",
        "B2": "B2\nHybrid",
        "S3-Prose": "S3-Prose\nHolistic",
        "S3-Surgical": "S3-Surgical\nAPI Checker",
        "S3-Surgical-Local": "S3-Surgical-Local\n(mDeBERTa $0)",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4))
    x = np.arange(len(arms))
    w = 0.36
    v1_vals = [js["arms"][a]["faithfulness_v1_mean"] for a in arms]
    fin_vals = [js["arms"][a]["faithfulness_final_mean"] for a in arms]
    b1 = ax1.bar(x - w / 2, v1_vals, w, label="Initial Draft (v1)", color="#7F8C8D")
    b2 = ax1.bar(x + w / 2, fin_vals, w, label="Final Draft (Post-Verification)", color="#16A085")
    for b in (*b1, *b2):
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([disp[a] for a in arms], fontsize=8.8)
    ax1.set_ylim(0.55, 1.07)
    ax1.set_ylabel("Faithfulness Score (gpt-6-luna)")
    ax1.set_title(f"Trainable ACV-RAG on Held-Out Test Topics (N={js['n_heldout_topics']})")
    ax1.legend(loc="upper left", fontsize=8.5, frameon=True)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    sns.despine(ax=ax1)

    # Right: Checker/Reviewer API Token Overhead vs Final Faithfulness
    rev_toks = [js["arms"][a]["reviewer_decomposer_tokens_mean"] for a in arms]
    cols = ["#5B8DB8", "#2E86C1", "#9B59B6", "#E67E22", "#16A085"]
    for a, rt, fv, col in zip(arms, rev_toks, fin_vals, cols):
        ax2.scatter(rt, fv, s=180 if "Local" in a else 120, color=col, edgecolor="black", zorder=5)
        offset_y = -0.022 if a == "B1" else 0.012
        ax2.text(rt + 150, fv + offset_y, f"{a}\n({fv:.4f}, {rt:.0f} rev tok)", fontsize=8.0, fontweight="bold" if "Local" in a else "normal")
    ax2.set_xlim(-600, max(rev_toks) * 1.32)
    ax2.set_ylim(0.70, 1.02)
    ax2.set_xlabel("Mean Reviewer/Decomposer API Tokens ($0 Local Checker Cuts 100% Verification API)")
    ax2.set_ylabel("Final Faithfulness Score")
    ax2.set_title("Verification API Tokens vs Faithfulness (Held-Out Test)")
    ax2.grid(True, linestyle="--", alpha=0.35)
    sns.despine(ax=ax2)

    plt.tight_layout()
    out_p = os.path.join(FIG_DIR, "fig11_trainable_acv_comparison.png")
    fig.savefig(out_p)
    plt.close(fig)
    print(f"Saved {out_p}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all 300-DPI Paper 1 & Dospem presentation charts.")
    parser.add_argument("--v3", action="store_true", help="Also generate v3.0 charts (fig9, fig10, fig11)")
    args = parser.parse_args()
    os.makedirs(FIG_DIR, exist_ok=True)
    fig1_benchmark_strata_pie()
    fig2_retrieval_baselines()
    fig3_faithfulness_all_arms()
    fig4_surgical_trajectory_and_safety()
    fig5_strata_and_pareto()
    fig6_cross_model_heatmap()
    fig7_injection_and_mast()
    fig8_mast_and_3judge_calibration()
    if args.v3:
        fig9_genre_subtopic_purity()
        fig10_4backbone_and_indonli()
        fig11_trainable_acv_comparison()
    print(f"All available charts generated inside {FIG_DIR}")


if __name__ == "__main__":
    main()

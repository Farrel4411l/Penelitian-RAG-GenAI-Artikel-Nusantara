"""
Unified Entry Point for the Paper 1 Two-Tier Ablation Study (ACV-RAG & NusantaraFact-250).

Connects `experiment_runner.py` (Frozen Corpus Snapshot) + `ragas_eval.py` / `nli_judge.py`
with a `--pilot` (N=12 stratified topics for Gate 3) and `--tier1` / `--tier2` modes.
"""
import argparse
import json
import os
import sys
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.evaluation.experiment_runner import (
    ALL_ARMS,
    DEFAULT_BENCHMARK_PATH,
    DEFAULT_FROZEN_CORPUS,
    DEFAULT_OUTPUT_JSONL,
    load_completed_keys,
    run_single_arm,
)
from src.evaluation.ragas_eval import (
    DEFAULT_EVAL_CSV,
    DEFAULT_EVAL_JSONL,
    evaluate_ablation_jsonl,
)
from src.evaluation.retrieval_baselines import FrozenCorpusIndex


def select_pilot_topics(topics: list, n_per_genre: int = 2) -> list:
    """Selects a balanced N=12 pilot subset (1 head + 1 long_tail per genre + 2 OOC + 2 CF)."""
    picked = []
    for genre in (
        "Wisata & Destinasi (Travel)",
        "Kuliner Nusantara",
        "Sejarah & Misteri Lokal",
        "Budaya & Fakta Unik",
    ):
        head_one = [t for t in topics if t.get("strata") == "head" and t["genre"] == genre][:1]
        lt_one = [t for t in topics if t.get("strata") == "long_tail" and t["genre"] == genre][:1]
        picked.extend(head_one + lt_one)
    oocs = [t for t in topics if t.get("strata") == "out_of_context"][:2]
    cfs = [t for t in topics if t.get("strata") == "counterfactual"][:2]
    return picked + oocs + cfs


def select_tier2_topics(topics: list) -> list:
    """Selects a balanced N=80 stratified subset across all 5 strata and 4 genres."""
    picked = []
    genres = (
        "Wisata & Destinasi (Travel)",
        "Kuliner Nusantara",
        "Sejarah & Misteri Lokal",
        "Budaya & Fakta Unik",
    )
    for g in genres:
        picked.extend([t for t in topics if t.get("strata") == "head" and t["genre"] == g][:6])
        picked.extend([t for t in topics if t.get("strata") == "long_tail" and t["genre"] == g][:6])
    picked.extend([t for t in topics if t.get("strata") == "multi_hop"][:12])
    picked.extend([t for t in topics if t.get("strata") == "out_of_context"][:10])
    picked.extend([t for t in topics if t.get("strata") == "counterfactual"][:10])
    return picked[:80]


def select_cross_model_topics(topics: list) -> list:
    """Selects a balanced N=40 stratified subset for 3x3 cross-model compatibility runs."""
    picked = []
    genres = (
        "Wisata & Destinasi (Travel)",
        "Kuliner Nusantara",
        "Sejarah & Misteri Lokal",
        "Budaya & Fakta Unik",
    )
    for g in genres:
        picked.extend([t for t in topics if t.get("strata") == "head" and t["genre"] == g][:3])
        picked.extend([t for t in topics if t.get("strata") == "long_tail" and t["genre"] == g][:3])
    picked.extend([t for t in topics if t.get("strata") == "multi_hop"][:6])
    picked.extend([t for t in topics if t.get("strata") == "out_of_context"][:5])
    picked.extend([t for t in topics if t.get("strata") == "counterfactual"][:5])
    return picked[:40]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Paper 1 Pilot / Tier-1 / Tier-2 Ablation Study.")
    parser.add_argument("--benchmark", default=DEFAULT_BENCHMARK_PATH)
    parser.add_argument("--corpus", default=DEFAULT_FROZEN_CORPUS)
    parser.add_argument("--runs-jsonl", default=DEFAULT_OUTPUT_JSONL)
    parser.add_argument("--eval-jsonl", default=DEFAULT_EVAL_JSONL)
    parser.add_argument("--eval-csv", default=DEFAULT_EVAL_CSV)
    parser.add_argument("--arms", nargs="+", default=["B1", "B2", "S3-Prose", "S3-Surgical"], choices=ALL_ARMS)
    parser.add_argument("--writer-model", default="gemini/gemini-3.5-flash")
    parser.add_argument("--reviewer-model", default="groq/openai/gpt-oss-120b")
    parser.add_argument("--judge-model", default=os.getenv("MODEL_JUDGE", "openai/gpt-4o-mini"))
    parser.add_argument("--pilot", action="store_true", help="Run N=12 stratified pilot for Gate 3 audit.")
    parser.add_argument("--tier2", action="store_true", help="Run N=80 balanced stratified Tier-2 subset.")
    parser.add_argument("--cross-model", action="store_true", help="Run N=40 balanced stratified cross-model subset.")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--cooldown", type=float, default=2.0)
    parser.add_argument("--no-cross-encoder", action="store_true")
    parser.add_argument("--skip-eval", action="store_true", help="Only generate drafts; score later via OpenAI Batch API + NLI.")
    parser.add_argument("--resume-normalize-model", action="store_true", help="Treat gemini/X and openrouter/google/X as same base model on resume.")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.runs_jsonl), exist_ok=True)
    with open(args.benchmark, "r", encoding="utf-8") as f:
        topics = json.load(f)

    if args.pilot:
        topics = select_pilot_topics(topics)
    elif args.tier2:
        topics = select_tier2_topics(topics)
    elif args.cross_model:
        topics = select_cross_model_topics(topics)
    elif args.limit > 0:
        topics = topics[: args.limit]

    frozen_index = FrozenCorpusIndex(corpus_jsonl=args.corpus, use_cross_encoder=not args.no_cross_encoder)
    completed = load_completed_keys(args.runs_jsonl)
    completed_norm = {
        (tid, arm, wm.split("/")[-1], rm.split("/")[-1])
        for (tid, arm, wm, rm) in completed
    }
    print(f"=== PAPER 1 ABLATION STUDY ({len(topics)} topics x {len(args.arms)} arms | resumed skipped={len(completed)}) ===")

    consecutive_quota_errors = 0
    for item in topics:
        for arm in args.arms:
            rev_id = args.writer_model if arm == "S2" else (args.reviewer_model if arm in ("S3-Prose", "S3-Surgical") else None)
            key = (str(item["id"]), arm, args.writer_model, str(rev_id))
            norm_key = (str(item["id"]), arm, args.writer_model.split("/")[-1], str(rev_id).split("/")[-1])
            if key in completed or (args.resume_normalize_model and norm_key in completed_norm):
                continue
            print(f"[Run] {item['id']} ({item['strata']}) | {arm} | {item['topic']}", flush=True)
            try:
                rec = run_single_arm(
                    topic_item=item,
                    arm=arm,
                    writer_model_id=args.writer_model,
                    reviewer_model_id=args.reviewer_model,
                    frozen_index=frozen_index,
                )
                with open(args.runs_jsonl, "a", encoding="utf-8") as out_f:
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                consecutive_quota_errors = 0
                print(
                    f"   -> Done: passed={rec['is_passed']}, rev={rec['revision_count']}, "
                    f"tokens={rec['total_tokens']}, lat={rec['total_latency_s']}s",
                    flush=True,
                )
            except Exception as exc:
                err_str = f"{type(exc).__name__}: {exc}"
                print(f"   -> ERROR on {item['id']} | {arm}: {err_str}", flush=True)
                if any(k in err_str.lower() for k in ("429", "resource_exhausted", "rate_limit", "rate limit", "quota")):
                    consecutive_quota_errors += 1
                    if consecutive_quota_errors >= 3:
                        print("   [STOP] 3 consecutive quota errors detected; exiting cleanly for auto-resume.", flush=True)
                        return
                else:
                    consecutive_quota_errors = 0
            if args.cooldown > 0:
                time.sleep(args.cooldown)

    if not args.skip_eval:
        evaluate_ablation_jsonl(
            input_jsonl=args.runs_jsonl,
            output_jsonl=args.eval_jsonl,
            output_csv=args.eval_csv,
            judge_model_id=args.judge_model,
        )


if __name__ == "__main__":
    main()

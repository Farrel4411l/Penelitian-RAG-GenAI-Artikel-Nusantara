"""
Cross-Model 3x3 Compatibility Matrix Runner for Paper 1 Tier-2 Generalization.

Evaluates `S3-Surgical` (and optional `S3-Prose` comparison) across 3 distinct
model families (`Gemini 3.5 Flash-Lite`, `GPT-OSS-120B`, `Qwen 3.8 Flash`)
over the N=40 stratified benchmark slice (`cross_model_40.jsonl`) with auto-resume.
"""
import argparse
import json
import os
import sys
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.evaluation.ablation_study import select_cross_model_topics
from src.evaluation.experiment_runner import (
    DEFAULT_BENCHMARK_PATH,
    DEFAULT_FROZEN_CORPUS,
    load_completed_keys,
    run_single_arm,
)
from src.evaluation.retrieval_baselines import FrozenCorpusIndex

DEFAULT_OUT_JSONL = os.path.join("research", "results", "cross_model_40.jsonl")
DEFAULT_MODELS = [
    "openrouter/google/gemini-3.5-flash-lite",
    "openrouter/openai/gpt-oss-120b",
    "openrouter/qwen/qwen3.8-flash",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3x3 Cross-Model Compatibility Matrix (N=40).")
    parser.add_argument("--benchmark", default=DEFAULT_BENCHMARK_PATH)
    parser.add_argument("--corpus", default=DEFAULT_FROZEN_CORPUS)
    parser.add_argument("--output", default=DEFAULT_OUT_JSONL)
    parser.add_argument("--writers", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--reviewers", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--arm", default="S3-Surgical", choices=["S3-Surgical", "S3-Prose"])
    parser.add_argument("--cooldown", type=float, default=0.5)
    parser.add_argument("--no-cross-encoder", action="store_true")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.benchmark, "r", encoding="utf-8") as f:
        topics = select_cross_model_topics(json.load(f))

    frozen_index = FrozenCorpusIndex(corpus_jsonl=args.corpus, use_cross_encoder=not args.no_cross_encoder)
    completed = load_completed_keys(args.output)
    pairs = [(w, r) for w in args.writers for r in args.reviewers]
    print(f"=== CROSS-MODEL MATRIX ({len(topics)} topics x {len(pairs)} pairs | resumed={len(completed)}) ===", flush=True)

    for w_mod, r_mod in pairs:
        print(f"\n--- Pair: Writer={w_mod} | Reviewer={r_mod} ---", flush=True)
        for item in topics:
            key = (str(item["id"]), args.arm, w_mod, r_mod)
            if key in completed:
                continue
            try:
                rec = run_single_arm(
                    topic_item=item,
                    arm=args.arm,
                    writer_model_id=w_mod,
                    reviewer_model_id=r_mod,
                    frozen_index=frozen_index,
                )
                with open(args.output, "a", encoding="utf-8") as out_f:
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                completed.add(key)
                print(
                    f"  [{item['id']}] passed={rec['is_passed']} rev={rec['revision_count']} "
                    f"vap_fin={rec.get('vap_final')} tok={rec['total_tokens']} lat={rec['total_latency_s']}s",
                    flush=True,
                )
            except Exception as exc:
                print(f"  [ERROR] {item['id']} ({w_mod} x {r_mod}): {type(exc).__name__}: {exc}", flush=True)
            if args.cooldown > 0:
                time.sleep(args.cooldown)


if __name__ == "__main__":
    main()

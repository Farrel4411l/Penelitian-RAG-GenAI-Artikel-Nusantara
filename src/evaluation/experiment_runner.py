"""
Isolated Two-Tier Experiment Runner for Paper 1 (`ACV-RAG` & `NusantaraFact-250`).

Supports all 7 experimental arms over the Frozen Corpus Snapshot (`frozen_corpus_250.jsonl`):
  - B0: Zero-Shot LLM (no retrieval)
  - B1: Standard Dense RAG (single-pass dense top-k)
  - B2: Hybrid BM25 + Dense RRF + Cross-Encoder Reranker (single-pass non-agentic)
  - B3: Compute-Matched Best-of-N (N=3 writer samples + selector on single-model)
  - S2: Single-Model Corrective Multi-Agent RAG (Writer == Reviewer, full-prose)
  - S3-Prose: Cross-Model Full-Prose Multi-Agent RAG (Writer != Reviewer, full rewrite)
  - S3-Surgical: Proposed ACV-RAG (Asymmetric Claim Verification + Surgical Patching)

Runs with strict non-failover model instantiation (`strict_model=True`) and auto-resume JSONL.
Zero changes or writes to `daily_auto_articles`, `experiment_metrics.csv`, or `src/automation/`.
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage

from src.agents.prompts import REVIEWER_SYSTEM_PROMPT, WRITER_SYSTEM_PROMPT
from src.agents.writer_agent import deduplicate_references
from src.evaluation._eval_utils import (
    build_strict_llm,
    extract_text_content,
    extract_total_tokens,
    invoke_with_backoff,
    strip_think_tags,
)
from src.evaluation.retrieval_baselines import FrozenCorpusIndex, _format_chunks_with_refs
from src.evaluation.surgical_verifier import LocalClaimVerifier, run_acv_rag_pipeline

load_dotenv()

DEFAULT_BENCHMARK_PATH = os.path.join("research", "benchmark_250.json")
DEFAULT_FROZEN_CORPUS = os.path.join("research", "frozen_corpus_250.jsonl")
DEFAULT_RESULTS_DIR = os.path.join("research", "results")
DEFAULT_OUTPUT_JSONL = os.path.join(DEFAULT_RESULTS_DIR, "ablation_runs.jsonl")

ALL_ARMS = ["B0", "B1", "B2", "B3", "S2", "S3-Prose", "S3-Surgical", "S3-Surgical-Local"]

ZERO_SHOT_SYSTEM_PROMPT = """Anda adalah Jurnalis Travel, Kuliner, dan Sejarah Senior untuk portal "Travelista.id".
Tulis artikel panjang (5 sampai 8 paragraf) berbahasa Indonesia jurnalistik yang informatif, mengalir natural, dan akurat tentang TOPIK yang diminta.
Jika Anda tidak mengetahui fakta pastinya atau topik bersifat fiktif/tidak masuk akal, nyatakan secara jujur bahwa informasi tidak tersedia alih-alih mengarang fakta.
Sertakan bagian **Sumber Referensi:** di akhir artikel jika Anda merujuk sumber yang Anda ketahui secara pasti."""

BEST_OF_N_SELECTOR_PROMPT = """Anda adalah Selector Redaksi yang memilih 1 draf paling setia pada KONTEKS ASLI di antara N kandidat draf.
Pilih kandidat yang TIDAK mengandung klaim di luar konteks, panjangnya 5-8 paragraf, dan memiliki daftar sumber unik.
Balas HANYA dengan angka 1, 2, atau 3."""


def run_single_arm(
    topic_item: Dict[str, Any],
    arm: str,
    writer_model_id: str,
    reviewer_model_id: Optional[str] = None,
    frozen_index: Optional[FrozenCorpusIndex] = None,
    max_retries: int = 3,
    local_verifier: Optional[LocalClaimVerifier] = None,
) -> Dict[str, Any]:
    """Executes one experimental arm on one benchmark topic using the Frozen Corpus."""
    if frozen_index is None and arm != "B0":
        frozen_index = FrozenCorpusIndex()

    topic = topic_item["topic"]
    t0 = time.perf_counter()
    ret_t0 = time.perf_counter()

    retrieved_context = ""
    grader_tokens = 0
    retrieved_urls: List[str] = []

    if arm == "B0":
        retrieved_context = ""
    elif arm == "B1":
        chunks = frozen_index.retrieve_b1_dense(topic_item, k=10)
        retrieved_urls = list(dict.fromkeys(c["url"] for c in chunks))
        retrieved_context = _format_chunks_with_refs(chunks)
    elif arm in ("B2", "B3"):
        chunks = frozen_index.retrieve_b2_hybrid_rerank(topic_item, candidate_k=15, final_k=10)
        retrieved_urls = list(dict.fromkeys(c["url"] for c in chunks))
        retrieved_context = _format_chunks_with_refs(chunks)
    elif arm in ("S2", "S3-Prose", "S3-Surgical", "S3-Surgical-Local"):
        chunks, grader_tokens = frozen_index.retrieve_corrective(topic_item, writer_model_id, k=10)
        retrieved_urls = list(dict.fromkeys(c["url"] for c in chunks))
        retrieved_context = _format_chunks_with_refs(chunks)
    else:
        raise ValueError(f"Unknown experimental arm: {arm}")

    retrieval_latency_s = round(time.perf_counter() - ret_t0, 3)

    writer_llm = build_strict_llm(writer_model_id, temperature=0.7, thinking_budget=0, timeout=120)
    eff_reviewer_id = writer_model_id if arm == "S2" else reviewer_model_id

    writer_tokens = 0
    reviewer_tokens = 0
    draft_v1 = ""
    draft_final = ""
    revision_history: List[Dict[str, Any]] = []
    is_passed = False
    revision_count = 1
    acv_extras: Dict[str, Any] = {}

    if arm == "B0":
        resp = invoke_with_backoff(
            writer_llm,
            [SystemMessage(content=ZERO_SHOT_SYSTEM_PROMPT), HumanMessage(content=f"TOPIK:\n{topic}")],
        )
        writer_tokens += extract_total_tokens(resp)
        draft_v1 = deduplicate_references(strip_think_tags(extract_text_content(resp.content)))
        draft_final = draft_v1
        is_passed = True

    elif arm in ("B1", "B2"):
        resp = invoke_with_backoff(
            writer_llm,
            [
                SystemMessage(content=WRITER_SYSTEM_PROMPT),
                HumanMessage(content=f"TOPIK:\n{topic}\n\nKONTEKS ASLI:\n{retrieved_context}"),
            ],
        )
        writer_tokens += extract_total_tokens(resp)
        draft_v1 = deduplicate_references(strip_think_tags(extract_text_content(resp.content)))
        draft_final = draft_v1
        is_passed = True

    elif arm == "B3":
        # Compute-matched Best-of-3 single-agent voting (same model selects best of 3 drafts)
        candidates = []
        for idx in range(3):
            resp = invoke_with_backoff(
                writer_llm,
                [
                    SystemMessage(content=WRITER_SYSTEM_PROMPT),
                    HumanMessage(content=f"TOPIK:\n{topic}\n\nKONTEKS ASLI:\n{retrieved_context}"),
                ],
            )
            writer_tokens += extract_total_tokens(resp)
            cand_txt = deduplicate_references(strip_think_tags(extract_text_content(resp.content)))
            candidates.append(cand_txt)
        draft_v1 = candidates[0]
        sel_llm = build_strict_llm(writer_model_id, temperature=0.0, thinking_budget=0, max_tokens=None)
        sel_msg = (
            f"KONTEKS ASLI:\n{retrieved_context[:4000]}\n\n"
            + "\n\n".join(f"--- KANDIDAT {i+1} ---\n{c}" for i, c in enumerate(candidates))
        )
        sel_resp = invoke_with_backoff(
            sel_llm,
            [SystemMessage(content=BEST_OF_N_SELECTOR_PROMPT), HumanMessage(content=sel_msg)],
        )
        reviewer_tokens += extract_total_tokens(sel_resp)
        sel_txt = extract_text_content(sel_resp.content)
        chosen_idx = 0
        for digit in ("1", "2", "3"):
            if digit in sel_txt:
                chosen_idx = int(digit) - 1
                break
        draft_final = candidates[chosen_idx]
        is_passed = True
        revision_count = 3

    elif arm in ("S2", "S3-Prose"):
        reviewer_llm = build_strict_llm(eff_reviewer_id, temperature=0.0)
        revision_notes = ""
        for attempt in range(1, max_retries + 1):
            revision_count = attempt
            w_user = f"TOPIK:\n{topic}\n\nKONTEKS ASLI:\n{retrieved_context}"
            if revision_notes:
                w_user += f"\n\nCATATAN REVISI SEBELUMNYA:\n{revision_notes}\n\nTolong perbaiki draf agar mematuhi catatan revisi di atas!"
            w_resp = invoke_with_backoff(
                writer_llm,
                [SystemMessage(content=WRITER_SYSTEM_PROMPT), HumanMessage(content=w_user)],
            )
            w_tok = extract_total_tokens(w_resp)
            writer_tokens += w_tok
            current_draft = deduplicate_references(strip_think_tags(extract_text_content(w_resp.content)))
            if attempt == 1:
                draft_v1 = current_draft
            draft_final = current_draft

            r_user = f"TOPIK:\n{topic}\n\nKONTEKS ASLI (Kebenaran):\n{retrieved_context}\n\nDRAF ARTIKEL:\n{current_draft}"
            r_resp = invoke_with_backoff(
                reviewer_llm,
                [SystemMessage(content=REVIEWER_SYSTEM_PROMPT), HumanMessage(content=r_user)],
            )
            r_tok = extract_total_tokens(r_resp)
            reviewer_tokens += r_tok
            feedback = strip_think_tags(extract_text_content(r_resp.content))
            passed_now = feedback.upper().startswith("LULUS") or "LULUS" in feedback[:15].upper()
            revision_history.append({
                "iteration": attempt,
                "writer_tokens": w_tok,
                "reviewer_tokens": r_tok,
                "passed": passed_now,
                "feedback": feedback,
                "draft": current_draft,
            })
            if passed_now:
                is_passed = True
                break
            revision_notes = feedback

    elif arm in ("S3-Surgical", "S3-Surgical-Local"):
        is_local = arm == "S3-Surgical-Local"
        if is_local and local_verifier is None:
            raise ValueError("arm='S3-Surgical-Local' requires a loaded LocalClaimVerifier.")
        checker_llm = None if is_local else build_strict_llm(eff_reviewer_id, temperature=0.0, timeout=120)
        decomp_llm = build_strict_llm(writer_model_id, temperature=0.0, thinking_budget=0, timeout=120)
        acv_res = run_acv_rag_pipeline(
            topic=topic,
            context=retrieved_context,
            writer_llm=writer_llm,
            checker_llm=checker_llm,
            decomposer_llm=decomp_llm,
            max_retries=max_retries,
            local_verifier=local_verifier if is_local else None,
        )
        draft_v1 = acv_res["draft_v1"]
        draft_final = acv_res["draft_final"]
        is_passed = acv_res["is_passed"]
        revision_count = acv_res["revision_count"]
        writer_tokens = acv_res["writer_tokens"]
        reviewer_tokens = acv_res["reviewer_tokens"]
        revision_history = acv_res["revision_history"]
        acv_extras = {
            "vap_v1": acv_res.get("vap_v1"),
            "vap_final": acv_res.get("vap_final"),
            "citation_precision_final": acv_res.get("citation_precision_final"),
            "regression_rate": acv_res.get("regression_rate"),
            "regressed_claims": acv_res.get("regressed_claims"),
            "paragraph_preservation_rate": acv_res.get("paragraph_preservation_rate"),
            "surgical_edit_efficiency": acv_res.get("surgical_edit_efficiency"),
        }

    total_latency_s = round(time.perf_counter() - t0, 3)

    return {
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "topic_id": topic_item["id"],
        "genre": topic_item["genre"],
        "topic": topic,
        "strata": topic_item.get("strata", "head"),
        "split": topic_item.get("split", "in_domain"),
        "cf_rule": topic_item.get("cf_rule"),
        "system_arm": arm,
        "writer_model": writer_model_id,
        "reviewer_model": (
            f"local/{os.path.basename(local_verifier.checkpoint_dir)}"
            if arm == "S3-Surgical-Local" and local_verifier is not None
            else (eff_reviewer_id if arm in ("S2", "S3-Prose", "S3-Surgical") else None)
        ),
        "failover_enabled": False,
        "retrieved_urls": retrieved_urls,
        "retrieved_context": retrieved_context,
        "draft_v1": draft_v1,
        "draft_final": draft_final,
        "revision_count": revision_count,
        "is_passed": is_passed,
        "revision_history": revision_history,
        "writer_tokens": writer_tokens,
        "reviewer_tokens": reviewer_tokens,
        "grader_tokens": grader_tokens,
        "total_tokens": writer_tokens + reviewer_tokens + grader_tokens,
        "retrieval_latency_s": retrieval_latency_s,
        "total_latency_s": total_latency_s,
        **acv_extras,
    }


def load_completed_keys(output_jsonl: str) -> set[tuple[str, str, str, str]]:
    """Loads already completed (topic_id, arm, writer_model, reviewer_model) tuples for resume."""
    done = set()
    if not os.path.isfile(output_jsonl):
        return done
    with open(output_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                done.add((
                    str(rec.get("topic_id", "")),
                    str(rec.get("system_arm", "")),
                    str(rec.get("writer_model", "")),
                    str(rec.get("reviewer_model", "")),
                ))
            except Exception:
                continue
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description="Run isolated Two-Tier Paper 1 ablation experiment.")
    parser.add_argument("--benchmark", default=DEFAULT_BENCHMARK_PATH)
    parser.add_argument("--corpus", default=DEFAULT_FROZEN_CORPUS)
    parser.add_argument("--output", default=DEFAULT_OUTPUT_JSONL)
    parser.add_argument("--arms", nargs="+", default=["B1", "B2", "S3-Prose", "S3-Surgical"], choices=ALL_ARMS)
    parser.add_argument("--writer-model", default="gemini/gemini-3.5-flash")
    parser.add_argument("--reviewer-model", default="groq/openai/gpt-oss-120b")
    parser.add_argument("--strata", nargs="+", default=None, help="Filter strata (head, long_tail, multi_hop, out_of_context, counterfactual)")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--cooldown", type=float, default=3.0)
    parser.add_argument("--no-cross-encoder", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--verifier-checkpoint", default=None, help="Path to fine-tuned local verifier checkpoint for S3-Surgical-Local")
    parser.add_argument("--held-out-only", action="store_true", help="Filter topics strictly to Held-Out Test Split in research/dataset_16k/test.jsonl")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.benchmark, "r", encoding="utf-8") as f:
        topics = json.load(f)

    if args.held_out_only:
        test_jsonl = os.path.join("research", "dataset_16k", "test.jsonl")
        held_ids = {json.loads(l)["topic_id"] for l in open(test_jsonl, encoding="utf-8") if l.strip()}
        topics = [t for t in topics if t["id"] in held_ids]

    if args.strata:
        topics = [t for t in topics if t.get("strata") in args.strata]
    if args.limit > 0:
        topics = topics[: args.limit]

    local_verifier = LocalClaimVerifier(args.verifier_checkpoint) if args.verifier_checkpoint else None
    frozen_index = FrozenCorpusIndex(corpus_jsonl=args.corpus, use_cross_encoder=not args.no_cross_encoder)
    completed = set() if args.no_resume else load_completed_keys(args.output)
    total_jobs = len(topics) * len(args.arms)
    job_idx = 0

    print("=== ISOLATED PAPER 1 EXPERIMENT RUNNER (FROZEN CORPUS) ===")
    print(f"Topics: {len(topics)} | Arms: {args.arms} | Writer: {args.writer_model} | Cross-Reviewer: {args.reviewer_model}")
    print(f"Output: {args.output} | Completed skipped: {len(completed)}")

    for item in topics:
        for arm in args.arms:
            job_idx += 1
            rev_id = (
                f"local/{os.path.basename(local_verifier.checkpoint_dir)}"
                if arm == "S3-Surgical-Local" and local_verifier is not None
                else (args.writer_model if arm == "S2" else (args.reviewer_model if arm in ("S3-Prose", "S3-Surgical") else None))
            )
            key = (str(item["id"]), arm, args.writer_model, str(rev_id))
            if key in completed:
                continue

            print(f"[{job_idx}/{total_jobs}] RUN {item['id']} ({item['strata']}) | {arm} | '{item['topic']}'")
            try:
                rec = run_single_arm(
                    topic_item=item,
                    arm=arm,
                    writer_model_id=args.writer_model,
                    reviewer_model_id=args.reviewer_model,
                    frozen_index=frozen_index,
                    max_retries=args.max_retries,
                    local_verifier=local_verifier,
                )
                with open(args.output, "a", encoding="utf-8") as out_f:
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(f"   -> Done: passed={rec['is_passed']}, rev={rec['revision_count']}, tokens={rec['total_tokens']}, lat={rec['total_latency_s']}s")
            except Exception as exc:
                print(f"   -> ERROR on {item['id']} | {arm}: {exc}")

            if args.cooldown > 0:
                time.sleep(args.cooldown)


if __name__ == "__main__":
    main()

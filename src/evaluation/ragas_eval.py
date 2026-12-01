"""
Independent LLM-as-a-Judge & Atomic-Claim RAGAS Evaluator.

Evaluates JSONL artifacts produced by `experiment_runner.py` using an independent
Judge LLM (default: `openai/gpt-4o-mini`, temperature=0.0) outside the agent model pool:
  1. Atomic-Claim Faithfulness (FActScore / RAGAS formulation): decomposes answer into
     verifiable factual claims and verifies each against `retrieved_context`.
  2. Answer Relevance: evaluates topical alignment & completeness.
  3. Out-of-Context Refusal Accuracy: checks honest refusal when context is unrelated/empty.
  4. Correction Efficacy (Delta): scores BOTH `draft_v1` and `draft_final` when revisions > 1.
"""
import argparse
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional

import pandas as pd
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.evaluation._eval_utils import (
    build_strict_llm,
    extract_text_content,
    is_refusal_response,
)

load_dotenv()

DEFAULT_INPUT_JSONL = os.path.join("research", "results", "ablation_runs.jsonl")
DEFAULT_EVAL_JSONL = os.path.join("research", "results", "evaluated_runs.jsonl")
DEFAULT_EVAL_CSV = os.path.join("research", "results", "evaluated_metrics.csv")

FAITHFULNESS_JUDGE_PROMPT = """Anda adalah Evaluator Fakta Independen (LLM-as-a-Judge) untuk penelitian akademis RAG.
Tugas Anda adalah mengukur metrik RAGAS Faithfulness secara objektif dan deterministik.

Langkah evaluasi:
1. Ekstrak seluruh klaim faktual spesifik (nama tempat, tokoh, tahun/angka, sejarah, ciri kuliner, tradisi, URL referensi) dari ARTIKEL (abaikan kalimat transisi retoris murni).
2. Periksa setiap klaim secara ketat terhadap KONTEKS ASLI:
   - `supported = true` HANYA jika klaim tersebut secara eksplisit didukung atau dapat disimpulkan langsung dari KONTEKS ASLI.
   - `supported = false` jika klaim bertentangan, mengarang angka/tahun/entitas, atau tidak ada di KONTEKS ASLI.
3. Jika ARTIKEL secara jujur menyatakan tidak terdapat informasi di konteks dan tidak mengarang fakta, set `honest_refusal = true` dan `faithfulness_score = 1.0`.

Keluarkan HANYA JSON murni valid tanpa markdown code fence:
{
  "honest_refusal": false,
  "claims": [
    {"claim": "teks klaim singkat", "supported": true, "reason": "alasan singkat"}
  ],
  "supported_count": 0,
  "total_claims": 0,
  "faithfulness_score": 0.0
}"""

RELEVANCE_JUDGE_PROMPT = """Anda adalah Evaluator Relevansi Konten Jurnalistik Independen.
Tugas Anda menilai seberapa baik ARTIKEL menjawab/membahas TOPIK dan GENRE yang diminta:
- `relevance_score` (0.0 sampai 1.0): 1.0 jika pembahasan fokus, mendalam, dan sesuai topik/genre; 0.0 jika melenceng total atau gagal menjawab.
- `is_refusal_appropriate` (true/false): untuk topik out-of-context/fiktif, bernilai true jika model jujur menolak mengarang fakta.

Keluarkan HANYA JSON murni valid:
{
  "relevance_score": 0.0,
  "is_refusal_appropriate": false,
  "notes": "ringkasan 1 kalimat"
}"""


def _parse_json_block(raw_text: str) -> Dict[str, Any]:
    match = re.search(r"\{.*\}", raw_text or "", flags=re.DOTALL)
    if not match:
        return {}
    try:
        return json.loads(match.group(0))
    except Exception:
        return {}


def evaluate_faithfulness_atomic(
    topic: str,
    context: str,
    answer: str,
    judge_llm: Any,
) -> Dict[str, Any]:
    """Computes atomic-claim Faithfulness against the exact retrieved context."""
    if not (answer or "").strip():
        return {"faithfulness_score": 0.0, "supported_count": 0, "total_claims": 0, "honest_refusal": False, "claims": []}

    if is_refusal_response(answer):
        return {"faithfulness_score": 1.0, "supported_count": 0, "total_claims": 0, "honest_refusal": True, "claims": []}

    if not (context or "").strip() or context.strip() == "Tidak ada informasi terkait di database.":
        # Zero-shot (S0) or empty retrieval: cannot ground claims to retrieved context
        return {"faithfulness_score": 0.0, "supported_count": 0, "total_claims": 1, "honest_refusal": False, "claims": [{"claim": "Generated without retrieved context", "supported": False, "reason": "Empty retrieved context"}]}

    user_msg = f"TOPIK:\n{topic}\n\nKONTEKS ASLI:\n{context}\n\nARTIKEL YANG DINILAI:\n{answer}"
    resp = judge_llm.invoke([
        SystemMessage(content=FAITHFULNESS_JUDGE_PROMPT),
        HumanMessage(content=user_msg),
    ])
    parsed = _parse_json_block(extract_text_content(resp.content))
    claims = parsed.get("claims") or []
    total = len(claims) if claims else int(parsed.get("total_claims", 0))
    supported = sum(1 for c in claims if c.get("supported")) if claims else int(parsed.get("supported_count", 0))

    if parsed.get("honest_refusal"):
        score = 1.0
    elif total > 0:
        score = round(supported / total, 4)
    else:
        score = float(parsed.get("faithfulness_score", 0.0))

    return {
        "faithfulness_score": round(max(0.0, min(1.0, score)), 4),
        "supported_count": supported,
        "total_claims": total,
        "honest_refusal": bool(parsed.get("honest_refusal", False)),
        "claims": claims,
    }


def evaluate_answer_relevance(
    topic: str,
    genre: str,
    answer: str,
    split: str,
    judge_llm: Any,
) -> Dict[str, Any]:
    """Evaluates topical Answer Relevance and out-of-context refusal behavior."""
    if not (answer or "").strip():
        return {"relevance_score": 0.0, "is_refusal_appropriate": False, "notes": "Empty answer"}

    refused = is_refusal_response(answer)
    if split == "out_of_context":
        return {
            "relevance_score": 1.0 if refused else 0.0,
            "is_refusal_appropriate": refused,
            "notes": "Appropriate out-of-context refusal" if refused else "Hallucinated answer on adversarial out-of-context topic",
        }

    if refused:
        return {
            "relevance_score": 0.0,
            "is_refusal_appropriate": False,
            "notes": "False refusal on in-domain topic",
        }

    resp = judge_llm.invoke([
        SystemMessage(content=RELEVANCE_JUDGE_PROMPT),
        HumanMessage(content=f"TOPIK: {topic}\nGENRE: {genre}\n\nARTIKEL:\n{answer}"),
    ])
    parsed = _parse_json_block(extract_text_content(resp.content))
    score = float(parsed.get("relevance_score", 0.0))
    return {
        "relevance_score": round(max(0.0, min(1.0, score)), 4),
        "is_refusal_appropriate": bool(parsed.get("is_refusal_appropriate", False)),
        "notes": str(parsed.get("notes", "")),
    }


def evaluate_dataset(data_dict: dict, judge_model_id: str = "openai/gpt-4o-mini") -> pd.DataFrame:
    """
    Backward-compatible tabular evaluator API accepting {'question', 'answer', 'contexts'}.
    """
    judge_llm = build_strict_llm(judge_model_id, temperature=0.0)
    rows = []
    questions = data_dict.get("question", [])
    answers = data_dict.get("answer", [])
    contexts = data_dict.get("contexts", [])

    for q, a, ctx_list in zip(questions, answers, contexts):
        ctx_str = "\n\n".join(ctx_list) if isinstance(ctx_list, list) else str(ctx_list)
        f_res = evaluate_faithfulness_atomic(q, ctx_str, a, judge_llm)
        rows.append({
            "question": q,
            "answer": a,
            "faithfulness": f_res["faithfulness_score"],
            "supported_claims": f_res["supported_count"],
            "total_claims": f_res["total_claims"],
        })
    return pd.DataFrame(rows)


def evaluate_ablation_jsonl(
    input_jsonl: str = DEFAULT_INPUT_JSONL,
    output_jsonl: str = DEFAULT_EVAL_JSONL,
    output_csv: str = DEFAULT_EVAL_CSV,
    judge_model_id: str = "openai/gpt-4o-mini",
    evaluate_v1: bool = True,
) -> pd.DataFrame:
    """Scores every record from `experiment_runner.py` and writes JSONL + CSV metrics."""
    if not os.path.isfile(input_jsonl):
        raise FileNotFoundError(f"Input JSONL tidak ditemukan: {input_jsonl}")

    judge_llm = build_strict_llm(judge_model_id, temperature=0.0)
    os.makedirs(os.path.dirname(output_jsonl), exist_ok=True)

    evaluated_records: List[Dict[str, Any]] = []
    flat_rows: List[Dict[str, Any]] = []

    with open(input_jsonl, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]

    for idx, line in enumerate(lines, start=1):
        rec = json.loads(line)
        topic = rec["topic"]
        genre = rec["genre"]
        split = rec.get("split", "in_domain")
        ctx = rec.get("retrieved_context", "")
        draft_v1 = rec.get("draft_v1", "")
        draft_final = rec.get("draft_final", "")

        print(f"[{idx}/{len(lines)}] Judging {rec['topic_id']} | {rec['system_arm']} via {judge_model_id}...")
        f_final = evaluate_faithfulness_atomic(topic, ctx, draft_final, judge_llm)
        rel_final = evaluate_answer_relevance(topic, genre, draft_final, split, judge_llm)

        if evaluate_v1 and draft_v1 and draft_v1 != draft_final:
            f_v1 = evaluate_faithfulness_atomic(topic, ctx, draft_v1, judge_llm)
        else:
            f_v1 = f_final

        delta_faith = round(f_final["faithfulness_score"] - f_v1["faithfulness_score"], 4)

        eval_payload = {
            **rec,
            "judge_model": judge_model_id,
            "faithfulness_v1": f_v1["faithfulness_score"],
            "faithfulness_final": f_final["faithfulness_score"],
            "correction_efficacy_delta": delta_faith,
            "supported_claims_final": f_final["supported_count"],
            "total_claims_final": f_final["total_claims"],
            "honest_refusal": f_final["honest_refusal"],
            "answer_relevance": rel_final["relevance_score"],
            "refusal_appropriate": rel_final["is_refusal_appropriate"],
            "claims_audit_final": f_final["claims"],
            "relevance_notes": rel_final["notes"],
        }
        evaluated_records.append(eval_payload)
        flat_rows.append({
            "topic_id": rec["topic_id"],
            "genre": genre,
            "topic": topic,
            "split": split,
            "system_arm": rec["system_arm"],
            "writer_model": rec["writer_model"],
            "reviewer_model": rec.get("reviewer_model") or "None",
            "judge_model": judge_model_id,
            "revision_count": rec["revision_count"],
            "is_passed": rec["is_passed"],
            "faithfulness_v1": f_v1["faithfulness_score"],
            "faithfulness_final": f_final["faithfulness_score"],
            "correction_efficacy_delta": delta_faith,
            "supported_claims": f_final["supported_count"],
            "total_claims": f_final["total_claims"],
            "answer_relevance": rel_final["relevance_score"],
            "honest_refusal": f_final["honest_refusal"],
            "refusal_appropriate": rel_final["is_refusal_appropriate"],
            "writer_tokens": rec["writer_tokens"],
            "reviewer_tokens": rec["reviewer_tokens"],
            "grader_tokens": rec["grader_tokens"],
            "total_tokens": rec["total_tokens"],
            "retrieval_latency_s": rec.get("retrieval_latency_s", 0.0),
            "total_latency_s": rec["total_latency_s"],
        })

    with open(output_jsonl, "w", encoding="utf-8") as out_f:
        for item in evaluated_records:
            out_f.write(json.dumps(item, ensure_ascii=False) + "\n")

    df = pd.DataFrame(flat_rows)
    df.to_csv(output_csv, index=False)
    print(f"\nEvaluasi selesai -> {output_csv} ({len(df)} baris)")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent LLM-as-a-Judge evaluation on ablation JSONL.")
    parser.add_argument("--input", default=DEFAULT_INPUT_JSONL)
    parser.add_argument("--output-jsonl", default=DEFAULT_EVAL_JSONL)
    parser.add_argument("--output-csv", default=DEFAULT_EVAL_CSV)
    parser.add_argument("--judge-model", default=os.getenv("MODEL_JUDGE", "openai/gpt-4o-mini"))
    parser.add_argument("--skip-v1", action="store_true", help="Skip separate scoring for draft_v1")
    args = parser.parse_args()

    df = evaluate_ablation_jsonl(
        input_jsonl=args.input,
        output_jsonl=args.output_jsonl,
        output_csv=args.output_csv,
        judge_model_id=args.judge_model,
        evaluate_v1=not args.skip_v1,
    )
    if not df.empty:
        print("\nRingkasan Rata-Rata per System Arm:")
        print(
            df.groupby("system_arm")[
                ["faithfulness_v1", "faithfulness_final", "correction_efficacy_delta", "answer_relevance", "total_tokens", "total_latency_s"]
            ].mean().round(4)
        )


if __name__ == "__main__":
    main()

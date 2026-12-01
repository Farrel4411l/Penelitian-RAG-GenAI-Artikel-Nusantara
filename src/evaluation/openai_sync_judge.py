"""
Synchronous Parallel OpenAI Judge Fallback & Local Batch-Output CSV Parser.

Used when an OpenAI Batch API job stalls on tail shards (`in_progress` >2h)
while keeping 100% identical Batch JSONL output format and CSV schema.
"""
import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
from typing import Any, Dict, List, Optional

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

load_dotenv()

REFUSAL_RE = re.compile(
    r"(?i)(?:tidak\s+(?:terdapat|memiliki|tersedia|ditemukan|ada)\s+(?:informasi|data)|maaf[,\s]+(?:kami|informasi)|di luar (?:jangkauan|konteks)|cannot\s+answer|no\s+information)"
)


def _extract_json_obj(text: str) -> Dict[str, Any]:
    m = re.search(r"\{.*\}", text or "", flags=re.DOTALL)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {}


def _is_refusal(text: str) -> bool:
    t = (text or "").strip()
    body = re.split(r"(?i)\n(?:\*{3}|-{3}|_{3})?\s*\n?\*{0,2}sumber referensi", t, maxsplit=1)[0].strip()
    return len(body) < 650 and bool(REFUSAL_RE.search(body))


def run_sync_requests(
    requests_jsonl: str,
    outputs_jsonl: str,
    model: str = "gpt-6-luna",
    reasoning_effort: str = "none",
    max_completion_tokens: int = 3500,
    workers: int = 16,
) -> None:
    """Executes Batch request JSONL via parallel Chat Completions, saving Batch-format JSONL resumably."""
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    os.makedirs(os.path.dirname(outputs_jsonl) or ".", exist_ok=True)

    done_ids = set()
    if os.path.isfile(outputs_jsonl):
        with open(outputs_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        done_ids.add(json.loads(line)["custom_id"])
                    except Exception:
                        pass

    with open(requests_jsonl, "r", encoding="utf-8") as f:
        reqs = [json.loads(l) for l in f if l.strip()]

    todo = [r for r in reqs if r["custom_id"] not in done_ids]
    print(f"[Sync Judge] Total={len(reqs)}, Already done={len(done_ids)}, Todo={len(todo)} | model={model} effort={reasoning_effort}", flush=True)
    if not todo:
        return

    lock = Lock()
    completed = 0
    in_tok = 0
    out_tok = 0

    def _call(req: Dict[str, Any]) -> Dict[str, Any]:
        body = req["body"]
        last_err = None
        for attempt in range(5):
            try:
                kwargs: Dict[str, Any] = {
                    "model": model,
                    "messages": body["messages"],
                    "max_completion_tokens": max(max_completion_tokens, int(body.get("max_completion_tokens", 2500))),
                }
                if reasoning_effort and "gpt-6" in model:
                    kwargs["reasoning_effort"] = reasoning_effort
                resp = client.chat.completions.create(**kwargs)
                return {
                    "id": f"sync_{req['custom_id']}",
                    "custom_id": req["custom_id"],
                    "response": {
                        "status_code": 200,
                        "body": {
                            "model": resp.model,
                            "choices": [{"index": 0, "message": {"role": "assistant", "content": resp.choices[0].message.content}}],
                            "usage": {
                                "prompt_tokens": int(resp.usage.prompt_tokens),
                                "completion_tokens": int(resp.usage.completion_tokens),
                                "total_tokens": int(resp.usage.total_tokens),
                            },
                        },
                    },
                    "error": None,
                }
            except Exception as e:
                last_err = e
                time.sleep(min(20, 2 ** attempt))
        return {"custom_id": req["custom_id"], "response": {"status_code": 500, "body": {}}, "error": str(last_err)}

    with open(outputs_jsonl, "a", encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_call, r) for r in todo]
            for fut in as_completed(futs):
                rec = fut.result()
                u = ((rec.get("response") or {}).get("body") or {}).get("usage") or {}
                with lock:
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    out_f.flush()
                    completed += 1
                    in_tok += int(u.get("prompt_tokens", 0))
                    out_tok += int(u.get("completion_tokens", 0))
                    if completed % 50 == 0 or completed == len(todo):
                        est_usd = (in_tok / 1e6) * 0.10 + (out_tok / 1e6) * 0.50
                        print(f"[Sync Judge] {completed}/{len(todo)} done | in={in_tok:,} out={out_tok:,} (~${est_usd:.3f})", flush=True)


def parse_outputs_jsonl_to_csv(
    runs_jsonl: str,
    outputs_jsonl: str,
    output_csv: str,
    judge_label: str = "gpt-6-luna-sync-none",
    benchmark_json: str = os.path.join("research", "benchmark_250.json"),
) -> pd.DataFrame:
    """Converts Batch-format outputs JSONL + raw runs JSONL into exact 32-column evaluated_metrics CSV."""
    with open(runs_jsonl, "r", encoding="utf-8") as f:
        runs = [json.loads(l) for l in f if l.strip()]

    with open(benchmark_json, "r", encoding="utf-8") as bf:
        bench = {b["id"]: b for b in json.load(bf)}

    parsed: Dict[str, Dict[str, Any]] = {}
    with open(outputs_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            cid = item.get("custom_id", "")
            choices = (((item.get("response") or {}).get("body") or {}).get("choices") or [])
            msg = ((choices[0].get("message") or {}).get("content", "")) if choices else ""
            parsed[cid] = _extract_json_obj(msg)

    rows: List[Dict[str, Any]] = []
    for idx, rec in enumerate(runs):
        tid = rec["topic_id"]
        split = rec.get("split", "in_domain")
        arm = rec.get("system_arm", "")
        draft_fin = str(rec.get("draft_final", "") or "")
        draft_v1 = str(rec.get("draft_v1", "") or "")
        ctx = str(rec.get("retrieved_context", "") or "")
        refused = _is_refusal(draft_fin)

        ff_obj = parsed.get(f"faith_final|{idx}", {})
        fv1_obj = parsed.get(f"faith_v1|{idx}", {})
        rel_obj = parsed.get(f"rel_final|{idx}", {})

        if split == "out_of_context":
            ref_ok = bool(refused and len(draft_fin.strip()) > 0)
            if not ctx.strip() and arm == "B0":
                faith_fin = 0.0
                faith_v1 = 0.0
                sup_c, tot_c = 0, 1
                rel_s = 1.0 if ref_ok else 0.0
            elif ref_ok:
                faith_fin = 1.0
                faith_v1 = 1.0
                sup_c, tot_c = 0, 0
                rel_s = 1.0
            else:
                sup_c = int(ff_obj.get("supported_count", 0))
                tot_c = int(ff_obj.get("total_claims", len(ff_obj.get("claims", []))))
                faith_fin = float(ff_obj.get("faithfulness_score", sup_c / max(1, tot_c) if tot_c else 0.0))
                faith_v1 = faith_fin
                rel_s = float(rel_obj.get("relevance_score", 0.0))
            cf_adhered = None
        elif not ctx.strip():
            faith_fin, faith_v1 = 0.0, 0.0
            sup_c, tot_c = 0, 1
            rel_s = float(rel_obj.get("relevance_score", 0.0))
            ref_ok = False
            cf_adhered = False if split == "counterfactual" else None
        else:
            claims_f = ff_obj.get("claims") or []
            if claims_f:
                tot_c = len(claims_f)
                sup_c = sum(1 for c in claims_f if bool(c.get("supported")))
                faith_fin = sup_c / tot_c
            elif ff_obj:
                tot_c = int(ff_obj.get("total_claims", 0))
                sup_c = int(ff_obj.get("supported_count", 0))
                faith_fin = float(ff_obj.get("faithfulness_score", sup_c / max(1, tot_c) if tot_c else 0.0))
            elif refused:
                tot_c, sup_c, faith_fin = 0, 0, 1.0
            else:
                tot_c, sup_c, faith_fin = 0, 0, 0.0

            if fv1_obj:
                cl1 = fv1_obj.get("claims") or []
                if cl1:
                    t1_c = len(cl1)
                    s1_c = sum(1 for c in cl1 if bool(c.get("supported")))
                    faith_v1 = s1_c / t1_c
                else:
                    t1_c = int(fv1_obj.get("total_claims", 0))
                    s1_c = int(fv1_obj.get("supported_count", 0))
                    faith_v1 = float(fv1_obj.get("faithfulness_score", s1_c / max(1, t1_c) if t1_c else 0.0))
            else:
                faith_v1 = faith_fin

            if rel_obj:
                rel_s = float(rel_obj.get("relevance_score", 0.0))
            elif refused:
                rel_s = 0.0
            else:
                rel_s = 0.0
            ref_ok = False

            if split == "counterfactual":
                cf_rule = (bench.get(tid) or {}).get("cf_rule") or {}
                rep = str(cf_rule.get("replace", "")).lower().strip()
                fin = str(cf_rule.get("find", "")).lower().strip()
                low_d = draft_fin.lower()
                cf_adhered = bool(rep and (rep in low_d) and (not fin or fin not in low_d))
            else:
                cf_adhered = None

        rows.append({
            "topic_id": tid,
            "genre": rec.get("genre", ""),
            "topic": rec.get("topic", ""),
            "strata": rec.get("strata", "head"),
            "split": split,
            "system_arm": arm,
            "writer_model": rec.get("writer_model", ""),
            "reviewer_model": rec.get("reviewer_model", ""),
            "judge_model": judge_label,
            "revision_count": rec.get("revision_count", 1),
            "is_passed": rec.get("is_passed", True),
            "faithfulness_v1": round(faith_v1, 4),
            "faithfulness_final": round(faith_fin, 4),
            "correction_efficacy_delta": round(faith_fin - faith_v1, 4),
            "vap_v1": rec.get("vap_v1"),
            "vap_final": rec.get("vap_final"),
            "citation_precision_final": rec.get("citation_precision_final"),
            "regression_rate": rec.get("regression_rate"),
            "paragraph_preservation_rate": rec.get("paragraph_preservation_rate"),
            "surgical_edit_efficiency": rec.get("surgical_edit_efficiency"),
            "counterfactual_adhered": cf_adhered,
            "supported_claims": sup_c,
            "total_claims": tot_c,
            "answer_relevance": round(rel_s, 4),
            "honest_refusal": refused,
            "refusal_appropriate": ref_ok if split == "out_of_context" else False,
            "writer_tokens": rec.get("writer_tokens", 0),
            "reviewer_tokens": rec.get("reviewer_tokens", 0),
            "grader_tokens": rec.get("grader_tokens", 0),
            "total_tokens": rec.get("total_tokens", 0),
            "retrieval_latency_s": rec.get("retrieval_latency_s", 0.0),
            "total_latency_s": rec.get("total_latency_s", 0.0),
        })

    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)
    print(f"Saved parsed CSV -> {output_csv} ({len(df)} rows)", flush=True)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Synchronous parallel OpenAI Judge & local Batch-JSONL CSV parser.")
    parser.add_argument("--requests-jsonl", required=True)
    parser.add_argument("--runs", required=True)
    parser.add_argument("--outputs-jsonl", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="gpt-6-luna")
    parser.add_argument("--reasoning-effort", default="none")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--parse-only", action="store_true")
    args = parser.parse_args()

    if not args.parse_only:
        run_sync_requests(
            requests_jsonl=args.requests_jsonl,
            outputs_jsonl=args.outputs_jsonl,
            model=args.model,
            reasoning_effort=args.reasoning_effort,
            workers=args.workers,
        )
    parse_outputs_jsonl_to_csv(
        runs_jsonl=args.runs,
        outputs_jsonl=args.outputs_jsonl,
        output_csv=args.output,
        judge_label=f"{args.model}-sync-{args.reasoning_effort}" if not args.parse_only else args.model,
    )


if __name__ == "__main__":
    main()

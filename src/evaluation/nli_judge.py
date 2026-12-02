"""
Judge 2: Local Non-LLM Multilingual NLI Entailment Verifier ($0 Cost).

Uses `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` (runs on CPU)
to verify claim entailment against retrieved evidence chunks without any LLM API calls,
eliminating pure "LLM-judging-LLM" bias for Scopus Q1 triangulation.
"""
import argparse
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional

import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.evaluation._eval_utils import is_refusal_response

DEFAULT_NLI_MODEL = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"


class LocalNLIJudge:
    """Lazy-loaded multilingual NLI classifier for premise-hypothesis entailment scoring."""

    def __init__(self, model_name: str = DEFAULT_NLI_MODEL):
        self.model_name = model_name
        self._tokenizer = None
        self._model = None
        self._device = "cpu"
        self._entail_idx = 0
        self._contra_idx = 2

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, use_kernels=False
        )
        self._model.to(self._device)
        self._model.eval()

        id2label = getattr(self._model.config, "id2label", {})
        for idx, lbl in id2label.items():
            low = str(lbl).lower()
            if "entail" in low:
                self._entail_idx = int(idx)
            elif "contradict" in low:
                self._contra_idx = int(idx)

    def score_pairs_batch(
        self, pairs: List[tuple[str, str]], batch_size: int = 12, max_length: int = 224
    ) -> List[Dict[str, float]]:
        """Batched NLI scoring for throughput across focused evidence windows."""
        import torch

        self._load()
        results: List[Dict[str, float]] = []
        for start in range(0, len(pairs), batch_size):
            batch = pairs[start : start + batch_size]
            premises = [p[:750] for p, _ in batch]
            hypotheses = [h[:280] for _, h in batch]
            inputs = self._tokenizer(
                premises,
                hypotheses,
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(self._device)
            with torch.no_grad():
                logits = self._model(**inputs).logits
                probs = torch.softmax(logits, dim=-1).tolist()
            for row in probs:
                results.append({
                    "entailment_prob": round(float(row[self._entail_idx]), 4),
                    "contradiction_prob": round(float(row[self._contra_idx]), 4),
                })
        return results

    def score_pair(self, premise: str, hypothesis: str) -> Dict[str, float]:
        """Scores one (premise, hypothesis) pair returning entailment & contradiction probabilities."""
        return self.score_pairs_batch([(premise, hypothesis)], batch_size=1, max_length=512)[0]

    def score_article_against_context(
        self,
        answer: str,
        context: str,
        entail_threshold: float = 0.50,
        max_sents: int = 12,
    ) -> Dict[str, Any]:
        """
        Splits article body into sentences and checks entailment against the closest
        focused evidence window from retrieved context chunks.
        Provides a deterministic, zero-cost non-LLM Faithfulness proxy (`nli_entail_ratio`).
        """
        if not (answer or "").strip():
            return {"nli_entail_ratio": 0.0, "nli_mean_entail_prob": 0.0, "sentence_count": 0}
        if is_refusal_response(answer):
            return {"nli_entail_ratio": 1.0, "nli_mean_entail_prob": 1.0, "sentence_count": 0}

        body = re.split(r"(?i)\n\*{0,2}sumber referensi:?\*{0,2}", answer)[0].strip()
        sentences = [
            re.sub(r"\[\d+\]", "", s).strip()
            for s in re.split(r"(?<=[.!?])\s+", body)
            if len(s.strip()) >= 35
        ]
        # Build focused 2-sentence evidence windows across [SUMBER ...] blocks
        raw_chunks = [c.strip() for c in re.split(r"\[SUMBER \d+[^\]]*\]", context or "") if len(c.strip()) >= 60]
        if not raw_chunks or not sentences:
            return {"nli_entail_ratio": 0.0, "nli_mean_entail_prob": 0.0, "sentence_count": len(sentences)}

        windows: List[str] = []
        for ch in raw_chunks:
            ch_sents = [x.strip() for x in re.split(r"(?<=[.!?])\s+", ch) if len(x.strip()) >= 20]
            if len(ch_sents) <= 2:
                windows.append(ch[:700])
            else:
                for i in range(len(ch_sents)):
                    win = " ".join(ch_sents[i : i + 2])[:700]
                    windows.append(win)

        # Evenly sample up to max_sents sentences spanning intro, body, and conclusion
        if len(sentences) <= max_sents:
            target_sents = sentences
        else:
            step = len(sentences) / max_sents
            target_sents = [sentences[int(i * step)] for i in range(max_sents)]

        win_words_list = [set(re.findall(r"[a-z0-9]{3,}", w.lower())) for w in windows]
        pairs: List[tuple[str, str]] = []
        for sent in target_sents:
            sent_words = set(re.findall(r"[a-z0-9]{3,}", sent.lower()))
            best_wi = max(range(len(windows)), key=lambda wi: len(sent_words & win_words_list[wi]))
            pairs.append((windows[best_wi], sent))

        pair_scores = self.score_pairs_batch(pairs, batch_size=12, max_length=224) if pairs else []
        best_probs = [ps["entailment_prob"] for ps in pair_scores]
        entailed = sum(1 for p in best_probs if p >= entail_threshold)

        mean_prob = sum(best_probs) / len(best_probs) if best_probs else 0.0
        ratio = entailed / len(best_probs) if best_probs else 0.0
        return {
            "nli_entail_ratio": round(ratio, 4),
            "nli_mean_entail_prob": round(mean_prob, 4),
            "sentence_count": len(best_probs),
        }


def evaluate_jsonl_with_nli(
    runs_jsonl: str = os.path.join("research", "results", "ablation_runs.jsonl"),
    out_csv: str = os.path.join("research", "results", "nli_judge_scores.csv"),
    model_name: str = DEFAULT_NLI_MODEL,
    max_sents: int = 12,
    start_idx: int = 0,
    end_idx: int = 0,
    threads: int = 0,
) -> pd.DataFrame:
    """Scores every run in `ablation_runs.jsonl` (or a slice) using the local NLI Judge ($0 cost)."""
    if threads > 0:
        import torch
        torch.set_num_threads(threads)
    judge = LocalNLIJudge(model_name=model_name)
    rows = []
    with open(runs_jsonl, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]

    hi = end_idx if end_idx > 0 else len(lines)
    target_lines = lines[start_idx:hi]
    for idx, ln in enumerate(target_lines, start=1):
        rec = json.loads(ln)
        res = judge.score_article_against_context(
            rec.get("draft_final", ""), rec.get("retrieved_context", ""), max_sents=max_sents
        )
        rows.append({
            "topic_id": rec["topic_id"],
            "system_arm": rec["system_arm"],
            "split": rec.get("split", "in_domain"),
            "nli_entail_ratio": res["nli_entail_ratio"],
            "nli_mean_entail_prob": res["nli_mean_entail_prob"],
            "nli_sentence_count": res["sentence_count"],
        })
        if idx % 20 == 0 or idx == len(target_lines):
            print(f"[Local NLI Judge {start_idx}:{hi}] Processed {idx}/{len(target_lines)}", flush=True)

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"Saved local NLI scores -> {out_csv} ({len(df)} rows)")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run free local NLI Judge (mDeBERTa-v3-xnli) on ablation runs.")
    parser.add_argument("--input", default=os.path.join("research", "results", "ablation_runs.jsonl"))
    parser.add_argument("--output", default=os.path.join("research", "results", "nli_judge_scores.csv"))
    parser.add_argument("--model", default=DEFAULT_NLI_MODEL)
    parser.add_argument("--max-sents", type=int, default=12)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=0)
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args()
    evaluate_jsonl_with_nli(args.input, args.output, args.model, args.max_sents, args.start, args.end, args.threads)


if __name__ == "__main__":
    main()

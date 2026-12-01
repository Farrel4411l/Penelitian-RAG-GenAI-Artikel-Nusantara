"""
Frozen-Corpus Retrieval Engine & Competitive Baselines (Fase 2).

Supports reproducible retrieval over `research/frozen_corpus_250.jsonl` without
touching live PostgreSQL `langchain_pg_embedding` during benchmark evaluation:
  - `B1`: Standard Dense Top-k (paraphrase-multilingual-MiniLM-L12-v2)
  - `B2`: Hybrid BM25 + Dense (Reciprocal Rank Fusion) + Cross-Encoder Reranker
  - `Corrective`: Multi-query + Context Grader + Round-Robin Diversification
  - Retrieval Evaluator: Context Precision@k, Context Recall@k, MRR, NDCG@k on `retrieval_gold_40.json`
"""
import argparse
import json
import math
import os
import re
import sys
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from langchain_core.messages import HumanMessage, SystemMessage
from rank_bm25 import BM25Okapi

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from src.agents.prompts import GRADER_SYSTEM_PROMPT
from src.evaluation._eval_utils import build_strict_llm, extract_text_content, extract_total_tokens, invoke_with_backoff

DEFAULT_FROZEN_CORPUS = os.path.join("research", "frozen_corpus_250.jsonl")
DEFAULT_GOLD_PATH = os.path.join("research", "retrieval_gold_40.json")
DEFAULT_EMB_CACHE = os.path.join("research", "results", "frozen_corpus_embeddings.npz")


def _tokenize_id(text: str) -> List[str]:
    """Simple Indonesian/alphanumeric tokenizer for BM25."""
    return re.findall(r"[a-z0-9]{2,}", (text or "").lower())


def _format_chunks_with_refs(chunks: List[Dict[str, Any]]) -> str:
    """Formats chunk list into `[SUMBER i | Title | URL]` blocks + unique reference footer."""
    if not chunks:
        return "Tidak ada informasi terkait di database."
    blocks = []
    unique_refs: OrderedDict[str, str] = OrderedDict()
    for i, ch in enumerate(chunks, start=1):
        title = ch.get("title", "Tanpa Judul")
        url = ch.get("url", "#")
        blocks.append(f"[SUMBER {i} | {title} | {url}]\n{ch['text'].strip()}")
        if url not in unique_refs:
            unique_refs[url] = title
    ref_lines = ["=== DAFTAR SUMBER REFERENSI UNIK (CANTUMKAN HANYA SATU KALI PER URL) ==="]
    for idx, (url, title) in enumerate(unique_refs.items(), start=1):
        ref_lines.append(f"{idx}. [{title}]({url})")
    return "\n\n".join(blocks) + "\n\n" + "\n".join(ref_lines)


class FrozenCorpusIndex:
    """In-memory reproducible Dense + BM25 + Optional Cross-Encoder index over `frozen_corpus_250.jsonl`."""

    def __init__(
        self,
        corpus_jsonl: str = DEFAULT_FROZEN_CORPUS,
        emb_cache_path: str = DEFAULT_EMB_CACHE,
        use_cross_encoder: bool = True,
    ):
        self.corpus_jsonl = corpus_jsonl
        self.emb_cache_path = emb_cache_path
        self.records_by_id: Dict[str, Dict[str, Any]] = {}
        self.global_chunks: List[Dict[str, Any]] = []
        self._embedder = None
        self._reranker = None
        self._use_cross_encoder = use_cross_encoder
        self._embeddings: Optional[np.ndarray] = None
        self._bm25: Optional[BM25Okapi] = None

        self._load_corpus()

    def _load_corpus(self) -> None:
        if not os.path.isfile(self.corpus_jsonl):
            raise FileNotFoundError(f"Frozen corpus tidak ditemukan: {self.corpus_jsonl}")
        seen_text_keys = set()
        with open(self.corpus_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                self.records_by_id[rec["topic_id"]] = rec
                # Exclude counterfactual chunks from global pool so clean & CF facts don't collide
                if rec.get("split") == "counterfactual":
                    continue
                for ch in rec.get("chunks", []):
                    key = (ch.get("url", ""), ch.get("text", "")[:120])
                    if key not in seen_text_keys:
                        seen_text_keys.add(key)
                        self.global_chunks.append(ch)

        tokenized = [_tokenize_id(f"{c.get('title', '')} {c['text']}") for c in self.global_chunks]
        if tokenized:
            self._bm25 = BM25Okapi(tokenized)

    def _get_embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", device="cpu")
        return self._embedder

    def _get_reranker(self):
        if not self._use_cross_encoder:
            return None
        if self._reranker is None:
            try:
                from sentence_transformers import CrossEncoder
                self._reranker = CrossEncoder("cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", device="cpu")
            except Exception as exc:
                print(f"[Reranker] CrossEncoder fallback ke RRF lexical-dense score: {exc}")
                self._use_cross_encoder = False
        return self._reranker

    def ensure_embeddings(self) -> np.ndarray:
        """Computes or loads cached L2-normalized embeddings for all global frozen chunks."""
        if self._embeddings is not None:
            return self._embeddings
        if os.path.isfile(self.emb_cache_path):
            data = np.load(self.emb_cache_path)
            if len(data["embeddings"]) == len(self.global_chunks):
                self._embeddings = data["embeddings"]
                return self._embeddings

        embedder = self._get_embedder()
        texts = [f"{c.get('title', '')}\n{c['text']}" for c in self.global_chunks]
        embs = embedder.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        self._embeddings = np.asarray(embs, dtype=np.float32)
        os.makedirs(os.path.dirname(self.emb_cache_path), exist_ok=True)
        np.savez_compressed(self.emb_cache_path, embeddings=self._embeddings)
        return self._embeddings

    def dense_search(self, query: str, top_k: int = 15) -> List[Tuple[int, float]]:
        """Returns list of (chunk_idx, cosine_similarity)."""
        if not self.global_chunks:
            return []
        embs = self.ensure_embeddings()
        q_emb = self._get_embedder().encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        scores = embs @ np.asarray(q_emb, dtype=np.float32)
        top_idxs = np.argsort(-scores)[:top_k]
        return [(int(i), float(scores[i])) for i in top_idxs]

    def bm25_search(self, query: str, top_k: int = 15) -> List[Tuple[int, float]]:
        """Returns list of (chunk_idx, bm25_score)."""
        if not self._bm25 or not self.global_chunks:
            return []
        q_tok = _tokenize_id(query)
        scores = self._bm25.get_scores(q_tok)
        top_idxs = np.argsort(-scores)[:top_k]
        return [(int(i), float(scores[i])) for i in top_idxs if scores[i] > 0]

    def retrieve_b1_dense(self, topic_item: Dict[str, Any], k: int = 10) -> List[Dict[str, Any]]:
        """B1: Standard Dense RAG top-k."""
        if topic_item.get("split") == "counterfactual":
            rec = self.records_by_id.get(topic_item["id"], {})
            return list(rec.get("chunks", []))[:k]
        hits = self.dense_search(topic_item["topic"], top_k=k)
        return [self.global_chunks[idx] for idx, _ in hits]

    def retrieve_b2_hybrid_rerank(
        self,
        topic_item: Dict[str, Any],
        candidate_k: int = 25,
        final_k: int = 10,
        rrf_k: int = 60,
    ) -> List[Dict[str, Any]]:
        """B2: Hybrid BM25 + Dense Reciprocal Rank Fusion + Cross-Encoder Reranker."""
        if topic_item.get("split") == "counterfactual":
            rec = self.records_by_id.get(topic_item["id"], {})
            cands = list(rec.get("chunks", []))
        else:
            dense_hits = self.dense_search(topic_item["topic"], top_k=candidate_k)
            bm25_hits = self.bm25_search(topic_item["topic"], top_k=candidate_k)
            rrf_scores: Dict[int, float] = {}
            for rank, (idx, _) in enumerate(dense_hits, start=1):
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)
            for rank, (idx, _) in enumerate(bm25_hits, start=1):
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)
            ranked_idxs = sorted(rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True)[:candidate_k]
            cands = [self.global_chunks[i] for i in ranked_idxs]

        if not cands:
            return []
        reranker = self._get_reranker()
        if reranker is not None:
            pairs = [(topic_item["topic"], f"{c.get('title', '')}. {c['text']}") for c in cands]
            ce_scores = reranker.predict(pairs)
            scored = sorted(zip(cands, ce_scores), key=lambda x: float(x[1]), reverse=True)
            return [c for c, _ in scored[:final_k]]
        return cands[:final_k]

    def retrieve_corrective(
        self,
        topic_item: Dict[str, Any],
        grader_model_id: str,
        k: int = 15,
    ) -> Tuple[List[Dict[str, Any]], int]:
        """
        Corrective Hybrid Retrieval over the Frozen Corpus:
        Multi-subquery dense+BM25 -> Group by unique URL -> Agent Grader -> Round-Robin diversify.
        """
        topic = topic_item["topic"]
        if topic_item.get("split") == "counterfactual":
            rec = self.records_by_id.get(topic_item["id"], {})
            cands = list(rec.get("chunks", []))
        else:
            subqueries = [
                p.strip()
                for p in re.split(r"\s+(?:dan|serta|atau)\s+|[,&/]", topic, flags=re.IGNORECASE)
                if len(p.strip()) >= 3
            ] or [topic]

            rrf_scores: Dict[int, float] = {}
            for sq in subqueries:
                for rank, (idx, _) in enumerate(self.dense_search(sq, top_k=15), start=1):
                    rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (60 + rank)
                for rank, (idx, _) in enumerate(self.bm25_search(sq, top_k=15), start=1):
                    rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (60 + rank)
            cand_idxs = sorted(rrf_scores.keys(), key=lambda i: rrf_scores[i], reverse=True)[:35]
            cands = [self.global_chunks[i] for i in cand_idxs]

        if not cands:
            return [], 0

        # Group by source title
        grouped: OrderedDict[str, List[Dict[str, Any]]] = OrderedDict()
        for ch in cands:
            t = ch.get("title", "Tanpa Judul")
            grouped.setdefault(t, []).append(ch)

        source_items = list(grouped.items())[:10]
        summary_lines = []
        for i, (title, chs) in enumerate(source_items, start=1):
            snippet = chs[0]["text"].strip().replace("\n", " ")[:450]
            summary_lines.append(f"[{i}] Judul: {title}\nCuplikan: {snippet}")

        grader = build_strict_llm(grader_model_id, temperature=0.0, max_tokens=None, thinking_budget=0)
        resp = invoke_with_backoff(grader, [
            SystemMessage(content=GRADER_SYSTEM_PROMPT),
            HumanMessage(content=f"TOPIK: {topic}\n\nDAFTAR KANDIDAT DOKUMEN:\n" + "\n\n".join(summary_lines)),
        ])
        grader_tokens = extract_total_tokens(resp)
        decision = extract_text_content(resp.content).upper()

        if "TIDAK RELEVAN" in decision and not re.search(r"\d+", decision):
            return [], grader_tokens

        selected = [int(x) for x in re.findall(r"\d+", decision)]
        approved: OrderedDict[str, List[Dict[str, Any]]] = OrderedDict()
        for idx_num in selected:
            if 1 <= idx_num <= len(source_items):
                t, chs = source_items[idx_num - 1]
                approved[t] = chs

        if not approved and "RELEVAN" in decision:
            for t, chs in source_items:
                approved[t] = chs

        if not approved:
            return [], grader_tokens

        # Round-robin diversification
        diversified: List[Dict[str, Any]] = []
        lists = list(approved.values())
        max_len = max(len(lst) for lst in lists)
        for depth in range(max_len):
            for lst in lists:
                if depth < len(lst):
                    diversified.append(lst[depth])
                    if len(diversified) >= k:
                        return diversified, grader_tokens
        return diversified, grader_tokens


def compute_ir_metrics(retrieved_urls: List[str], gold_urls: List[str], k: int = 10) -> Dict[str, float]:
    """
    Computes chunk-level Precision@k and URL-level Recall@k, MRR, and NDCG@k
    (strictly bounded in [0.0, 1.0]).
    """
    top_chunks_urls = retrieved_urls[:k]
    gold_set = set(gold_urls)
    if not gold_set or not top_chunks_urls:
        return {"precision_at_k": 0.0, "recall_at_k": 0.0, "mrr": 0.0, "ndcg_at_k": 0.0}

    chunk_hits = [1 if u in gold_set else 0 for u in top_chunks_urls]
    prec = sum(chunk_hits) / len(top_chunks_urls)

    # Deduplicated URL ranking within top-k chunks for Recall, MRR, and NDCG
    unique_top_urls = list(dict.fromkeys(top_chunks_urls))
    url_hits = [1 if u in gold_set else 0 for u in unique_top_urls]
    rec = sum(url_hits) / len(gold_set)

    mrr = 0.0
    for rank, h in enumerate(url_hits, start=1):
        if h == 1:
            mrr = 1.0 / rank
            break

    dcg = sum(h / math.log2(rank + 1) for rank, h in enumerate(url_hits, start=1))
    ideal_len = min(len(unique_top_urls), len(gold_set))
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_len + 1))
    ndcg = min(1.0, (dcg / idcg)) if idcg > 0 else 0.0

    return {
        "precision_at_k": round(prec, 4),
        "recall_at_k": round(rec, 4),
        "mrr": round(mrr, 4),
        "ndcg_at_k": round(ndcg, 4),
    }


def evaluate_retrieval_gold(
    corpus_jsonl: str = DEFAULT_FROZEN_CORPUS,
    gold_json: str = DEFAULT_GOLD_PATH,
    k: int = 10,
    use_cross_encoder: bool = True,
) -> Dict[str, Dict[str, float]]:
    """Evaluates B1 (Dense) vs B2 (Hybrid BM25+Dense+Reranker) on `retrieval_gold_40.json` ($0 API cost)."""
    index = FrozenCorpusIndex(corpus_jsonl=corpus_jsonl, use_cross_encoder=use_cross_encoder)
    with open(gold_json, "r", encoding="utf-8") as f:
        gold_items = json.load(f)

    results: Dict[str, List[Dict[str, float]]] = {"B1_Dense": [], "B2_Hybrid_Rerank": []}
    for g in gold_items:
        fake_item = {"id": g["topic_id"], "topic": g["query"], "split": "in_domain"}
        b1_chunks = index.retrieve_b1_dense(fake_item, k=k)
        b2_chunks = index.retrieve_b2_hybrid_rerank(fake_item, final_k=k)
        results["B1_Dense"].append(compute_ir_metrics([c["url"] for c in b1_chunks], g["gold_urls"], k=k))
        results["B2_Hybrid_Rerank"].append(compute_ir_metrics([c["url"] for c in b2_chunks], g["gold_urls"], k=k))

    summary: Dict[str, Dict[str, float]] = {}
    for name, rows in results.items():
        summary[name] = {
            metric: round(sum(r[metric] for r in rows) / len(rows), 4)
            for metric in ("precision_at_k", "recall_at_k", "mrr", "ndcg_at_k")
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate B1 vs B2 retrieval metrics on retrieval_gold_40.json ($0 cost).")
    parser.add_argument("--corpus", default=DEFAULT_FROZEN_CORPUS)
    parser.add_argument("--gold", default=DEFAULT_GOLD_PATH)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--no-cross-encoder", action="store_true")
    parser.add_argument("--out-json", default="")
    args = parser.parse_args()
    summary = evaluate_retrieval_gold(
        corpus_jsonl=args.corpus,
        gold_json=args.gold,
        k=args.k,
        use_cross_encoder=not args.no_cross_encoder,
    )
    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        payload = {"k": args.k, "use_cross_encoder": not args.no_cross_encoder, "summary": summary}
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

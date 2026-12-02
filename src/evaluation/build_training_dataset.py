"""
Dataset Construction Pipeline for `NusantaraClaim-16K` (Fase 5B — 4-Class Schema).

Extracts unique atomic claims from Fase 4 experiment judge outputs, maps each
claim to its top-relevant chunks in `frozen_corpus_250.jsonl` (<= 512 tokens),
applies within-topic semantic deduplication (cosine < 0.88), performs a strict
100% Topic-Disjoint Train/Val/Test split, builds a dry-run cost-guarded OpenAI
Batch job (`gpt-6-luna`) to label `UNSUPPORTED / CONTRADICTED / CULTURAL_OVERGEN`
plus generate targeted MiniCheck-style hard negatives, and finalizes ~16K rows.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
load_dotenv()

LABEL_TO_ID = {
    "SUPPORTED": 0,
    "UNSUPPORTED": 1,
    "CONTRADICTED": 2,
    "CULTURAL_OVERGEN": 3,
}
LABEL_TO_3CLASS_NLI = {
    "SUPPORTED": "entailment",
    "UNSUPPORTED": "neutral",
    "CONTRADICTED": "contradiction",
    "CULTURAL_OVERGEN": "contradiction",
}

BATCH_PRICING_PER_1M = {
    "gpt-6-luna": (0.05, 0.25),
    "gpt-4o-mini": (0.075, 0.30),
}

SOURCES_CONFIG = [
    ("tier1", "research/results/ablation_runs.jsonl", "research/results/batch_outputs.jsonl"),
    ("tier2", "research/results/tier2_ablation_80.jsonl", "research/results/tier2_batch_outputs.jsonl"),
    ("cross", "research/results/cross_model_all_360.jsonl", "research/results/cross_model_sync_outputs.jsonl"),
]


def _tokenize_id(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _parse_json_content(raw: str) -> Optional[Dict[str, Any]]:
    if not raw:
        return None
    try:
        return json.loads(raw)
    except Exception:
        m = re.search(r"\{.*\}", raw, flags=re.S)
        if not m:
            return None
        try:
            return json.loads(m.group(0))
        except Exception:
            return None


def _extract_response_content(obj: Dict[str, Any]) -> str:
    if "response" in obj and isinstance(obj["response"], dict):
        choices = obj["response"].get("body", {}).get("choices", [])
        if choices:
            return choices[0].get("message", {}).get("content", "") or ""
    return obj.get("content") or obj.get("raw_output") or ""


def _load_frozen_corpus(path: str) -> Dict[str, Dict[str, Any]]:
    corpus: Dict[str, Dict[str, Any]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                doc = json.loads(line)
                corpus[doc["topic_id"]] = doc
    return corpus


def _align_evidence_top_k(
    claim_text: str,
    chunks: List[Dict[str, Any]],
    bm25: Optional[BM25Okapi],
    chunk_vecs: Optional[np.ndarray],
    claim_vec: Optional[np.ndarray],
    top_k: int = 3,
    max_chars: int = 1650,
) -> str:
    """Selects up to top_k most relevant chunks via hybrid BM25+Cosine within token budget."""
    if not chunks:
        return ""
    if len(chunks) <= top_k:
        joined = "\n\n".join(c.get("text", "").strip() for c in chunks if c.get("text"))
        return joined[:max_chars]

    scores = np.zeros(len(chunks), dtype=np.float32)
    if bm25 is not None:
        b_scores = np.array(bm25.get_scores(_tokenize_id(claim_text)), dtype=np.float32)
        if b_scores.max() > 0:
            scores += 0.45 * (b_scores / (b_scores.max() + 1e-9))
    if chunk_vecs is not None and claim_vec is not None:
        c_sims = (chunk_vecs @ claim_vec).astype(np.float32)
        scores += 0.55 * np.clip(c_sims, 0.0, 1.0)

    order = np.argsort(-scores)[:top_k]
    selected: List[str] = []
    used = 0
    for idx in order:
        txt = (chunks[int(idx)].get("text") or "").strip()
        if not txt:
            continue
        if used + len(txt) > max_chars and selected:
            break
        selected.append(txt[: max(250, max_chars - used)])
        used += len(txt) + 2
    return "\n\n".join(selected)[:max_chars]


def _stratified_topic_split(
    corpus: Dict[str, Dict[str, Any]],
    seed: int = 42,
) -> Dict[str, str]:
    """Strict 100% Topic-Disjoint Train/Val/Test split stratified by (strata, genre)."""
    rng = random.Random(seed)
    buckets: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    for tid, doc in corpus.items():
        if doc.get("strata") == "out_of_context" or not (doc.get("chunks") or []):
            continue
        buckets[(doc.get("strata", "head"), doc.get("genre", ""))].append(tid)

    split_map: Dict[str, str] = {}
    for (_, _), tids in sorted(buckets.items()):
        tids_shuf = list(tids)
        rng.shuffle(tids_shuf)
        n = len(tids_shuf)
        n_test = max(1, round(n * 0.165)) if n >= 3 else (1 if n == 2 else 0)
        n_val = max(1, round(n * 0.115)) if n >= 4 else 0
        for tid in tids_shuf[:n_test]:
            split_map[tid] = "test"
        for tid in tids_shuf[n_test : n_test + n_val]:
            split_map[tid] = "val"
        for tid in tids_shuf[n_test + n_val :]:
            split_map[tid] = "train"

    train_t = {t for t, s in split_map.items() if s == "train"}
    val_t = {t for t, s in split_map.items() if s == "val"}
    test_t = {t for t, s in split_map.items() if s == "test"}
    assert len(train_t & val_t) == 0
    assert len(train_t & test_t) == 0
    assert len(val_t & test_t) == 0
    return split_map


def _collect_unique_claims(corpus: Dict[str, Dict[str, Any]], split_map: Dict[str, str]) -> List[Dict[str, Any]]:
    """Extracts globally deduplicated claims linked to exact topic_id and writer model."""
    records_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
    conflicting = set()

    for tag, run_path, out_path in SOURCES_CONFIG:
        if not (os.path.exists(run_path) and os.path.exists(out_path)):
            continue
        runs = [json.loads(l) for l in open(run_path, encoding="utf-8") if l.strip()]
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                cid = obj.get("custom_id", "")
                if not cid.startswith(("faith_final|", "faith_v1|")):
                    continue
                try:
                    ridx = int(cid.split("|")[-1])
                    run = runs[ridx]
                except Exception:
                    continue
                tid = run.get("topic_id")
                if tid not in split_map:
                    continue
                parsed = _parse_json_content(_extract_response_content(obj))
                if not parsed:
                    continue
                for c in (parsed.get("claims") or []):
                    if not isinstance(c, dict) or not c.get("claim"):
                        continue
                    ctext = re.sub(r"\s+", " ", str(c["claim"]).strip())
                    if len(ctext) < 20 or len(ctext) > 450:
                        continue
                    norm = ctext.lower()
                    sup = bool(c.get("supported"))
                    key = (tid, norm)
                    if key in conflicting:
                        continue
                    if key in records_map:
                        if records_map[key]["raw_supported"] != sup:
                            del records_map[key]
                            conflicting.add(key)
                        continue
                    doc = corpus[tid]
                    records_map[key] = {
                        "topic_id": tid,
                        "genre": doc.get("genre", ""),
                        "strata": doc.get("strata", ""),
                        "split": split_map[tid],
                        "generator_model": str(run.get("writer_model", "")).split("/")[-1],
                        "claim_text": ctext,
                        "raw_supported": sup,
                        "reason": re.sub(r"\s+", " ", str(c.get("reason") or "").strip()),
                        "source_tag": tag,
                    }

    print(f"[Fase 5B] Unique non-conflicting claims extracted: {len(records_map)} (conflicts dropped: {len(conflicting)})", flush=True)
    return list(records_map.values())


def _semantic_dedup_and_align(
    claims: List[Dict[str, Any]],
    corpus: Dict[str, Dict[str, Any]],
    embedder: SentenceTransformer,
    sim_threshold: float = 0.88,
) -> List[Dict[str, Any]]:
    """Deduplicates near-duplicate paraphrases per (topic_id, raw_supported) and aligns evidence chunks."""
    # Pre-encode frozen corpus chunks once
    topic_bm25: Dict[str, BM25Okapi] = {}
    topic_chunk_vecs: Dict[str, np.ndarray] = {}
    all_chunk_texts: List[str] = []
    topic_chunk_ranges: Dict[str, Tuple[int, int]] = {}

    for tid, doc in corpus.items():
        chunks = doc.get("chunks") or []
        if not chunks:
            continue
        texts = [c.get("text", "") for c in chunks]
        topic_bm25[tid] = BM25Okapi([_tokenize_id(t) for t in texts])
        start = len(all_chunk_texts)
        all_chunk_texts.extend(texts)
        topic_chunk_ranges[tid] = (start, len(all_chunk_texts))

    print(f"[Fase 5B] Encoding {len(all_chunk_texts)} corpus chunks and {len(claims)} claims...", flush=True)
    all_cvecs = embedder.encode(all_chunk_texts, normalize_embeddings=True, show_progress_bar=False, batch_size=64)
    for tid, (st, en) in topic_chunk_ranges.items():
        topic_chunk_vecs[tid] = all_cvecs[st:en]

    claim_vecs = embedder.encode(
        [c["claim_text"] for c in claims],
        normalize_embeddings=True,
        show_progress_bar=False,
        batch_size=128,
    )

    by_bucket: Dict[Tuple[str, bool], List[int]] = defaultdict(list)
    for i, c in enumerate(claims):
        by_bucket[(c["topic_id"], c["raw_supported"])].append(i)

    kept: List[Dict[str, Any]] = []
    for (tid, _), idxs in by_bucket.items():
        chosen_vecs: List[np.ndarray] = []
        chunks = corpus[tid].get("chunks") or []
        bm25 = topic_bm25.get(tid)
        cvecs = topic_chunk_vecs.get(tid)
        for idx in idxs:
            v = claim_vecs[idx]
            if chosen_vecs:
                sims = np.dot(np.stack(chosen_vecs), v)
                if float(sims.max()) >= sim_threshold:
                    continue
            chosen_vecs.append(v)
            row = dict(claims[idx])
            row["evidence_text"] = _align_evidence_top_k(row["claim_text"], chunks, bm25, cvecs, v)
            kept.append(row)

    print(f"[Fase 5B] After semantic dedup (<{sim_threshold}): {len(kept)} claims kept.", flush=True)
    return kept


def _build_neg_classify_prompts(neg_claims: List[Dict[str, Any]], batch_size: int = 12) -> List[Dict[str, Any]]:
    """Groups negative claims (with aligned evidence & judge reason) into compact Batch requests."""
    requests = []
    sys_msg = (
        "Anda adalah kurator dataset verifikasi fakta Bahasa Indonesia berstandar ACL/EMNLP. "
        "Klasifikasikan setiap item klaim salah ke tepat SATU dari 3 kelas negatif:\n"
        "- UNSUPPORTED: Detail/opini tambahan yang TIDAK ada di bukti, tetapi tidak secara langsung bertentangan atau menggeneralisasi budaya.\n"
        "- CONTRADICTED: Klaim bertentangan langsung dengan fakta di bukti (salah angka/tahun, tertukar entitas/lokasi/tokoh, membalik fakta).\n"
        "- CULTURAL_OVERGEN: Klaim melakukan generalisasi budaya/kuliner/sejarah Nusantara yang berlebihan/keliru (mis. mengklaim tradisi daerah spesifik berlaku seragam nasional atau di provinsi lain).\n"
        "Jawab JSON valid saja: {\"items\": [{\"id\": int, \"label\": \"UNSUPPORTED|CONTRADICTED|CULTURAL_OVERGEN\"}]}"
    )
    for b_idx in range(0, len(neg_claims), batch_size):
        chunk = neg_claims[b_idx : b_idx + batch_size]
        lines = []
        for j, item in enumerate(chunk):
            ev_short = re.sub(r"\s+", " ", item["evidence_text"])[:550]
            lines.append(
                f"[{j}] KLAIM: {item['claim_text']}\n"
                f"ALASAN_JUDGE: {item['reason'][:220]}\n"
                f"BUKTI_RINGKAS: {ev_short}"
            )
        requests.append({
            "custom_id": f"neg_cls|{b_idx}",
            "method": "POST",
            "url": "/v1/chat/completions",
            "body": {
                "model": "gpt-6-luna",
                "reasoning_effort": "none",
                "response_format": {"type": "json_object"},
                "max_completion_tokens": 750,
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": "\n\n".join(lines)},
                ],
            },
        })
    return requests


def _build_hard_neg_prompts(
    corpus: Dict[str, Dict[str, Any]],
    split_map: Dict[str, str],
    per_split_targets: Dict[str, int],
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Generates MiniCheck-style subtle hard negatives (CONTRADICTED & CULTURAL_OVERGEN) per split."""
    rng = random.Random(seed)
    requests = []
    meta_map: Dict[str, Dict[str, Any]] = {}
    sys_msg = (
        "Anda pembuat pasangan hard-negative verifikasi fakta Bahasa Indonesia (gaya MiniCheck EMNLP 2024). "
        "Dari BUKTI teks Wikipedia Nusantara berikut, buat tepat 3 klaim PALSU yang terlihat sangat meyakinkan dalam bahasa Indonesia:\n"
        "1. entity_or_numeric_contradicted: Ambil 1 kalimat fakta dari BUKTI lalu ubah secara halus 1 entitas (nama pulau/kota/tokoh/organisasi) ATAU 1 angka/tahun agar BERTENTANGAN langsung dengan BUKTI (label: CONTRADICTED).\n"
        "2. cultural_overgen: Buat 1 klaim yang melebih-lebihkan cakupan daerah/suku/tradisi dari BUKTI menjadi klaim seragam nasional/lintas daerah yang keliru (label: CULTURAL_OVERGEN).\n"
        "3. subtle_unsupported: Buat 1 klaim yang terdengar relevan dengan topik, tetapi menyisipkan detail spesifik (fasilitas/rekor/julukan/pendapat) yang TIDAK disebutkan sama sekali di BUKTI (label: UNSUPPORTED).\n"
        "Keluarkan JSON valid saja: {\"hard_negatives\": [{\"label\": \"CONTRADICTED\", \"claim\": \"...\", \"rationale\": \"...\"}, {\"label\": \"CULTURAL_OVERGEN\", \"claim\": \"...\", \"rationale\": \"...\"}, {\"label\": \"UNSUPPORTED\", \"claim\": \"...\", \"rationale\": \"...\"}]}"
    )

    by_split: Dict[str, List[Tuple[str, Dict[str, Any]]]] = defaultdict(list)
    for tid, sp in split_map.items():
        chunks = corpus[tid].get("chunks") or []
        for ch in chunks[:4]:
            if len(ch.get("text", "")) >= 300:
                by_split[sp].append((tid, ch))

    for sp, n_reqs in per_split_targets.items():
        pool = list(by_split[sp])
        rng.shuffle(pool)
        selected = pool[:n_reqs]
        for idx, (tid, ch) in enumerate(selected):
            cid = f"hard_neg|{sp}|{idx}"
            ev = ch["text"].strip()[:1600]
            doc = corpus[tid]
            meta_map[cid] = {
                "topic_id": tid,
                "genre": doc.get("genre", ""),
                "strata": doc.get("strata", ""),
                "split": sp,
                "evidence_text": ev,
            }
            requests.append({
                "custom_id": cid,
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": "gpt-6-luna",
                    "reasoning_effort": "none",
                    "response_format": {"type": "json_object"},
                    "max_completion_tokens": 750,
                    "messages": [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": f"TOPIK: {doc.get('topic')}\nGENRE: {doc.get('genre')}\n\nBUKTI:\n{ev}"},
                    ],
                },
            })
    return requests, meta_map


def prepare_pipeline(
    target_size: int = 16000,
    seed: int = 42,
    model_name: str = "gpt-6-luna",
    dry_run: bool = True,
) -> Dict[str, Any]:
    out_dir = os.path.join("research", "dataset_16k")
    os.makedirs(out_dir, exist_ok=True)
    corpus = _load_frozen_corpus(os.path.join("research", "frozen_corpus_250.jsonl"))
    split_map = _stratified_topic_split(corpus, seed=seed)

    raw_claims = _collect_unique_claims(corpus, split_map)
    embedder = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    dedup_claims = _semantic_dedup_and_align(raw_claims, corpus, embedder, sim_threshold=0.88)

    pos_pool = [c for c in dedup_claims if c["raw_supported"]]
    neg_pool = [c for c in dedup_claims if not c["raw_supported"]]

    # Save deduplicated pool cache
    prep_cache = {
        "split_map": split_map,
        "pos_pool": pos_pool,
        "neg_pool": neg_pool,
    }
    cache_path = os.path.join(out_dir, "prep_pool_cache.json")
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(prep_cache, f, ensure_ascii=False)

    neg_reqs = _build_neg_classify_prompts(neg_pool, batch_size=12)
    # Generate ~2,400 hard negatives (800 chunks x 3 types = 2,400 claims) across splits
    hn_targets = {"train": 560, "val": 100, "test": 140}
    hn_reqs, hn_meta = _build_hard_neg_prompts(corpus, split_map, hn_targets, seed=seed)

    all_reqs = neg_reqs + hn_reqs
    for r in all_reqs:
        r["body"]["model"] = model_name

    req_path = os.path.join(out_dir, "batch_prep_requests.jsonl")
    with open(req_path, "w", encoding="utf-8") as f:
        for r in all_reqs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    meta_path = os.path.join(out_dir, "hard_neg_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(hn_meta, f, ensure_ascii=False)

    est_in_tokens = sum(len(json.dumps(r["body"]["messages"], ensure_ascii=False)) / 3.4 for r in all_reqs)
    est_out_tokens = len(neg_reqs) * 240 + len(hn_reqs) * 260
    p_in, p_out = BATCH_PRICING_PER_1M.get(model_name, (0.05, 0.25))
    est_usd = (est_in_tokens / 1e6) * p_in + (est_out_tokens / 1e6) * p_out

    summary = {
        "topic_splits": dict(Counter(split_map.values())),
        "pos_pool_count": len(pos_pool),
        "pos_by_split": dict(Counter(c["split"] for c in pos_pool)),
        "neg_pool_count": len(neg_pool),
        "neg_by_split": dict(Counter(c["split"] for c in neg_pool)),
        "batch_neg_classify_requests": len(neg_reqs),
        "batch_hard_neg_requests": len(hn_reqs),
        "total_batch_requests": len(all_reqs),
        "model": model_name,
        "estimated_input_tokens": round(est_in_tokens),
        "estimated_output_tokens": round(est_out_tokens),
        "estimated_batch_cost_usd": round(est_usd, 4),
        "target_final_dataset_size": target_size,
        "dry_run": dry_run,
    }
    print("=== FASE 5B DRY-RUN & POOL SUMMARY ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def submit_batch(model_name: str = "gpt-6-luna", max_budget: float = 2.50) -> str:
    out_dir = os.path.join("research", "dataset_16k")
    req_path = os.path.join(out_dir, "batch_prep_requests.jsonl")
    reqs = [json.loads(l) for l in open(req_path, encoding="utf-8") if l.strip()]
    est_in = sum(len(json.dumps(r["body"]["messages"], ensure_ascii=False)) / 3.4 for r in reqs)
    est_out = len(reqs) * 250
    p_in, p_out = BATCH_PRICING_PER_1M.get(model_name, (0.05, 0.25))
    est_usd = (est_in / 1e6) * p_in + (est_out / 1e6) * p_out
    if est_usd > max_budget:
        raise RuntimeError(f"Budget guard triggered: estimated ${est_usd:.4f} > max_budget ${max_budget:.2f}")

    client = OpenAI()
    uploaded = client.files.create(file=open(req_path, "rb"), purpose="batch")
    batch = client.batches.create(
        input_file_id=uploaded.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
        metadata={"project": "NusantaraClaim-16K-v3"},
    )
    meta = {"batch_id": batch.id, "input_file_id": uploaded.id, "estimated_usd": round(est_usd, 4), "requests": len(reqs)}
    with open(os.path.join(out_dir, "batch_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[Fase 5B] Batch submitted cleanly: id={batch.id}, est=${est_usd:.4f}", flush=True)
    return batch.id


def _assign_subtopic_aspect(
    texts: List[str],
    topic_ids: List[str],
    corpus: Dict[str, Dict[str, Any]],
    embedder: SentenceTransformer,
) -> List[str]:
    """Assigns empirical sub-topic aspect using LOOCV frozen-corpus genre centroids."""
    genres = ["Wisata & Destinasi (Travel)", "Kuliner Nusantara", "Sejarah & Misteri Lokal", "Budaya & Fakta Unik"]
    short = {"Wisata & Destinasi (Travel)": "Wisata", "Kuliner Nusantara": "Kuliner", "Sejarah & Misteri Lokal": "Sejarah", "Budaya & Fakta Unik": "Budaya"}
    t_vecs = {}
    t_genre = {}
    tids_eval = [t for t, d in corpus.items() if d.get("genre") in genres and (d.get("chunks") or [])]
    vecs = embedder.encode(["\n".join(c["text"] for c in corpus[t]["chunks"][:4]) for t in tids_eval], normalize_embeddings=True, show_progress_bar=False, batch_size=32)
    for t, v in zip(tids_eval, vecs):
        t_vecs[t] = v
        t_genre[t] = corpus[t]["genre"]
    centroids = {}
    for g in genres:
        s = np.stack([t_vecs[t] for t in tids_eval if t_genre[t] == g]).sum(axis=0)
        centroids[g] = s / (np.linalg.norm(s) + 1e-12)
    cmat = np.stack([centroids[g] for g in genres])
    claim_vecs = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False, batch_size=128)
    sims = claim_vecs @ cmat.T
    return [short[genres[int(np.argmax(sims[i]))]] for i in range(len(texts))]


def repair_empty_sync(model_name: str = "gpt-6-luna", max_budget: float = 1.00, workers: int = 16) -> int:
    """Repairs empty-content Batch responses (reasoning_effort='none') concurrently via Sync API."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    out_dir = os.path.join("research", "dataset_16k")
    req_path = os.path.join(out_dir, "batch_prep_requests.jsonl")
    out_path = os.path.join(out_dir, "batch_prep_outputs.jsonl")

    reqs = [json.loads(l) for l in open(req_path, encoding="utf-8") if l.strip()]
    kept_objs: Dict[str, Dict[str, Any]] = {}
    if os.path.exists(out_path):
        for line in open(out_path, encoding="utf-8"):
            if not line.strip():
                continue
            obj = json.loads(line)
            cid = obj.get("custom_id", "")
            parsed = _parse_json_content(_extract_response_content(obj))
            if parsed and ((cid.startswith("hard_neg|") and parsed.get("hard_negatives")) or (cid.startswith("neg_cls|") and parsed.get("items"))):
                kept_objs[cid] = obj

    missing = [r for r in reqs if r["custom_id"] not in kept_objs]
    est_in = sum(len(json.dumps(r["body"]["messages"], ensure_ascii=False)) / 3.4 for r in missing)
    est_out = len(missing) * 260
    est_usd = (est_in / 1e6) * 0.10 + (est_out / 1e6) * 0.50
    print(f"[Fase 5B Repair] Total={len(reqs)}, AlreadyOK={len(kept_objs)}, Missing={len(missing)}, SyncEst=${est_usd:.4f}", flush=True)
    if est_usd > max_budget:
        raise RuntimeError(f"Budget guard triggered: ${est_usd:.4f} > ${max_budget:.2f}")
    if not missing:
        return 0

    client = OpenAI()

    def _call_one(req: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        cid = req["custom_id"]
        msgs = req["body"]["messages"]
        for attempt in range(3):
            try:
                resp = client.chat.completions.create(
                    model=model_name,
                    messages=msgs,
                    reasoning_effort="none",
                    response_format={"type": "json_object"},
                    max_completion_tokens=750,
                )
                txt = resp.choices[0].message.content or ""
                if txt:
                    return {"custom_id": cid, "content": txt}
            except Exception as exc:
                time.sleep(1.5 * (attempt + 1))
        return None

    recovered = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_call_one, r) for r in missing]
        for idx, fut in enumerate(as_completed(futs), start=1):
            res = fut.result()
            if res is not None:
                kept_objs[res["custom_id"]] = res
                recovered += 1
            if idx % 150 == 0 or idx == len(missing):
                print(f"[Fase 5B Repair] Progress {idx}/{len(missing)} (recovered={recovered})", flush=True)

    with open(out_path, "w", encoding="utf-8") as f:
        for obj in kept_objs.values():
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    print(f"[Fase 5B Repair] Saved {len(kept_objs)} valid outputs to {out_path}", flush=True)
    return recovered


def finalize_dataset(batch_id: Optional[str] = None, target_size: int = 16000, seed: int = 42, wait_poll: bool = True, from_local: bool = False) -> Dict[str, Any]:
    out_dir = os.path.join("research", "dataset_16k")
    batch_out_path = os.path.join(out_dir, "batch_prep_outputs.jsonl")
    if not from_local:
        if not batch_id:
            meta = json.load(open(os.path.join(out_dir, "batch_meta.json"), encoding="utf-8"))
            batch_id = meta["batch_id"]

        client = OpenAI()
        while True:
            b = client.batches.retrieve(batch_id)
            print(f"[Fase 5B] Batch {batch_id} status={b.status} counts={b.request_counts}", flush=True)
            if b.status == "completed":
                break
            if b.status in ("failed", "expired", "cancelled"):
                raise RuntimeError(f"Batch failed: {b.status} {b.errors}")
            if not wait_poll:
                return {"status": b.status}
            time.sleep(20)

        out_bytes = client.files.content(b.output_file_id).read()
        with open(batch_out_path, "wb") as f:
            f.write(out_bytes)

    cache = json.load(open(os.path.join(out_dir, "prep_pool_cache.json"), encoding="utf-8"))
    pos_pool: List[Dict[str, Any]] = cache["pos_pool"]
    neg_pool: List[Dict[str, Any]] = cache["neg_pool"]
    split_map: Dict[str, str] = cache["split_map"]
    hn_meta: Dict[str, Dict[str, Any]] = json.load(open(os.path.join(out_dir, "hard_neg_meta.json"), encoding="utf-8"))
    corpus = _load_frozen_corpus(os.path.join("research", "frozen_corpus_250.jsonl"))

    neg_labels: Dict[int, str] = {}
    hard_negs: List[Dict[str, Any]] = []
    valid_neg_set = {"UNSUPPORTED", "CONTRADICTED", "CULTURAL_OVERGEN"}

    with open(batch_out_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            cid = obj.get("custom_id", "")
            parsed = _parse_json_content(_extract_response_content(obj))
            if not parsed:
                continue
            if cid.startswith("neg_cls|"):
                base_idx = int(cid.split("|")[-1])
                for item in (parsed.get("items") or []):
                    try:
                        idx = base_idx + int(item["id"])
                        lbl = str(item.get("label", "")).upper().strip()
                        if lbl in valid_neg_set:
                            neg_labels[idx] = lbl
                    except Exception:
                        continue
            elif cid.startswith("hard_neg|"):
                m = hn_meta.get(cid)
                if not m:
                    continue
                for hn in (parsed.get("hard_negatives") or []):
                    lbl = str(hn.get("label", "")).upper().strip()
                    ctext = re.sub(r"\s+", " ", str(hn.get("claim") or "").strip())
                    if lbl in valid_neg_set and len(ctext) >= 20:
                        hard_negs.append({
                            "topic_id": m["topic_id"],
                            "genre": m["genre"],
                            "strata": m["strata"],
                            "split": m["split"],
                            "source_origin": f"hard_negative_{lbl.lower()}",
                            "generator_model": "gpt-6-luna_synthetic",
                            "evidence_text": m["evidence_text"],
                            "claim_text": ctext,
                            "label_4class": lbl,
                            "rationale": re.sub(r"\s+", " ", str(hn.get("rationale") or "").strip()),
                        })

    # Combine all verified records per split and balance 50:50 (~8,000 pos + ~8,000 neg = 16,000)
    rng = random.Random(seed)
    all_pos = []
    for c in pos_pool:
        all_pos.append({
            "topic_id": c["topic_id"],
            "genre": c["genre"],
            "strata": c["strata"],
            "split": c["split"],
            "source_origin": "natural_llm",
            "generator_model": c["generator_model"],
            "evidence_text": c["evidence_text"],
            "claim_text": c["claim_text"],
            "label_4class": "SUPPORTED",
            "rationale": c["reason"],
        })

    all_neg = []
    for idx, c in enumerate(neg_pool):
        lbl = neg_labels.get(idx, "UNSUPPORTED")
        all_neg.append({
            "topic_id": c["topic_id"],
            "genre": c["genre"],
            "strata": c["strata"],
            "split": c["split"],
            "source_origin": "natural_llm",
            "generator_model": c["generator_model"],
            "evidence_text": c["evidence_text"],
            "claim_text": c["claim_text"],
            "label_4class": lbl,
            "rationale": c["reason"],
        })
    all_neg.extend(hard_negs)

    split_targets = {
        "train": (round(target_size * 0.75 * 0.5), round(target_size * 0.75 * 0.5)),
        "val": (round(target_size * 0.125 * 0.5), round(target_size * 0.125 * 0.5)),
        "test": (round(target_size * 0.125 * 0.5), round(target_size * 0.125 * 0.5)),
    }

    final_rows: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for sp, (pos_cap, neg_cap) in split_targets.items():
        p_sub = [x for x in all_pos if x["split"] == sp]
        n_sub = [x for x in all_neg if x["split"] == sp]
        # Prioritize keeping all CONTRADICTED & CULTURAL_OVERGEN negatives, then fill with UNSUPPORTED
        n_prio = [x for x in n_sub if x["label_4class"] in ("CONTRADICTED", "CULTURAL_OVERGEN")]
        n_unsup = [x for x in n_sub if x["label_4class"] == "UNSUPPORTED"]
        rng.shuffle(p_sub)
        rng.shuffle(n_prio)
        rng.shuffle(n_unsup)
        chosen_neg = (n_prio + n_unsup)[:neg_cap]
        # Match actual available if one side is slightly lower while keeping ~50:50
        actual_pos_cap = min(pos_cap, len(p_sub), max(len(chosen_neg), int(neg_cap * 1.05)))
        chosen_pos = p_sub[:actual_pos_cap]
        combined = chosen_pos + chosen_neg
        rng.shuffle(combined)
        final_rows[sp] = combined

    # Assert strict topic-disjoint invariant!
    t_sets = {sp: {x["topic_id"] for x in rows} for sp, rows in final_rows.items()}
    assert len(t_sets["train"] & t_sets["val"]) == 0, "Train/Val topic overlap!"
    assert len(t_sets["train"] & t_sets["test"]) == 0, "Train/Test topic overlap!"
    assert len(t_sets["val"] & t_sets["test"]) == 0, "Val/Test topic overlap!"

    # Annotate sub_topic_aspect cleanly
    embedder = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    flat_all = final_rows["train"] + final_rows["val"] + final_rows["test"]
    aspects = _assign_subtopic_aspect([x["claim_text"] for x in flat_all], [x["topic_id"] for x in flat_all], corpus, embedder)
    for row, asp in zip(flat_all, aspects):
        row["sub_topic_aspect"] = asp

    idx_counter = 1
    stats: Dict[str, Any] = {"splits": {}, "total_rows": 0, "topic_leakage_count": 0}
    for sp in ("train", "val", "test"):
        out_jsonl = os.path.join(out_dir, f"{sp}.jsonl")
        rows = final_rows[sp]
        with open(out_jsonl, "w", encoding="utf-8") as f:
            for r in rows:
                lbl = r["label_4class"]
                rec = {
                    "sample_id": f"NC16K_{idx_counter:05d}",
                    "topic_id": r["topic_id"],
                    "genre": r["genre"],
                    "sub_topic_aspect": r["sub_topic_aspect"],
                    "strata": r["strata"],
                    "split": sp,
                    "source_origin": r["source_origin"],
                    "generator_model": r["generator_model"],
                    "evidence_text": r["evidence_text"],
                    "claim_text": r["claim_text"],
                    "label_4class": lbl,
                    "label_id": LABEL_TO_ID[lbl],
                    "label_3class_nli": LABEL_TO_3CLASS_NLI[lbl],
                    "label_binary": 1 if lbl == "SUPPORTED" else 0,
                    "rationale": r["rationale"],
                    "human_verified": False,
                }
                idx_counter += 1
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        stats["total_rows"] += len(rows)
        stats["splits"][sp] = {
            "count": len(rows),
            "unique_topics": len(t_sets[sp]),
            "labels": dict(Counter(r["label_4class"] for r in rows)),
            "source_origins": dict(Counter(r["source_origin"] for r in rows)),
        }

    with open(os.path.join(out_dir, "dataset_card_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    # Export Gold Human Re-Validation Task A sheet (320 stratified held-out test + 100 train audit, blinded)
    test_jsonl_rows = [json.loads(l) for l in open(os.path.join(out_dir, "test.jsonl"), encoding="utf-8")]
    train_jsonl_rows = [json.loads(l) for l in open(os.path.join(out_dir, "train.jsonl"), encoding="utf-8")]
    gold_pick: List[Dict[str, Any]] = []
    for lbl in ("SUPPORTED", "UNSUPPORTED", "CONTRADICTED", "CULTURAL_OVERGEN"):
        sub = [x for x in test_jsonl_rows if x["label_4class"] == lbl]
        rng.shuffle(sub)
        gold_pick.extend(sub[:80])
    train_audit = list(train_jsonl_rows)
    rng.shuffle(train_audit)
    gold_pick.extend(train_audit[:100])
    rng.shuffle(gold_pick)

    gold_csv = os.path.join("research", "results", "human_eval_taskA_gold_test.csv")
    gold_key = os.path.join("research", "results", "human_eval_taskA_v3_key.json")
    keys = []
    with open(gold_csv, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["eval_id", "claim_text", "evidence_text", "rater_label_SUPPORTED_UNSUPPORTED_CONTRADICTED_CULTURAL_OVERGEN", "rater_notes"]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for idx, item in enumerate(gold_pick, start=1):
            eid = f"TA3_{idx:03d}"
            w.writerow({
                "eval_id": eid,
                "claim_text": item["claim_text"],
                "evidence_text": item["evidence_text"],
                "rater_label_SUPPORTED_UNSUPPORTED_CONTRADICTED_CULTURAL_OVERGEN": "",
                "rater_notes": "",
            })
            keys.append({
                "eval_id": eid,
                "sample_id": item["sample_id"],
                "split": item["split"],
                "ai_label": item["label_4class"],
                "source_origin": item["source_origin"],
            })
    with open(gold_key, "w", encoding="utf-8") as f:
        json.dump(keys, f, indent=2, ensure_ascii=False)

    print("=== FASE 5B FINAL DATASET STATS ===")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build NusantaraClaim-16K (4-Class Topic-Disjoint)")
    parser.add_argument("--step", choices=["prepare", "submit-batch", "repair-sync", "finalize"], required=True)
    parser.add_argument("--target-size", type=int, default=16000)
    parser.add_argument("--model", default="gpt-6-luna")
    parser.add_argument("--max-budget", type=float, default=2.50)
    parser.add_argument("--batch-id", default=None)
    parser.add_argument("--from-local", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.step == "prepare":
        prepare_pipeline(target_size=args.target_size, seed=args.seed, model_name=args.model, dry_run=args.dry_run)
    elif args.step == "submit-batch":
        submit_batch(model_name=args.model, max_budget=args.max_budget)
    elif args.step == "repair-sync":
        repair_empty_sync(model_name=args.model, max_budget=args.max_budget)
    elif args.step == "finalize":
        finalize_dataset(batch_id=args.batch_id, target_size=args.target_size, seed=args.seed, from_local=args.from_local)


if __name__ == "__main__":
    main()

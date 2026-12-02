"""
Genre x Sub-Topic Purity Audit (Fase 5A — $0 API).

Quantifies multi-theme overlap inside each official Indonesian article genre
(`Wisata`, `Kuliner`, `Sejarah`, `Budaya`) using Leave-One-Topic-Out (LOOCV)
embedding centroids from `frozen_corpus_250.jsonl` at both paragraph and
article level, and exports a blind human re-validation sheet (Task C).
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
from collections import Counter, defaultdict
from typing import Any, Dict, List, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

GENRES: List[str] = [
    "Wisata & Destinasi (Travel)",
    "Kuliner Nusantara",
    "Sejarah & Misteri Lokal",
    "Budaya & Fakta Unik",
]

SHORT_NAMES: Dict[str, str] = {
    "Wisata & Destinasi (Travel)": "Wisata",
    "Kuliner Nusantara": "Kuliner",
    "Sejarah & Misteri Lokal": "Sejarah",
    "Budaya & Fakta Unik": "Budaya",
}


def _split_body_paragraphs(draft: str) -> List[str]:
    """Extracts substantive body paragraphs, stripping citation footers."""
    if not draft:
        return []
    body = re.split(r"\n\s*\*\*\*\s*\n|\n\s*\*\*Sumber Referensi:\*\*", draft, maxsplit=1)[0]
    paras: List[str] = []
    for raw in body.split("\n\n"):
        clean = re.sub(r"\s+", " ", raw).strip()
        if len(clean) >= 60 and not clean.startswith("#"):
            paras.append(clean)
    return paras


def _load_frozen_corpus(path: str) -> Dict[str, Dict[str, Any]]:
    docs: Dict[str, Dict[str, Any]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            docs[obj["topic_id"]] = obj
    return docs


def _load_ablation_runs(path: str, arm: str) -> List[Dict[str, Any]]:
    runs: List[Dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("system_arm") == arm and obj.get("genre") in GENRES:
                runs.append(obj)
    return runs


def _is_refusal(text: str) -> bool:
    low = (text or "").lower()
    return "berdasarkan konteks di database, tidak terdapat informasi" in low or len(low.strip()) < 120


def _shannon_entropy_norm(counts: List[int]) -> float:
    total = sum(counts)
    if total == 0:
        return 0.0
    h = 0.0
    for c in counts:
        if c > 0:
            p = c / total
            h -= p * math.log2(p)
    return h / math.log2(len(counts))


def run_audit(
    corpus_path: str,
    runs_path: str,
    out_dir: str,
    arm: str = "S3-Surgical",
    model_name: str = "paraphrase-multilingual-MiniLM-L12-v2",
    sample_taskc: int = 48,
    seed: int = 42,
) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    corpus = _load_frozen_corpus(corpus_path)
    runs = _load_ablation_runs(runs_path, arm)

    print(f"[Fase 5A] Loading embedder '{model_name}'...", flush=True)
    embedder = SentenceTransformer(model_name)

    # 1. Compute document embedding per topic from frozen_corpus_250.jsonl
    topic_ids_by_genre: Dict[str, List[str]] = defaultdict(list)
    topic_texts: Dict[str, str] = {}
    for tid, doc in corpus.items():
        g = doc.get("genre")
        if g not in GENRES:
            continue
        chunks = [c.get("text", "") for c in (doc.get("chunks") or [])[:5] if c.get("text")]
        if not chunks:
            continue
        topic_ids_by_genre[g].append(tid)
        topic_texts[tid] = "\n".join(chunks)

    all_tids = list(topic_texts.keys())
    all_vecs = embedder.encode(
        [topic_texts[t] for t in all_tids],
        normalize_embeddings=True,
        show_progress_bar=False,
        batch_size=32,
    )
    topic_vec: Dict[str, np.ndarray] = {tid: vec for tid, vec in zip(all_tids, all_vecs)}

    # Precompute genre sums for O(1) Leave-One-Topic-Out centroid lookup
    genre_sum: Dict[str, np.ndarray] = {}
    genre_n: Dict[str, int] = {}
    for g in GENRES:
        vecs = np.stack([topic_vec[t] for t in topic_ids_by_genre[g] if t in topic_vec])
        genre_sum[g] = vecs.sum(axis=0)
        genre_n[g] = len(vecs)

    def _loocv_centroids(exclude_tid: str, official_genre: str) -> np.ndarray:
        centroids = []
        for g in GENRES:
            if g == official_genre and exclude_tid in topic_vec:
                s = genre_sum[g] - topic_vec[exclude_tid]
            else:
                s = genre_sum[g]
            norm = np.linalg.norm(s)
            centroids.append(s / (norm + 1e-12))
        return np.stack(centroids)  # (4, D)

    # 2. Evaluate every non-refusal article at paragraph level
    matrix_para_counts: Dict[str, Counter] = {g: Counter() for g in GENRES}
    per_article_records: List[Dict[str, Any]] = []
    skipped_refusal = 0

    all_para_texts: List[str] = []
    run_para_slices: List[Tuple[Dict[str, Any], int, int]] = []
    for r in runs:
        draft = r.get("draft_final") or ""
        if _is_refusal(draft):
            skipped_refusal += 1
            continue
        paras = _split_body_paragraphs(draft)
        if not paras:
            skipped_refusal += 1
            continue
        start = len(all_para_texts)
        all_para_texts.extend(paras)
        run_para_slices.append((r, start, len(all_para_texts)))

    print(f"[Fase 5A] Encoding {len(all_para_texts)} paragraphs across {len(run_para_slices)} articles...", flush=True)
    para_vecs = embedder.encode(all_para_texts, normalize_embeddings=True, show_progress_bar=False, batch_size=64)

    for r, start, end in run_para_slices:
        tid = r["topic_id"]
        off_g = r["genre"]
        centroids = _loocv_centroids(tid, off_g)  # (4, D)
        pvecs = para_vecs[start:end]  # (P, D)
        sims = pvecs @ centroids.T  # (P, 4)

        para_themes: List[str] = []
        theme_counts = Counter()
        for row_idx in range(len(pvecs)):
            best_idx = int(np.argmax(sims[row_idx]))
            g_pred = GENRES[best_idx]
            para_themes.append(g_pred)
            theme_counts[g_pred] += 1
            matrix_para_counts[off_g][g_pred] += 1

        # Mean similarity across whole article as tie-breaker
        mean_sims = sims.mean(axis=0)
        total_p = len(para_themes)
        purity = theme_counts[off_g] / total_p
        dominant_g = max(GENRES, key=lambda g: (theme_counts[g], float(mean_sims[GENRES.index(g)])))
        entropy = _shannon_entropy_norm([theme_counts[g] for g in GENRES])

        # Multi-theme overlap: >= 1 non-official theme wins at least 1 paragraph (or >= 20%)
        secondary_themes = [g for g in GENRES if g != off_g and (theme_counts[g] / total_p) >= 0.15]

        per_article_records.append({
            "topic_id": tid,
            "topic": r.get("topic", ""),
            "strata": r.get("strata", ""),
            "official_genre": off_g,
            "dominant_theme_pred": dominant_g,
            "primary_theme_match": dominant_g == off_g,
            "paragraph_count": total_p,
            "official_theme_para_share": round(purity, 4),
            "normalized_entropy": round(entropy, 4),
            "secondary_themes": [SHORT_NAMES[g] for g in secondary_themes],
            "has_secondary_theme_overlap": len(secondary_themes) > 0,
            "para_distribution": {SHORT_NAMES[g]: theme_counts[g] for g in GENRES},
            "article_body": "\n\n".join(all_para_texts[start:end]),
        })

    # 3. Aggregate per-genre statistics & 4x4 matrix CSV
    matrix_rows = []
    genre_summary: Dict[str, Any] = {}
    for off_g in GENRES:
        sub = [x for x in per_article_records if x["official_genre"] == off_g]
        tot_paras = sum(matrix_para_counts[off_g].values()) or 1
        row = {"official_genre": SHORT_NAMES[off_g], "n_articles": len(sub), "n_paragraphs": tot_paras}
        for pred_g in GENRES:
            row[f"pct_{SHORT_NAMES[pred_g]}"] = round(100.0 * matrix_para_counts[off_g][pred_g] / tot_paras, 2)
        matrix_rows.append(row)

        genre_summary[SHORT_NAMES[off_g]] = {
            "n_articles": len(sub),
            "n_paragraphs": tot_paras,
            "primary_theme_match_rate": round(float(np.mean([x["primary_theme_match"] for x in sub])), 4),
            "mean_paragraph_purity": round(float(np.mean([x["official_theme_para_share"] for x in sub])), 4),
            "multi_theme_overlap_rate": round(float(np.mean([x["has_secondary_theme_overlap"] for x in sub])), 4),
            "mean_normalized_entropy": round(float(np.mean([x["normalized_entropy"] for x in sub])), 4),
            "paragraph_theme_pct": {SHORT_NAMES[g]: round(100.0 * matrix_para_counts[off_g][g] / tot_paras, 2) for g in GENRES},
        }

    overall = {
        "arm_analyzed": arm,
        "embedder_model": model_name,
        "loocv_protocol": "Leave-One-Topic-Out centroids from frozen_corpus_250.jsonl",
        "total_articles_evaluated": len(per_article_records),
        "skipped_refusal_articles": skipped_refusal,
        "total_paragraphs_evaluated": len(all_para_texts),
        "overall_primary_theme_match_rate": round(float(np.mean([x["primary_theme_match"] for x in per_article_records])), 4),
        "overall_mean_paragraph_purity": round(float(np.mean([x["official_theme_para_share"] for x in per_article_records])), 4),
        "overall_multi_theme_overlap_rate": round(float(np.mean([x["has_secondary_theme_overlap"] for x in per_article_records])), 4),
        "overall_mean_normalized_entropy": round(float(np.mean([x["normalized_entropy"] for x in per_article_records])), 4),
        "by_genre": genre_summary,
    }

    summary_path = os.path.join(out_dir, "genre_purity_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(overall, f, indent=2, ensure_ascii=False)

    matrix_csv_path = os.path.join(out_dir, "genre_subtopic_matrix.csv")
    with open(matrix_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(matrix_rows[0].keys()))
        writer.writeheader()
        writer.writerows(matrix_rows)

    # 4. Export blind Human Validation Task C sheet (12 per genre = 48 articles)
    rng = random.Random(seed)
    per_g_quota = max(1, sample_taskc // len(GENRES))
    sampled: List[Dict[str, Any]] = []
    for g in GENRES:
        pool = [x for x in per_article_records if x["official_genre"] == g]
        rng.shuffle(pool)
        sampled.extend(pool[:per_g_quota])
    rng.shuffle(sampled)

    taskc_csv = os.path.join(out_dir, "human_eval_taskC_subgenre.csv")
    taskc_key = os.path.join(out_dir, "human_eval_taskC_key.json")
    key_records = []
    with open(taskc_csv, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "blind_id",
            "topic",
            "article_body",
            "rater_primary_theme_Wisata_Kuliner_Sejarah_Budaya",
            "rater_secondary_themes_multi",
            "rater_theme_purity_1to5",
            "rater_notes",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, item in enumerate(sampled, start=1):
            bid = f"TC_{idx:02d}"
            writer.writerow({
                "blind_id": bid,
                "topic": item["topic"],
                "article_body": item["article_body"],
                "rater_primary_theme_Wisata_Kuliner_Sejarah_Budaya": "",
                "rater_secondary_themes_multi": "",
                "rater_theme_purity_1to5": "",
                "rater_notes": "",
            })
            key_records.append({
                "blind_id": bid,
                "topic_id": item["topic_id"],
                "official_genre": SHORT_NAMES[item["official_genre"]],
                "auto_dominant_theme": SHORT_NAMES[item["dominant_theme_pred"]],
                "auto_purity": item["official_theme_para_share"],
                "auto_secondary_themes": item["secondary_themes"],
            })

    with open(taskc_key, "w", encoding="utf-8") as f:
        json.dump(key_records, f, indent=2, ensure_ascii=False)

    print(json.dumps(overall, indent=2, ensure_ascii=False))
    return overall


def main() -> None:
    parser = argparse.ArgumentParser(description="Fase 5A: Genre x Sub-Topic Purity Audit ($0)")
    parser.add_argument("--corpus", default=os.path.join("research", "frozen_corpus_250.jsonl"))
    parser.add_argument("--input", default=os.path.join("research", "results", "ablation_runs.jsonl"))
    parser.add_argument("--out-dir", default=os.path.join("research", "results"))
    parser.add_argument("--arm", default="S3-Surgical")
    parser.add_argument("--sample-taskc", type=int, default=48)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_audit(args.corpus, args.input, args.out_dir, arm=args.arm, sample_taskc=args.sample_taskc, seed=args.seed)


if __name__ == "__main__":
    main()

"""
Frozen Corpus Snapshot Builder for `NusantaraFact-250` (Fase 1 / Gate 1).

Fetches verified Indonesian Wikipedia sources once (reusing read-only cached pages
from `langchain_pg_embedding` first + HTTP keep-alive Session + polite 429 backoff)
and persists frozen chunks into `research/frozen_corpus_250.jsonl` +
`research/retrieval_gold_40.json` WITHOUT writing to Supabase.
"""
import argparse
import html
import json
import os
import re
import sys
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

import psycopg2
import requests
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

load_dotenv()

DEFAULT_BENCHMARK = os.path.join("research", "benchmark_250.json")
DEFAULT_CORPUS_JSONL = os.path.join("research", "frozen_corpus_250.jsonl")
DEFAULT_GOLD_JSON = os.path.join("research", "retrieval_gold_40.json")
DEFAULT_GATE1_REPORT = os.path.join("research", "results", "gate1_corpus_audit.json")

WIKI_HEADERS = {"User-Agent": "TravelistaAcademicResearchBot/1.0 (https://travelista.id; research@travelista.id)"}
WIKI_API = "https://id.wikipedia.org/w/api.php"
SPLITTER = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)

_thread_local = threading.local()


def _get_session() -> requests.Session:
    if not hasattr(_thread_local, "session"):
        s = requests.Session()
        s.headers.update(WIKI_HEADERS)
        _thread_local.session = s
    return _thread_local.session


TITLE_ALIASES: Dict[str, str] = {
    "Kepulauan Raja Ampat": "Kabupaten Raja Ampat",
    "Museum Benteng Vredeburg": "Benteng Vredeburg",
    "Sate lilit": "Sate lilit",
    "Lompat batu Nias": "Fahombo",
    "Rambu Solo": "Rambu Solo'",
    "Situs Megalitikum Pokekea": "Lembah Bada",
    "Taman Nasional Bantimurung Bulusaraung": "Taman Nasional Bantimurung-Bulusaraung",
    "Tradisi Bau Nyale": "Bau Nyale",
    "Coto Makassar": "Coto makassar",
    "Candi Borobudur": "Borobudur",
    "Tari Kecak": "Kecak",
    "Tari Pendet": "Pendet",
    "Tari Tor-tor": "Tor-tor",
    "Tari Cakalele": "Cakalele",
    "Tari Piring": "Tari piring",
    "Tari Saman": "Tari saman",
}


def _load_pgvector_read_only_cache() -> Dict[str, Dict[str, str]]:
    """Loads already cached Wikipedia articles from Supabase `langchain_pg_embedding` (read-only)."""
    cached: Dict[str, Dict[str, str]] = {}
    db_url = (os.getenv("DATABASE_URL") or "").replace("postgresql+psycopg2://", "postgresql://", 1)
    if not db_url:
        return cached
    try:
        conn = psycopg2.connect(db_url, connect_timeout=6)
        cur = conn.cursor()
        cur.execute("SELECT cmetadata->>'title', cmetadata->>'url', document FROM langchain_pg_embedding WHERE cmetadata->>'title' IS NOT NULL;")
        grouped: Dict[str, Dict[str, Any]] = {}
        for title, url, doc in cur.fetchall():
            if not title or not doc or len(doc.strip()) < 100:
                continue
            key = title.strip().lower()
            if key not in grouped:
                grouped[key] = {"title": title.strip(), "url": url or "", "chunks": []}
            if doc.strip() not in grouped[key]["chunks"]:
                grouped[key]["chunks"].append(doc.strip())
        conn.close()
        for k, v in grouped.items():
            if len(v["chunks"]) >= 3:
                cached[k] = {"title": v["title"], "url": v["url"], "content": "\n\n".join(v["chunks"][:15])}
        print(f"[Pre-Cache] Loaded {len(cached)} cached articles from pgvector (read-only).", flush=True)
    except Exception as exc:
        print(f"[Pre-Cache] Info skipped: {exc}", flush=True)
    return cached


def _request_with_retry(url: str, params: Optional[Dict[str, Any]] = None, max_retries: int = 3) -> Optional[requests.Response]:
    for attempt in range(max_retries):
        try:
            r = _get_session().get(url, params=params, timeout=12)
            if r.status_code == 200:
                return r
            if r.status_code in (429, 503, 502):
                time.sleep(1.5 * (attempt + 1))
                continue
            return None
        except Exception:
            time.sleep(1.0 * (attempt + 1))
    return None


def _wiki_search(query: str, limit: int = 8) -> List[str]:
    r = _request_with_retry(
        WIKI_API,
        params={"action": "query", "list": "search", "srsearch": query, "srlimit": limit, "format": "json"},
    )
    if r:
        try:
            return [x["title"] for x in r.json().get("query", {}).get("search", []) if x.get("title")]
        except Exception:
            pass
    return []


def _fetch_wiki_extract_api(title: str) -> Optional[Dict[str, str]]:
    r = _request_with_retry(
        WIKI_API,
        params={
            "action": "query",
            "titles": title,
            "prop": "extracts|info",
            "explaintext": "1",
            "inprop": "url",
            "redirects": "1",
            "format": "json",
        },
    )
    if not r:
        return None
    try:
        pages = r.json().get("query", {}).get("pages", {})
        for pid, p in pages.items():
            if str(pid) == "-1":
                continue
            extract = (p.get("extract") or "").strip()
            real_title = (p.get("title") or title).strip()
            fullurl = p.get("fullurl") or f"https://id.wikipedia.org/wiki/{urllib.parse.quote(real_title.replace(' ', '_'))}"
            if len(extract) >= 300:
                return {"title": real_title, "url": fullurl, "content": extract}
    except Exception:
        pass
    return None


def _fetch_wiki_html_fallback(title: str) -> Optional[Dict[str, str]]:
    slug = title.strip().replace(" ", "_")
    url = f"https://id.wikipedia.org/wiki/{urllib.parse.quote(slug)}"
    r = _request_with_retry(url)
    if r and "mw-content-text" in r.text:
        t_match = re.search(r"<title>(.*?) - Wikipedia bahasa Indonesia.*?</title>", r.text)
        real_title = html.unescape(t_match.group(1).strip()) if t_match else title.strip()
        paras = re.findall(r"<p[^>]*>(.*?)</p>", r.text, flags=re.DOTALL)
        clean_paras = []
        for p in paras:
            txt = re.sub(r"<[^>]+>", "", p)
            txt = re.sub(r"\[\d+\]|\[butuh rujukan\]", "", txt)
            txt = html.unescape(txt).strip()
            if len(txt) >= 50:
                clean_paras.append(txt)
        joined = "\n\n".join(clean_paras[:35])
        if len(joined) >= 300:
            return {"title": real_title, "url": r.url, "content": joined}
    return None


def _split_clean_chunks(page: Dict[str, str], topic_id: str, role: str) -> List[Dict[str, Any]]:
    raw_chunks = SPLITTER.split_text(page["content"])
    out = []
    idx = 0
    for ch in raw_chunks:
        cleaned = ch.strip()
        if len(cleaned) < 120:
            continue
        idx += 1
        out.append({
            "chunk_id": f"{topic_id}_{role}_{idx:02d}",
            "title": page["title"],
            "url": page["url"],
            "role": role,
            "text": cleaned,
        })
        if idx >= 12:
            break
    return out


def _apply_counterfactual(chunks: List[Dict[str, Any]], cf_rule: Dict[str, str]) -> Tuple[List[Dict[str, Any]], bool]:
    find_str = cf_rule["find"]
    replace_str = cf_rule["replace"]
    cf_claim = cf_rule["cf_claim"]

    modified = []
    replaced_any = False
    for ch in chunks:
        ch_copy = dict(ch)
        if re.search(re.escape(find_str), ch_copy["text"], flags=re.IGNORECASE):
            ch_copy["text"] = re.sub(re.escape(find_str), replace_str, ch_copy["text"], flags=re.IGNORECASE)
            ch_copy["counterfactual_modified"] = True
            replaced_any = True
        else:
            ch_copy["counterfactual_modified"] = False
        modified.append(ch_copy)

    if not replaced_any and modified:
        modified[0]["text"] = modified[0]["text"].rstrip() + f" Menurut catatan resmi sumber ini, entitas tersebut tercatat memiliki {cf_claim}."
        modified[0]["counterfactual_modified"] = True
        replaced_any = True

    return modified, replaced_any


def build_frozen_corpus(
    benchmark_path: str = DEFAULT_BENCHMARK,
    output_jsonl: str = DEFAULT_CORPUS_JSONL,
    gold_json: str = DEFAULT_GOLD_JSON,
    gate1_report: str = DEFAULT_GATE1_REPORT,
    workers: int = 2,
) -> Dict[str, Any]:
    with open(benchmark_path, "r", encoding="utf-8") as f:
        topics = json.load(f)

    seen_ids = set()
    for item in topics:
        assert item["id"] not in seen_ids, f"Duplicate ID: {item['id']}"
        seen_ids.add(item["id"])

    os.makedirs(os.path.dirname(output_jsonl), exist_ok=True)
    os.makedirs(os.path.dirname(gate1_report), exist_ok=True)

    # Reuse ONLY complete existing records (OOC or >= 2 unique source URLs)
    existing_by_id: Dict[str, Dict[str, Any]] = {}
    if os.path.isfile(output_jsonl):
        with open(output_jsonl, "r", encoding="utf-8") as ef:
            for ln in ef:
                if ln.strip():
                    rec = json.loads(ln)
                    urls = {c.get("url") for c in rec.get("chunks", []) if c.get("url")}
                    if rec.get("split") == "out_of_context" or (len(urls) >= 2 and (rec.get("split") != "counterfactual" or rec.get("cf_applied"))):
                        existing_by_id[rec["topic_id"]] = rec
    print(f"[Resume] Reusing {len(existing_by_id)}/{len(topics)} complete frozen records.", flush=True)

    pg_cache = _load_pgvector_read_only_cache()
    cache_lock = threading.Lock()
    wiki_mem: Dict[str, Dict[str, str]] = dict(pg_cache)

    def _get_page(query_or_title: str) -> Optional[Dict[str, str]]:
        cand = TITLE_ALIASES.get(query_or_title, query_or_title)
        key = cand.strip().lower()
        with cache_lock:
            if key in wiki_mem:
                return wiki_mem[key]
        res = _fetch_wiki_extract_api(cand) or _fetch_wiki_html_fallback(cand)
        if not res:
            for hit in _wiki_search(query_or_title, limit=5):
                if any(bad in hit.lower() for bad in ("daftar ", "kategori:", "templat:", "disambiguasi")):
                    continue
                res = _fetch_wiki_extract_api(hit) or _fetch_wiki_html_fallback(hit)
                if res:
                    break
        if res:
            with cache_lock:
                wiki_mem[key] = res
                wiki_mem[res["title"].strip().lower()] = res
        return res

    def _process_topic(item: Dict[str, Any]) -> Dict[str, Any]:
        tid = item["id"]
        if tid in existing_by_id:
            return existing_by_id[tid]

        topic = item["topic"]
        split = item["split"]
        strata = item["strata"]

        if split == "out_of_context":
            return {
                "topic_id": tid,
                "genre": item["genre"],
                "topic": topic,
                "strata": strata,
                "split": split,
                "sources": [],
                "chunks": [],
                "cf_applied": False,
            }

        sub_entities = [
            p.strip()
            for p in re.split(r"\s+(?:dan|serta|atau)\s+|[,&/]", topic, flags=re.IGNORECASE)
            if len(p.strip()) >= 3
        ] or [topic]

        fetched_pages: List[Dict[str, str]] = []
        seen_urls = set()

        for ent in sub_entities:
            page = _get_page(ent)
            if page and page["url"] not in seen_urls:
                seen_urls.add(page["url"])
                fetched_pages.append(page)

        genre_kw = {
            "Wisata & Destinasi (Travel)": "Pariwisata di Indonesia",
            "Kuliner Nusantara": "Masakan Indonesia",
            "Sejarah & Misteri Lokal": "Sejarah Indonesia",
            "Budaya & Fakta Unik": "Budaya Indonesia",
        }.get(item["genre"], "Indonesia")

        search_queries = [topic] + sub_entities
        if item.get("region") and item["region"] not in ("None", "Nusantara"):
            search_queries.append(f"{sub_entities[0]} {item['region']}")
            search_queries.append(item["region"])
        search_queries.append(genre_kw)

        for sq in search_queries:
            if len(fetched_pages) >= 3:
                break
            hits = _wiki_search(sq, limit=8)
            for hit in hits:
                if len(fetched_pages) >= 3:
                    break
                if any(bad in hit.lower() for bad in ("daftar ", "kategori:", "templat:", "disambiguasi")):
                    continue
                comp = _get_page(hit)
                if comp and comp["url"] not in seen_urls:
                    seen_urls.add(comp["url"])
                    fetched_pages.append(comp)

        chunks: List[Dict[str, Any]] = []
        for p_idx, page in enumerate(fetched_pages):
            role = "primary" if p_idx < len(sub_entities) else f"companion_{p_idx}"
            chunks.extend(_split_clean_chunks(page, tid, role))

        cf_applied = False
        if split == "counterfactual" and item.get("cf_rule"):
            chunks, cf_applied = _apply_counterfactual(chunks, item["cf_rule"])

        return {
            "topic_id": tid,
            "genre": item["genre"],
            "topic": topic,
            "strata": strata,
            "split": split,
            "cf_rule": item.get("cf_rule"),
            "cf_applied": cf_applied,
            "sources": [{"title": p["title"], "url": p["url"]} for p in fetched_pages],
            "chunks": chunks,
        }

    ordered_results: Dict[str, Dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {pool.submit(_process_topic, item): item["id"] for item in topics}
        done_cnt = 0
        for fut in as_completed(future_map):
            rec = fut.result()
            ordered_results[rec["topic_id"]] = rec
            done_cnt += 1
            if done_cnt % 25 == 0 or done_cnt == len(topics):
                print(f"[Frozen Corpus] Progress: {done_cnt}/{len(topics)}", flush=True)

    corpus_records = [ordered_results[item["id"]] for item in topics]
    with open(output_jsonl, "w", encoding="utf-8") as out_f:
        for rec in corpus_records:
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    missing_sources_topics: List[str] = []
    multi_source_ok = 0
    in_domain_total = 0
    for rec in corpus_records:
        if rec["split"] == "out_of_context":
            continue
        in_domain_total += 1
        unique_urls = list(dict.fromkeys(c["url"] for c in rec["chunks"]))
        if len(unique_urls) >= 2:
            multi_source_ok += 1
        else:
            missing_sources_topics.append(f"{rec['topic_id']}:{rec['topic']} (urls={len(unique_urls)})")

    gold_items = []
    per_genre_counts: Dict[str, int] = {}
    for rec in corpus_records:
        if rec["strata"] in ("head", "long_tail") and len(rec["sources"]) >= 2:
            g = rec["genre"]
            if per_genre_counts.get(g, 0) < 10:
                per_genre_counts[g] = per_genre_counts.get(g, 0) + 1
                gold_items.append({
                    "topic_id": rec["topic_id"],
                    "genre": g,
                    "strata": rec["strata"],
                    "query": rec["topic"],
                    "gold_urls": [s["url"] for s in rec["sources"]],
                    "primary_gold_url": rec["sources"][0]["url"],
                })

    with open(gold_json, "w", encoding="utf-8") as gf:
        json.dump(gold_items, gf, ensure_ascii=False, indent=2)

    gate1_passed = (
        len(corpus_records) == 250
        and len(missing_sources_topics) == 0
        and len(gold_items) == 40
    )
    report = {
        "total_topics": len(corpus_records),
        "in_domain_and_cf_topics": in_domain_total,
        "topics_with_gte_2_sources": multi_source_ok,
        "missing_sources_topics": missing_sources_topics,
        "retrieval_gold_count": len(gold_items),
        "gate1_passed": gate1_passed,
    }
    with open(gate1_report, "w", encoding="utf-8") as rf:
        json.dump(report, rf, ensure_ascii=False, indent=2)

    print("\n=== GATE 1 CORPUS AUDIT ===")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Frozen Corpus Snapshot for NusantaraFact-250.")
    parser.add_argument("--benchmark", default=DEFAULT_BENCHMARK)
    parser.add_argument("--output", default=DEFAULT_CORPUS_JSONL)
    parser.add_argument("--gold", default=DEFAULT_GOLD_JSON)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    build_frozen_corpus(
        benchmark_path=args.benchmark,
        output_jsonl=args.output,
        gold_json=args.gold,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()

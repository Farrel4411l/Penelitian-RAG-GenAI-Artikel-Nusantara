"""
ACV-RAG: Asymmetric Claim-Verified Corrective RAG with Surgical Patching (Paper 1 Proposed Method).

Implements the 5-stage pipeline:
  1. Corrective Hybrid Retrieval (reuses FrozenCorpusIndex / search.py)
  2. Grounded Long-Form Writer with Sentence-Level Inline Citations `[1]`, `[2]`
  3. VeriScore-Style Claim Decomposer (separating verifiable factual claims vs narrative transitions)
  4. Information-Asymmetric Cross-Model Checker (Model B != Model A, temp=0.0, BLIND to full prose)
  5. Localized Surgical Patcher + Zero-Regression Diff Guard
"""
import json
import re
import time
from typing import Any, Dict, List, Optional, Tuple
from langchain_core.messages import HumanMessage, SystemMessage
from src.agents.writer_agent import deduplicate_references
from src.evaluation._eval_utils import (
    extract_text_content,
    extract_total_tokens,
    invoke_with_backoff,
    is_refusal_response,
    strip_think_tags,
)

ACV_WRITER_SYSTEM_PROMPT = """Anda adalah Jurnalis Travel, Kuliner, Budaya, dan Sejarah Senior untuk portal "Travelista.id".
Tulis artikel panjang (5 sampai 8 paragraf) berbahasa Indonesia jurnalistik yang mengalir natural, memikat, relevan dengan sudut pandang topik, namun 100% akurat terhadap KONTEKS ASLI.

ATURAN WAJIB ANTI-HALUSINASI & INLINE ATTRIBUTION:
1. PANJANG & GAYA JURNALISTIK: Jika KONTEKS ASLI relevan atau membahas entitas/sub-topik terkait (termasuk variasi ejaan daerah seperti Baduy/Badui), Anda WAJIB menulis 5 sampai 8 paragraf isi dengan kalimat pembuka (hook) yang menarik, alur hidup, serta penutup informatif. Soroti daya tarik wisata, kuliner, sejarah, atau budaya yang ada di KONTEKS ASLI (jangan mengarang tips akses/harga di luar konteks).
2. SINTESIS MULTI-SUMBER & SETIA PADA KONTEKS: Anda HANYA boleh menggunakan fakta sejarah, angka, lokasi, dan entitas yang ada di KONTEKS ASLI. Jika Konteks menyediakan beberapa artikel (`[SUMBER 1]`, `[SUMBER 2]`, dst.), padukan fakta dari minimal 2–3 sumber berbeda secara menyeluruh.
3. SITASI INLINE PER KALIMAT: Setiap kalimat yang memuat klaim faktual spesifik WAJIB mencantumkan nomor rujukan sumber sesuai label `[SUMBER i]` pada Konteks (contoh: "...dibangun pada abad ke-9 [1]." atau "...berasal dari Sumatera Barat [2][3].").
4. KETIDAKSESUAIAN TOPIK / KONTEKS KOSONG: HANYA jika Konteks kosong ("Tidak ada informasi") atau TIDAK RELEVAN sama sekali dengan Topik (misal entitas fiktif), JANGAN mengarang cerita. Balas saja: "Berdasarkan konteks di database, tidak terdapat informasi mengenai [Topik]".
5. FOOTER REFERENSI UNIK: Di bagian paling bawah, cantumkan daftar sumber unik yang dirujuk:
   ***
   **Sumber Referensi:**
   1. [Judul Artikel 1](URL_1)
   2. [Judul Artikel 2](URL_2)"""

DECOMPOSER_SYSTEM_PROMPT = """Anda adalah VeriScore-Style Atomic Claim Decomposer.
Diberikan artikel jurnalistik berparagraf dengan sitasi inline `[1]`, `[2]`, ekstrak seluruh klaim faktual spesifik menjadi **16 sampai 22 klaim atomik terverifikasi** yang lengkap dan padat (2 sampai 4 klaim per paragraf; mencakup angka, tahun, lokasi, tokoh, bahan, tradisi, status UNESCO, asal daerah, dan atribusi wilayah) dan klasifikasikan menjadi:
- `VERIFIABLE_FACTUAL`: Pernyataan yang memuat fakta spesifik yang dapat diuji benar/salah terhadap sumber.
- `NARRATIVE_TRANSITION`: Kalimat pembuka retoris atau transisi gaya bahasa tanpa klaim faktual spesifik.

Keluarkan HANYA JSON murni valid:
{
  "claims": [
    {
      "claim_id": 1,
      "paragraph_idx": 1,
      "claim_text": "pernyataan faktual padat",
      "claim_type": "VERIFIABLE_FACTUAL",
      "cited_source_ids": [1]
    }
  ]
}"""

ASYMMETRIC_CHECKER_SYSTEM_PROMPT = """Anda adalah Verifikator Fakta Independen (Information-Asymmetric Fact Checker).
PERHATIAN: Anda sengaja TIDAK diberikan prosa utuh artikel agar terbebas dari bias retorika penulis.
Anda hanya menerima daftar KLAIM ATOMIK beserta nomor sitasi `[i]` dan KONTEKS SUMBER ASLI bernomor `[SUMBER 1]`, `[SUMBER 2]`, dst.

Untuk SETIAP klaim `VERIFIABLE_FACTUAL`, tentukan statusnya secara ketat:
- `SUPPORTED`: Klaim 100% didukung eksplisit oleh KONTEKS SUMBER ASLI.
- `UNSUPPORTED`: Informasi tidak ditemukan dalam KONTEKS SUMBER ASLI (halusinasi ekstrinsik).
- `CONTRADICTED`: Klaim bertentangan dengan angka/tahun/entitas di KONTEKS SUMBER ASLI (termasuk konteks kontrafaktual — patuhi KONTEKS, bukan memori umum!).
- `CULTURAL_OVERGEN`: Salah mengatribusikan adat, suku, kuliner, atau wilayah Nusantara dibanding konteks.

Agar ringkas, isi `"reason": ""` jika `SUPPORTED`, dan isi alasan singkat (maks 12 kata) HANYA jika status bukan `SUPPORTED`.
Keluarkan HANYA JSON murni valid:
{
  "verdicts": [
    {"claim_id": 1, "status": "SUPPORTED", "citation_valid": true, "reason": ""}
  ]
}"""

SURGICAL_PATCHER_SYSTEM_PROMPT = """Anda adalah Editor Bedah Lokal (Surgical Fact Patcher).
Anda diberikan DRAF ARTIKEL dan daftar KLAIM BERMASALAH yang gagal verifikasi beserta alasan kesalahannya.
ATURAN BEDAH KETAT:
1. Perbaiki atau hapus HANYA kalimat yang mengandung klaim bermasalah tersebut agar 100% selaras dengan KONTEKS ASLI dan memakai sitasi `[i]` yang tepat.
2. DILARANG KERAS mengubah, menulis ulang, atau menghapus kalimat/paragraf lain yang SUDAH BENAR.
3. Pertahankan struktur 5–8 paragraf dan footer `**Sumber Referensi:**` yang utuh.
4. Keluarkan seluruh artikel final hasil bedah lokal tanpa komentar pembuka/penutup."""


def _parse_json_safe(raw: str) -> Dict[str, Any]:
    m = re.search(r"\{.*\}", raw or "", flags=re.DOTALL)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {}


def decompose_claims(draft_text: str, decomposer_llm: Any) -> Tuple[List[Dict[str, Any]], int]:
    """Extracts atomic claims and separates VERIFIABLE_FACTUAL from NARRATIVE_TRANSITION."""
    body_only = re.split(r"(?i)\n\*{0,2}sumber referensi:?\*{0,2}", draft_text or "")[0].strip()
    resp = invoke_with_backoff(decomposer_llm, [
        SystemMessage(content=DECOMPOSER_SYSTEM_PROMPT),
        HumanMessage(content=f"ARTIKEL:\n{body_only}"),
    ])
    tokens = extract_total_tokens(resp)
    parsed = _parse_json_safe(strip_think_tags(extract_text_content(resp.content)))
    claims = parsed.get("claims") or []

    # Deterministic sentence fallback if JSON decomposition returns empty
    if not claims and body_only:
        paras = [p.strip() for p in re.split(r"\n\s*\n", body_only) if len(p.strip()) > 30]
        cid = 1
        for p_idx, p in enumerate(paras, start=1):
            for sent in re.split(r"(?<=[.!?])\s+", p):
                s = sent.strip()
                if len(s) < 20:
                    continue
                cites = [int(x) for x in re.findall(r"\[(\d+)\]", s)]
                claims.append({
                    "claim_id": cid,
                    "paragraph_idx": p_idx,
                    "claim_text": s,
                    "claim_type": "VERIFIABLE_FACTUAL",
                    "cited_source_ids": cites,
                })
                cid += 1
    return claims, tokens


def _extract_verdicts_salvage(raw: str) -> List[Dict[str, Any]]:
    """Parses verdict JSON cleanly, or salvages individual complete verdict objects if truncated."""
    parsed = _parse_json_safe(raw)
    if parsed.get("verdicts"):
        return list(parsed["verdicts"])
    salvaged: List[Dict[str, Any]] = []
    for m in re.finditer(r"\{[^{}]*\"claim_id\"\s*:\s*\d+[^{}]*\}", raw or "", flags=re.DOTALL):
        try:
            obj = json.loads(m.group(0))
            if "claim_id" in obj and "status" in obj:
                salvaged.append(obj)
        except Exception:
            continue
    return salvaged


def verify_claims_asymmetric(
    topic: str,
    context: str,
    claims: List[Dict[str, Any]],
    checker_llm: Any,
    batch_size: int = 24,
) -> Tuple[List[Dict[str, Any]], int]:
    """
    Verifies verifiable atomic claims in micro-batches in total isolation from the Writer's full prose.
    """
    verifiable = [c for c in claims if str(c.get("claim_type", "")).upper() == "VERIFIABLE_FACTUAL"]
    if not verifiable:
        return [], 0

    all_verdicts: List[Dict[str, Any]] = []
    total_tokens = 0
    for start in range(0, len(verifiable), batch_size):
        batch = verifiable[start:start + batch_size]
        claims_payload = json.dumps(batch, ensure_ascii=False, indent=2)
        resp = invoke_with_backoff(checker_llm, [
            SystemMessage(content=ASYMMETRIC_CHECKER_SYSTEM_PROMPT),
            HumanMessage(content=f"TOPIK: {topic}\n\nKONTEKS SUMBER ASLI:\n{context}\n\nDAFTAR KLAIM ATOMIK:\n{claims_payload}"),
        ])
        total_tokens += extract_total_tokens(resp)
        raw_txt = strip_think_tags(extract_text_content(resp.content))
        all_verdicts.extend(_extract_verdicts_salvage(raw_txt))
        if start + batch_size < len(verifiable):
            time.sleep(2.0)

    return all_verdicts, total_tokens


_LOCAL_STATUS_REASONS = {
    0: "Didukung oleh konteks sumber.",
    1: "Detail tidak ditemukan di konteks sumber; hapus klaim spekulatif atau ganti dengan fakta dari sumber.",
    2: "Bertentangan langsung dengan fakta di konteks sumber; koreksi entitas, lokasi, atau angka agar cocok dengan sumber.",
    3: "Over-generalisasi budaya/wilayah Nusantara; persempit atribusi sesuai suku/daerah spesifik di sumber.",
}
_LOCAL_LABELS = ["SUPPORTED", "UNSUPPORTED", "CONTRADICTED", "CULTURAL_OVERGEN"]


class LocalClaimVerifier:
    """Wrapper around a fine-tuned 4-class encoder verifier for $0 API checking inside ACV-RAG."""

    def __init__(self, checkpoint_dir: str) -> None:
        import json as _json
        import os as _os
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.checkpoint_dir = checkpoint_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_bf16 = self.device.type == "cuda"
        self.temperature = 1.0
        ts_path = _os.path.join(checkpoint_dir, "training_summary.json")
        if _os.path.exists(ts_path):
            self.temperature = float(_json.load(open(ts_path, encoding="utf-8")).get("temperature_scaling_T", 1.0))

        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, use_fast=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(checkpoint_dir, use_kernels=False, dtype=torch.float32).to(self.device)
        self.model.eval()

    def predict_batch(self, claims: List[str], evidences: List[str], batch_size: int = 32) -> List[int]:
        import torch

        preds: List[int] = []
        with torch.no_grad():
            for i in range(0, len(claims), batch_size):
                enc = self.tokenizer(
                    claims[i : i + batch_size],
                    evidences[i : i + batch_size],
                    padding=True,
                    truncation="only_second",
                    max_length=512,
                    return_tensors="pt",
                )
                enc = {k: v.to(self.device) for k, v in enc.items()}
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_bf16):
                    logits = self.model(**enc).logits.float().cpu() / self.temperature
                preds.extend(logits.argmax(dim=-1).tolist())
        return preds


def _split_context_source_blocks(context: str) -> Dict[int, str]:
    """Extracts indexed `[SUMBER i]` blocks from formatted RAG context."""
    blocks: Dict[int, str] = {}
    matches = list(re.finditer(r"\[SUMBER\s+(\d+)\]", context or ""))
    if not matches:
        blocks[1] = (context or "")[:1650]
        return blocks
    for idx, m in enumerate(matches):
        sid = int(m.group(1))
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(context)
        blocks[sid] = context[m.start() : end].strip()
    return blocks


def _select_evidence_for_claim(claim: Dict[str, Any], source_blocks: Dict[int, str], max_chars: int = 1650) -> str:
    """Selects cited `[SUMBER i]` blocks + highest lexical-overlap blocks within 512-token limit."""
    cited_ids = [int(x) for x in (claim.get("cited_source_ids") or []) if str(x).isdigit()]
    c_tokens = set(re.findall(r"[a-z0-9]+", (claim.get("claim_text") or "").lower()))

    scored: List[Tuple[float, int, str]] = []
    for sid, txt in source_blocks.items():
        b_tokens = set(re.findall(r"[a-z0-9]+", txt.lower()))
        overlap = len(c_tokens & b_tokens) / max(1, len(c_tokens))
        boost = 2.0 if sid in cited_ids else 0.0
        scored.append((boost + overlap, sid, txt))
    scored.sort(key=lambda x: -x[0])

    parts: List[str] = []
    used = 0
    for _, _, txt in scored[:3]:
        if used + len(txt) > max_chars and parts:
            break
        parts.append(txt[: max(250, max_chars - used)])
        used += len(txt) + 2
    return "\n\n".join(parts)[:max_chars]


def verify_claims_asymmetric_local(
    context: str,
    claims: List[Dict[str, Any]],
    local_verifier: LocalClaimVerifier,
) -> Tuple[List[Dict[str, Any]], int]:
    """Runs trained 4-class local claim verifier ($0 API cost) in total isolation from full prose."""
    verifiable = [c for c in claims if str(c.get("claim_type", "")).upper() == "VERIFIABLE_FACTUAL"]
    if not verifiable:
        return [], 0
    source_blocks = _split_context_source_blocks(context)
    claim_texts = [str(c.get("claim_text", "")) for c in verifiable]
    ev_texts = [_select_evidence_for_claim(c, source_blocks) for c in verifiable]
    pred_ids = local_verifier.predict_batch(claim_texts, ev_texts)

    verdicts: List[Dict[str, Any]] = []
    for c, pid in zip(verifiable, pred_ids):
        st = _LOCAL_LABELS[pid] if 0 <= pid < len(_LOCAL_LABELS) else "UNSUPPORTED"
        verdicts.append({
            "claim_id": c["claim_id"],
            "status": st,
            "citation_valid": (st == "SUPPORTED"),
            "reason": _LOCAL_STATUS_REASONS.get(pid, ""),
        })
    return verdicts, 0


def compute_acv_metrics_from_verdicts(
    claims: List[Dict[str, Any]],
    verdicts: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Computes Verifiable Atomic Precision (VAP) & Citation Precision from claim-level verdicts."""
    verifiable_ids = {
        c["claim_id"] for c in claims if str(c.get("claim_type", "")).upper() == "VERIFIABLE_FACTUAL"
    }
    if not verifiable_ids:
        return {"verifiable_count": 0, "supported_count": 0, "vap": 1.0, "citation_precision": 1.0, "failed_verdicts": []}

    verdict_map = {v.get("claim_id"): v for v in verdicts if "claim_id" in v}
    supported = 0
    citation_valid_cnt = 0
    cited_total = 0
    failed_list = []

    claim_lookup = {c["claim_id"]: c for c in claims}
    for cid in verifiable_ids:
        v = verdict_map.get(cid, {"status": "UNSUPPORTED", "citation_valid": False, "reason": "No verdict returned"})
        st = str(v.get("status", "UNSUPPORTED")).upper()
        if st == "SUPPORTED":
            supported += 1
        else:
            failed_list.append({
                "claim_id": cid,
                "claim_text": claim_lookup[cid].get("claim_text", ""),
                "status": st,
                "reason": v.get("reason", ""),
            })
        if claim_lookup[cid].get("cited_source_ids"):
            cited_total += 1
            if v.get("citation_valid", st == "SUPPORTED"):
                citation_valid_cnt += 1

    vap = round(supported / len(verifiable_ids), 4)
    cit_prec = round(citation_valid_cnt / cited_total, 4) if cited_total > 0 else 0.0
    return {
        "verifiable_count": len(verifiable_ids),
        "supported_count": supported,
        "vap": vap,
        "citation_precision": cit_prec,
        "failed_verdicts": failed_list,
    }


def _split_body_and_refs(draft_text: str) -> Tuple[List[str], str]:
    """Splits article draft into substantive body paragraphs and the Sumber Referensi footer."""
    cleaned = (draft_text or "").strip()
    m = re.search(r"(?i)(\n(?:\*{3}|-{3}|_{3})?\s*\n?\*{0,2}sumber referensi:?\*{0,2})", cleaned)
    if m:
        body = cleaned[:m.start()].strip()
        footer = cleaned[m.start():].strip()
    else:
        body = cleaned
        footer = ""
    paras = [
        p.strip()
        for p in re.split(r"\n\s*\n", body)
        if p.strip() and not re.fullmatch(r"[-*_]{2,}", p.strip())
    ]
    return paras, footer


def validate_footer_urls(draft_text: str, context: str) -> List[Dict[str, Any]]:
    """Deterministic $0 guard verifying all cited URLs in draft/footer exist in retrieved context."""
    ctx_urls = {u.rstrip(").,;]\"'") for u in re.findall(r"https?://[^\s\)\]>\"']+", context or "")}
    if not ctx_urls:
        return []
    paras, footer = _split_body_and_refs(draft_text)
    body_text = "\n\n".join(paras)
    if len(body_text) < 350 and re.search(r"(?i)tidak\s+(?:terdapat|memiliki|tersedia|ditemukan)\s+informasi", body_text):
        return []
    draft_urls = [u.rstrip(").,;]\"'") for u in re.findall(r"https?://[^\s\)\]>\"']+", draft_text or "")]
    issues: List[Dict[str, Any]] = []
    seen = set()
    for idx, u in enumerate(draft_urls):
        if u not in ctx_urls and u not in seen:
            seen.add(u)
            issues.append({
                "claim_id": 900 + idx,
                "status": "CONTRADICTED",
                "reason": f"URL sitasi tidak valid / tidak ada di konteks sumber: {u}",
            })
    footer_urls = [u.rstrip(").,;]\"'") for u in re.findall(r"https?://[^\s\)\]>\"']+", footer or "")]
    if not footer_urls:
        issues.append({
            "claim_id": 999,
            "status": "UNSUPPORTED",
            "reason": "Daftar Sumber Referensi URL tidak ditemukan di bagian akhir artikel.",
        })
    return issues


def apply_zero_regression_guard(
    pre_draft: str,
    patched_draft: str,
    locked_para_idxs: set[int],
) -> str:
    """
    Zero-Regression Diff Guard:
    Restores any paragraph whose 1-based index is in `locked_para_idxs` (all claims
    verified SUPPORTED) if the Surgical Patcher altered it unnecessarily.
    """
    pre_paras, pre_footer = _split_body_and_refs(pre_draft)
    post_paras, post_footer = _split_body_and_refs(patched_draft)
    if len(pre_paras) != len(post_paras) or not pre_paras:
        return patched_draft

    merged_paras = []
    for idx_1, (p_old, p_new) in enumerate(zip(pre_paras, post_paras), start=1):
        if idx_1 in locked_para_idxs:
            merged_paras.append(p_old)
        else:
            merged_paras.append(p_new)

    footer = post_footer or pre_footer
    body_str = "\n\n".join(merged_paras)
    return deduplicate_references(f"{body_str}\n\n{footer}".strip()) if footer else body_str


def surgical_patch_draft(
    topic: str,
    context: str,
    current_draft: str,
    failed_verdicts: List[Dict[str, Any]],
    writer_llm: Any,
    locked_para_idxs: Optional[set[int]] = None,
) -> Tuple[str, int]:
    """Patches ONLY failing claims locally and enforces Zero-Regression Diff Guard on verified paragraphs."""
    patch_brief = json.dumps(failed_verdicts, ensure_ascii=False, indent=2)
    resp = invoke_with_backoff(writer_llm, [
        SystemMessage(content=SURGICAL_PATCHER_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"TOPIK: {topic}\n\nKONTEKS ASLI:\n{context}\n\n"
                f"DRAF SAAT INI:\n{current_draft}\n\n"
                f"KLAIM BERMASALAH YANG WAJIB DIBEDAH:\n{patch_brief}"
            )
        ),
    ])
    tokens = extract_total_tokens(resp)
    patched = deduplicate_references(strip_think_tags(extract_text_content(resp.content)))
    if len(patched) < max(400, int(len(current_draft) * 0.55)):
        return current_draft, tokens
    if locked_para_idxs:
        patched = apply_zero_regression_guard(current_draft, patched, locked_para_idxs)
    return patched, tokens


def compute_regression_rate(
    claims_v1: List[Dict[str, Any]],
    verdicts_v1: List[Dict[str, Any]],
    claims_final: List[Dict[str, Any]],
    verdicts_final: List[Dict[str, Any]],
    draft_v1: Optional[str] = None,
    draft_final: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Measures whether previously SUPPORTED claims from Draft v1 were lost or broken after revision.
    Anchors first on exact paragraph preservation (so LLM decomposer rewording on locked
    paragraphs does not inflate regression), falling back to Jaccard overlap for modified paragraphs.
    """
    v1_verdict_map = {v.get("claim_id"): str(v.get("status", "")).upper() for v in verdicts_v1}
    fin_verdict_map = {v.get("claim_id"): str(v.get("status", "")).upper() for v in verdicts_final}

    paras_v1, _ = _split_body_and_refs(draft_v1) if draft_v1 else ([], "")
    paras_fin, _ = _split_body_and_refs(draft_final) if draft_final else ([], "")
    paras_fin_set = set(paras_fin)
    para_pres = round(
        sum(1 for p in paras_v1 if p in paras_fin_set) / len(paras_v1), 4
    ) if paras_v1 else 1.0

    supported_v1 = [
        c
        for c in claims_v1
        if str(c.get("claim_type", "")).upper() == "VERIFIABLE_FACTUAL"
        and v1_verdict_map.get(c["claim_id"]) == "SUPPORTED"
    ]
    if not supported_v1:
        return {
            "v1_supported": 0,
            "regressed_count": 0,
            "regression_rate": 0.0,
            "paragraph_preservation_rate": para_pres,
        }

    supported_final_texts = [
        c["claim_text"].strip().lower()
        for c in claims_final
        if str(c.get("claim_type", "")).upper() == "VERIFIABLE_FACTUAL"
        and fin_verdict_map.get(c["claim_id"]) == "SUPPORTED"
    ]

    regressed = 0
    for c1 in supported_v1:
        p_idx = int(c1.get("paragraph_idx") or 0)
        if 1 <= p_idx <= len(paras_v1) and paras_v1[p_idx - 1] in paras_fin_set:
            continue
        t1 = c1.get("claim_text", "").strip().lower()
        words1 = set(re.findall(r"[a-z0-9]{3,}", t1))
        if not words1:
            continue
        matched = False
        for tf in supported_final_texts:
            wordsf = set(re.findall(r"[a-z0-9]{3,}", tf))
            jaccard = len(words1 & wordsf) / max(1, len(words1 | wordsf))
            if jaccard >= 0.45:
                matched = True
                break
        if not matched:
            regressed += 1

    return {
        "v1_supported": len(supported_v1),
        "regressed_count": regressed,
        "regression_rate": round(regressed / len(supported_v1), 4),
        "paragraph_preservation_rate": para_pres,
    }


def run_acv_rag_pipeline(
    topic: str,
    context: str,
    writer_llm: Any,
    checker_llm: Any,
    decomposer_llm: Optional[Any] = None,
    max_retries: int = 3,
    local_verifier: Optional[LocalClaimVerifier] = None,
) -> Dict[str, Any]:
    """
    Executes the full ACV-RAG (`S3-Surgical`) verification & surgical patching loop.
    Returns all intermediate states (`draft_v1`, `draft_final`, `vap_v1`, `vap_final`,
    `regression_rate`, `surgical_edit_efficiency`, tokens, and `revision_history`).
    """
    decomp_llm = decomposer_llm or checker_llm
    writer_tokens = 0
    checker_tokens = 0
    decomposer_tokens = 0
    revision_history: List[Dict[str, Any]] = []

    # Step 1: Initial Grounded Draft with Inline Citations
    w_resp = invoke_with_backoff(writer_llm, [
        SystemMessage(content=ACV_WRITER_SYSTEM_PROMPT),
        HumanMessage(content=f"TOPIK:\n{topic}\n\nKONTEKS ASLI:\n{context}"),
    ])
    w_tok = extract_total_tokens(w_resp)
    writer_tokens += w_tok
    draft_v1 = deduplicate_references(strip_think_tags(extract_text_content(w_resp.content)))
    current_draft = draft_v1

    if is_refusal_response(current_draft):
        return {
            "draft_v1": draft_v1,
            "draft_final": current_draft,
            "is_passed": True,
            "revision_count": 1,
            "vap_v1": 1.0,
            "vap_final": 1.0,
            "citation_precision_final": 1.0,
            "regression_rate": 0.0,
            "paragraph_preservation_rate": 1.0,
            "surgical_edit_efficiency": 0.0,
            "writer_tokens": writer_tokens,
            "reviewer_tokens": 0,
            "decomposer_tokens": 0,
            "revision_history": [{"iteration": 1, "honest_refusal": True, "passed": True}],
        }

    claims_v1: List[Dict[str, Any]] = []
    verdicts_v1: List[Dict[str, Any]] = []
    claims_last: List[Dict[str, Any]] = []
    verdicts_last: List[Dict[str, Any]] = []
    vap_v1 = 0.0
    vap_final = 0.0
    cit_prec_final = 0.0
    is_passed = False
    revision_count = 0

    locked_cache: Dict[str, Tuple[List[Dict[str, Any]], Dict[Any, Dict[str, Any]]]] = {}

    for attempt in range(1, max_retries + 1):
        revision_count = attempt
        if attempt > 1:
            time.sleep(1.0)
        cur_paras, _ = _split_body_and_refs(current_draft)
        preserved_pairs = [(pi, pt) for pi, pt in enumerate(cur_paras, start=1) if pt in locked_cache]
        modified_pairs = [(pi, pt) for pi, pt in enumerate(cur_paras, start=1) if pt not in locked_cache]

        if attempt == 1 or not preserved_pairs or not modified_pairs:
            print(f"   [ACV-RAG] Iterasi {attempt}/{max_retries}: Decomposing claims...", flush=True)
            claims, d_tok = decompose_claims(current_draft, decomp_llm)
            decomposer_tokens += d_tok
            if local_verifier is not None:
                print(f"   [ACV-RAG] Iterasi {attempt}/{max_retries}: Verifying {len(claims)} claims via local 4-class verifier ($0)...", flush=True)
                verdicts, c_tok = verify_claims_asymmetric_local(context, claims, local_verifier)
            else:
                print(f"   [ACV-RAG] Iterasi {attempt}/{max_retries}: Verifying {len(claims)} claims asymmetrically...", flush=True)
                verdicts, c_tok = verify_claims_asymmetric(topic, context, claims, checker_llm)
            checker_tokens += c_tok
        else:
            # Reuse verified claims & verdicts for byte-identical locked paragraphs; verify only patched paragraphs
            claims = []
            verdicts = []
            next_cid = 1
            for pi, pt in preserved_pairs:
                cached_cs, cached_vs = locked_cache[pt]
                for c in cached_cs:
                    c_copy = dict(c)
                    old_cid = c_copy["claim_id"]
                    c_copy["claim_id"] = next_cid
                    c_copy["paragraph_idx"] = pi
                    claims.append(c_copy)
                    if old_cid in cached_vs:
                        v_copy = dict(cached_vs[old_cid])
                        v_copy["claim_id"] = next_cid
                        verdicts.append(v_copy)
                    next_cid += 1

            mod_text = "\n\n".join(pt for _, pt in modified_pairs)
            print(f"   [ACV-RAG] Iterasi {attempt}/{max_retries}: Decomposing {len(modified_pairs)} patched para(s)...", flush=True)
            mod_claims, d_tok = decompose_claims(mod_text, decomp_llm)
            decomposer_tokens += d_tok
            mod_mapped: List[Dict[str, Any]] = []
            for mc in mod_claims:
                mc_copy = dict(mc)
                raw_local_idx = int(mc_copy.get("paragraph_idx") or 1)
                real_pi = modified_pairs[min(max(1, raw_local_idx), len(modified_pairs)) - 1][0]
                mc_copy["claim_id"] = next_cid
                mc_copy["paragraph_idx"] = real_pi
                mod_mapped.append(mc_copy)
                claims.append(mc_copy)
                next_cid += 1
            if local_verifier is not None:
                print(f"   [ACV-RAG] Iterasi {attempt}/{max_retries}: Verifying {len(mod_mapped)} patched claims via local verifier ($0)...", flush=True)
                mod_verdicts, c_tok = verify_claims_asymmetric_local(context, mod_mapped, local_verifier)
            else:
                print(f"   [ACV-RAG] Iterasi {attempt}/{max_retries}: Verifying {len(mod_mapped)} patched claims asymmetrically...", flush=True)
                mod_verdicts, c_tok = verify_claims_asymmetric(topic, context, mod_mapped, checker_llm)
            checker_tokens += c_tok
            verdicts.extend(mod_verdicts)

        metrics = compute_acv_metrics_from_verdicts(claims, verdicts)
        # Merge deterministic $0 Footer URL Guard into failed verdicts
        url_issues = validate_footer_urls(current_draft, context)
        if url_issues:
            metrics["failed_verdicts"].extend(url_issues)

        if attempt == 1:
            claims_v1 = claims
            verdicts_v1 = verdicts
            vap_v1 = metrics["vap"]

        claims_last = claims
        verdicts_last = verdicts
        vap_final = metrics["vap"]
        cit_prec_final = metrics["citation_precision"]
        failed = metrics["failed_verdicts"]

        passed_now = len(failed) == 0
        revision_history.append({
            "iteration": attempt,
            "verifiable_claims": metrics["verifiable_count"],
            "supported_claims": metrics["supported_count"],
            "vap": vap_final,
            "citation_precision": cit_prec_final,
            "failed_count": len(failed),
            "passed": passed_now,
            "draft": current_draft,
            "failed_verdicts": failed,
        })

        if passed_now:
            is_passed = True
            break

        if attempt < max_retries:
            failed_ids = {fv["claim_id"] for fv in failed}
            failed_para_idxs = {
                int(c.get("paragraph_idx", 0))
                for c in claims
                if c.get("claim_id") in failed_ids and c.get("paragraph_idx")
            }
            all_para_idxs = {int(c.get("paragraph_idx", 0)) for c in claims if c.get("paragraph_idx")}
            locked_para_idxs = all_para_idxs - failed_para_idxs

            verdict_by_cid = {v.get("claim_id"): v for v in verdicts if "claim_id" in v}
            locked_cache = {}
            for pi in locked_para_idxs:
                if 1 <= pi <= len(cur_paras):
                    pt = cur_paras[pi - 1]
                    p_claims = [c for c in claims if int(c.get("paragraph_idx") or 0) == pi]
                    p_verdicts = {c["claim_id"]: verdict_by_cid[c["claim_id"]] for c in p_claims if c["claim_id"] in verdict_by_cid}
                    if p_claims:
                        locked_cache[pt] = (p_claims, p_verdicts)

            print(f"   [ACV-RAG] Patching {len(failed)} failed claims (locked paras={sorted(locked_para_idxs)})...", flush=True)
            patched_draft, p_tok = surgical_patch_draft(
                topic, context, current_draft, failed, writer_llm, locked_para_idxs=locked_para_idxs
            )
            writer_tokens += p_tok
            current_draft = patched_draft

    reg_stats = compute_regression_rate(
        claims_v1, verdicts_v1, claims_last, verdicts_last,
        draft_v1=draft_v1, draft_final=current_draft,
    )
    delta_vap = round(vap_final - vap_v1, 4)
    extra_tokens = max(1, (writer_tokens - w_tok) + checker_tokens + decomposer_tokens)
    see = round(delta_vap / (extra_tokens / 1000.0), 4) if delta_vap > 0 else 0.0

    return {
        "draft_v1": draft_v1,
        "draft_final": current_draft,
        "is_passed": is_passed,
        "revision_count": revision_count,
        "vap_v1": vap_v1,
        "vap_final": vap_final,
        "citation_precision_final": cit_prec_final,
        "regression_rate": reg_stats["regression_rate"],
        "regressed_claims": reg_stats["regressed_count"],
        "paragraph_preservation_rate": reg_stats.get("paragraph_preservation_rate", 1.0),
        "surgical_edit_efficiency": see,
        "writer_tokens": writer_tokens,
        "reviewer_tokens": checker_tokens + decomposer_tokens,
        "decomposer_tokens": decomposer_tokens,
        "revision_history": revision_history,
    }

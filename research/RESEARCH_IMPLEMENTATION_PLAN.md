# Research Implementation Plan — Paper 1 (Target: Beyond SINTA 1 / Scopus Q1)

> **Status Dokumen:** `FASE 1–4 SELESAI (GATE 1–4 LULUS) — SIAP BIMBINGAN DOSPEM & FASE 5 HUMAN EVAL`  
> **Branch Aktif:** `research` (**0% menyentuh branch `main` dan sistem otomasi magang Travelista.id**)  
> **Aturan Perubahan (*Change Control*):** Setiap perubahan keputusan, ruang lingkup, model, dataset, atau jadwal **WAJIB** memperbarui dokumen ini terlebih dahulu dan mencatat alasan serta dampaknya di [`research/logs.md`](./logs.md).

---

## 1. Keputusan Strategis yang Sudah Dikunci (*Locked Decisions*)

| Aspek | Keputusan Final | Alasan Ilmiah & Praktis |
| :--- | :--- | :--- |
| **Strategi Publikasi** | **2 Paper Terpisah** (masing-masing tajam & mendalam) | **Paper 1:** Fokus *Textual Long-Form RAG* (`ACV-RAG` + `NusantaraFact-250` + MAST Field Study).<br>**Paper 2:** Fokus *Multimodal Cultural & Visual Grounding* (`Image Hunter` + `Vision Reviewer`). Mencegah fokus melebar sekaligus menghasilkan 2 publikasi bereputasi. |
| **Jalur Novelty Paper 1** | **Sweet Spot Q1+** (`ACV-RAG` + `NusantaraFact-250` + MAST Longitudinal Study) | Mengatasi kelemahan SOTA 2024–2026: *self-preference bias* (Panickssery et al., NeurIPS 2024; Wataoka et al., 2025), *confirmation bias* prosa utuh (*MARCH*, 2025/2026), *rewrite regression & token bloat* (*MAST*, Cemri et al., 2025), dan kontaminasi data Wikipedia. |
| **Skala Benchmark** | **$N = 250$ Topik Terstratifikasi** (`NusantaraFact-250`, 5 strata) dengan **Desain *Two-Tier*** | Menyamai skala benchmark top-tier (*DeepMind SAFE / LongFact* = 250) sambil tetap realistis secara kuota API dan waktu eksekusi. |
| **Strategi Biaya & API** | **Free-First Generation + Saldo OpenAI Eksisting (US\$5,00) via Batch API (Diskon 50%) + Local NLI (\$0)** | Tidak perlu top-up tambahan di awal. `gpt-6-luna` Batch API (\$0,05/1M in, \$0,25/1M out) menghabiskan < \$1,50 untuk seluruh 250 topik, menyisakan saldo untuk kalibrasi model frontier. OpenRouter tidak di-top-up dulu agar tidak tercampur dengan proyek lain. |
| **Evaluasi Manusia** | **2–3 Penilai Independen Kampus (Non-Co-Author)** + **Dosen Pembimbing sebagai *Protocol Validator & Adjudicator*** | Mengatasi ketiadaan redaktur Travelista sambil tetap memenuhi etika Q1 (bebas *author bias*, valid dihitung **Cohen's $\kappa$ / Fleiss' $\kappa$**). Tugas dibuat ringan (~1,5 jam/orang via *claim-level micro-annotation*). |
| **Target Timeline** | **6–7 Minggu (Quality-First)** | 1 bulan terlalu ketat untuk 250 topik di *free tier* + anotasi manusia + revisi Dospem. 6–7 minggu menjaga kualitas Q1 tanpa kompromi. |

---

## 2. Aturan Anti-Drift & Isolasi Produksi (*Non-Negotiable Guardrails*)

1. **Zero-Touch Production Rule:** Dilarang memodifikasi `main`, `src/automation/`, `run_daily_job.py`, `app.py`, `.github/workflows/daily_editorial.yml`, `src/agents/`, `src/retriever/`, `src/utils/`, `experiment_metrics.csv`, atau menulis baris baru ke tabel Supabase `daily_auto_articles`.
2. **No Feature Creep:** Dilarang menambah fitur produk/UI/SEO/CMS pada branch `research`. Setiap modul di `src/evaluation/` hanya melayani eksperimen ilmiah Paper 1.
3. **Strict Reproducibility:** Pada semua eksperimen terkontrol, *silent cross-provider failover* (`ResilientChatModel`) **dinonaktifkan**; model ID, `temperature`, prompt, *random seed*, dan *frozen corpus* dibekukan dan dicatat lengkap.
4. **Budget & Key Isolation:**
   - Buat **OpenAI Project terpisah** khusus penelitian (mis. `Research-ACV-RAG-250`) dengan API Key khusus dan *hard budget limit* **\$4,00** dari saldo \$5,00 yang ada.
   - Jangan memakai API key OpenRouter yang dipakai bersama proyek lain tanpa *per-key credit limit* \$0 untuk proyek lama.
5. **Gate-Controlled Scaling:** Dilarang menjalankan 250 topik penuh sebelum **Pilot Audit ($N=12$)** pada Fase 3 dinyatakan **GO**.

---

## 3. Metode Usulan Paper 1: **ACV-RAG** (*Asymmetric Claim-Verified Corrective RAG with Surgical Patching*)

```mermaid
flowchart TD
    IN["Input Topik (NusantaraFact-250)"] --> S1["Stage 1: Hybrid Corrective Retrieval (BM25 + Dense RRF + Frozen Wiki ID + Context Grader)"]
    S1 --> S2["Stage 2: Grounded Long-Form Writer (5-8 Paragraf + Inline Citations [1][2])"]
    S2 --> S3["Stage 3: VeriScore-Style Claim Decomposer (Pisahkan Klaim Faktual vs Prosa Naratif)"]
    S3 --> S4["Stage 4: Information-Asymmetric Cross-Model Checker (Model B != Model A, temp=0.0, Blind to Full Prose)"]
    S4 --> DEC{"Ada Klaim Gagal?"}
    DEC -- "Tidak (Semua SUPPORTED)" --> OUT["Final Verified Article + Claim-Level Audit JSON"]
    DEC -- "Ya (UNSUPPORTED / CONTRADICTED / CULTURAL_OVERGEN)" --> S5["Stage 5: Localized Surgical Patcher + Zero-Regression Diff Guard"]
    S5 --> S4
```

### Metrik Formal yang Diukur
1. **Verifiable Atomic Precision ($\text{VAP}$):** $\frac{|C_{\text{supported}}|}{|C_{\text{verifiable}}|}$ (hanya menghitung klaim faktual terverifikasi ala *VeriScore*, bukan kalimat transisi naratif).
2. **Inline Citation Precision & Recall:** Proporsi kalimat ber-sitasi `[i]` yang benar-benar di-entail oleh chunk sumber `i`, dan proporsi klaim faktual yang memiliki sitasi tepat.
3. **Correction Efficacy ($\Delta$):** $\text{VAP}(\text{draft\_final}) - \text{VAP}(\text{draft\_v1})$.
4. **Regression Rate ($\text{RR}$):** Persentase klaim yang awalnya `SUPPORTED` di Draf 1 namun rusak/hilang setelah revisi (membandingkan `S3-Prose` *full rewrite* vs `S3-Surgical`).
5. **Surgical Edit Efficiency ($\text{SEE}$):** $\frac{\Delta \text{VAP}}{\Delta \text{Tokens}_{\text{revision}} / 1000}$ (efisiensi perbaikan fakta per 1.000 token tambahan).
6. **Context Adherence Rate ($\text{CAR}$):** Kepatuhan sistem terhadap fakta baru pada subset *Counterfactual Context-Conflict* (membuktikan bebas *pretraining contamination*).
7. **Honest Refusal Accuracy:** Akurasi penolakan jujur pada subset *Adversarial Out-of-Context*.
8. **Retrieval Metrics Terpisah:** `Context Precision@k`, `Context Recall@k`, `MRR`, dan `NDCG@k`.
9. **Reviewer Confusion Matrix:** `TP, FP, TN, FN, Precision, Recall, Specificity, F1` lintas 5 kelas halusinasi (*Numeric Shift, Entity Swap, Fabricated Claim, Citation Tamper, Cultural/Regional Over-generalization*).

---

## 4. Desain Korpus **`NusantaraFact-250`** & *Frozen Corpus Snapshot*

| Strata | $N$ | Cakupan | Fungsi Pengujian |
| :--- | :---: | :--- | :--- |
| **1. Head / Popular Entities** | 100 | 25 per genre (*Wisata, Kuliner, Sejarah/Misteri, Budaya*) | Baseline performa entitas utama Nusantara. |
| **2. Long-Tail Nusantara Entities** | 80 | 20 per genre — situs, hidangan, tradisi daerah berfrekuensi rendah | Uji ketahanan saat memori parametrik LLM lemah (*anti-contamination*). |
| **3. Multi-Entity / Multi-Hop** | 30 | Sintesis komparatif 2–3 entitas Nusantara terkait | Uji sintesis lintas-sumber & *inline citation binding*. |
| **4. Adversarial Out-of-Context** | 20 | Entitas fiktif / anakronistik di luar basis pengetahuan | Uji *Honest Refusal* vs halusinasi paksa. |
| **5. Counterfactual Context-Conflict** | 20 | Konteks dengan 1–2 angka/tahun/entitas dimodifikasi terkontrol | Uji *Context Adherence Rate* (bukti kepatuhan pada RAG vs memori). |
| **TOTAL** | **250** | Seimbang lintas wilayah Indonesia + *Frozen Corpus JSONL* | Kontribusi dataset publik (`CC-BY-SA 4.0`). |

> **Frozen Corpus Protocol:** Dokumen referensi untuk seluruh 250 topik ditarik **sekali** ke berkas lokal terbekukan (`research/frozen_corpus_250.jsonl`) sebelum eksperimen agar setiap arm diuji di atas bukti yang **100% identik dan *reproducible*** tanpa gangguan live scraping.

---

## 5. Matriks Eksperimen *Two-Tier* & Estimasi Biaya Riil

### 5.1 Alokasi Arm Eksperimen
* **Tier 1 — Primary Head-to-Head (Penuh $N = 250$ topik = 1.000 artikel):**
  1. `B1` — Standard Dense RAG (`pgvector` / dense top-$k$ saja, single-pass).
  2. `B2` — Hybrid BM25 + Dense RRF + Cross-Encoder Reranker (`bge-reranker-v2-m3` / lokal, single-pass, non-agentic).
  3. `S3-Prose` — Cross-Model Full-Prose Multi-Agent RAG (arsitektur eksisting, *full rewrite*).
  4. `S3-Surgical` — **Proposed ACV-RAG** (asimetris per klaim + *surgical patching* + *zero-regression guard*).
* **Tier 2 — Deep Ablation, Iso-Budget, & Cross-Model Sensitivity ($N = 80$ topik terstratifikasi = 20 per strata/genre):**
  1. `B0` — Zero-Shot LLM (tanpa RAG).
  2. `B3` — Compute-Matched *Best-of-N* ($N=3$ draf + selector, anggaran token setara `S3-Surgical`).
  3. `S2` — Single-Model Self-Reflection (Writer = Reviewer, mengukur *self-preference bias*).
  4. **Cross-Model Compatibility Matrix ($3 \times 3$ pada $N=40$):** `Gemini Flash` $\times$ `Cohere Command A+` $\times$ `Groq GPT-OSS 120B`.
  5. **Hallucination Injection Test ($200$ kasus):** 100 clean + 100 perturbed lintas 5 kategori halusinasi.

### 5.2 Rencana Anggaran (Target Total Pengeluaran Baru: **\$0** — Memakai Saldo Eksisting US\$5,00)
* **Generasi (`Writer` & `Reviewer`):** **\$0** — menggunakan *Free Tier* Gemini Flash + Groq + Cohere dengan *auto-resume* ter-pacing (40–60 topik/hari).
* **Judge 1 (Independent Frontier LLM via OpenAI Batch API — Diskon 50%):**
  - Model utama evaluasi penuh (~1.240 artikel + ~500 `draft_v1` + 200 injeksi $\approx$ 10M input + 1,5M output token):
    - **`gpt-6-luna` Batch API** (\$0,05/1M in, \$0,25/1M out): estimasi **~\$0,88 – \$1,20**! *(Alternatif: `gpt-4o-mini` Batch = ~\$1,30 – \$1,80)*.
  - Model kalibrasi kelas tinggi pada subset $N=60\text{–}80$ (mis. `gpt-6.1-terra` / `gpt-6.2-sol` / `gpt-4o` Batch): estimasi **~\$1,50 – \$2,50**.
  - **Total estimasi pemakaian OpenAI:** **~\$2,50 – \$3,70** (masih aman di bawah saldo **US\$5,00** yang sudah Anda miliki!).
* **Judge 2 (Non-LLM Entailment Verifier Lokal):** **\$0** — `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` berjalan lokal/Colab.
* **Opsi Cadangan (Hanya Jika Dibutuhkan di Fase 4):** Jika *free tier* generasi terasa terlalu lambat, top-up \$10 di OpenRouter (wajib pisahkan API key dengan *credit limit* \$0 untuk proyek lama agar saldo tidak tersedot!).

---

## 6. Protokol Evaluasi Manusia (*Campus Independent Raters + Dospem Adjudicator*)

* **Penilai Independen (Non-Co-Author):** 2–3 orang dari lingkungan kampus (asisten lab / mahasiswa tingkat akhir Informatika / Jurnalistik / Ilmu Komunikasi / Sastra Indonesia).
* **Peran Dosen Pembimbing:** *Protocol Validator* (memvalidasi rubrik & 10 sampel kalibrasi awal) + *Adjudicator* (memutus *tie-break* pada klaim yang tidak disepakati penilai independen).
* **Desain Beban Kerja Ringan (~90 menit/penilai):**
  1. **Task A — Claim-Level Grounding (240 klaim terstratifikasi):** 1 klaim vs 1 paragraf bukti $\rightarrow$ pilih `SUPPORTED` / `UNSUPPORTED` / `CONTRADICTED` / `CULTURAL_OVERGEN` (~40 menit). Output: **Cohen's $\kappa$ / Fleiss' $\kappa$** + kalibrasi akurasi *Dual-Judge* (F1 & Spearman $\rho$ terhadap *Human Gold Standard*).
  2. **Task B — Blind Article Comparison (24 pasang `B1`/`S3-Prose` vs `S3-Surgical`):** Penilaian skala Likert 1–5 untuk *Factual Trust*, *Indonesian Fluency*, *Citation Quality*, dan *Publishability* (~45 menit).

---

## 7. Jadwal Pelaksanaan 6–7 Minggu (*Quality-First Roadmap*) & *Go/No-Go Gates*

| Fase | Rentang Waktu | Aktivitas Utama (Branch `research`) | Output Kunci | *Go / No-Go Quality Gate* |
| :---: | :---: | :--- | :--- | :--- |
| **Fase 0** | **Minggu 1 (Hari 1–3)** | Konsultasi Dospem pakai dokumen ini; kunci RQ, peran *Adjudicator*, & rekrut 2–3 rater kampus; siapkan OpenAI Project cap \$4,00. | Persetujuan Dospem tercatat di `logs.md` | **GATE 0:** Dospem menyetujui desain `ACV-RAG`, `NusantaraFact-250`, dan skema human eval. |
| **Fase 1** | **Minggu 1–2 (Hari 4–8)** | Kurasi 250 topik (5 strata) + bangun *Frozen Corpus Snapshot* (`frozen_corpus_250.jsonl`) + 40 *gold retrieval labels* + 20 *counterfactual contexts*. | `benchmark_250.json`, `frozen_corpus_250.jsonl` | **GATE 1:** 100% topik *in-domain* punya $\ge 2$ sumber valid di frozen corpus; 0 duplikat; strata seimbang. |
| **Fase 2** | **Minggu 2 (Hari 9–14)** | Coding terisolasi di `src/evaluation/`: `B2` (BM25+Dense+Reranker), `B3` (Best-of-N), `surgical_verifier.py` (`ACV-RAG`), OpenAI Batch API runner, NLI lokal `mDeBERTa`, + kelas halusinasi ke-5. | Kode evaluasi + *unit tests* lulus | **GATE 2:** `git diff main` pada folder produksi = **0 baris**; semua tes offline lulus 100%. |
| **Fase 3** | **Minggu 3 (Hari 15–17)** | **PILOT RUN ($N=12$ topik lintas semua strata & arm)** + Batch Judge uji coba + audit manual output, parsing JSON, *regression rate*, dan biaya token riil. | `research/results/pilot_audit.md` | **GATE 3 (KRITIS):** Error parsing $< 2\%$, 0 failover siluman, proyeksi biaya 250 topik $< \$4{,}00$. |
| **Fase 4** | **Minggu 3–5 (Hari 18–31)** | Eksekusi penuh **Tier 1 ($N=250$)** + **Tier 2 ($N=80$)** + **Cross-Model $3\times3$ ($N=40$)** + **Hallucination Injection ($200$ kasus)** dengan *auto-resume* terjadwal + *Dual-Judge* (`OpenAI Batch` + `mDeBERTa`). | `evaluated_metrics_250.csv`, `injection_cm.json` | **GATE 4:** Kelengkapan data $\ge 98\%$; seluruh skor `v1` vs `final` terekam lengkap. |
| **Fase 5** | **Minggu 5–6 (Hari 32–38)** | Jalankan **Human Micro-Annotation** (240 klaim + 24 pasang) $\rightarrow$ hitung $\kappa$ & kalibrasi Judge $\rightarrow$ jalankan uji statistik (*Friedman, Wilcoxon + Holm-Bonferroni, Cliff's $\delta$, Bootstrap CI*) + **MAST Failure Taxonomy** ($N=60$ produksi + eksperimen) + 5 figur 300 DPI. | `statistical_report.json`, `human_irr.json`, `figures/` | **GATE 5:** Human IRR $\kappa \ge 0{,}65$; uji statistik signifikan & terverifikasi dari CSV. |
| **Fase 6** | **Minggu 6–7 (Hari 39–49)** | Penulisan naskah penuh IMRaD (sesuai template jurnal target), *internal review* & revisi Dospem, rilis *Open Science Package* (`NusantaraFact-250` + kode reproduksibilitas), dan *submission*. | Manuskrip siap *submit* + rilis Zenodo/GitHub | **GATE 6:** 100% angka di teks/tabel cocok dengan CSV; *self-check* anti-rejection Q1 lulus. |

---

## 8. Peta Jalan Paper 2 (Disimpan Terpisah Setelah Paper 1 Selesai)
* **Fokus:** *Multimodal Cultural & Visual Grounding for Indonesian Heritage Digital Media* (`src/automation/image_hunter.py` + `src/automation/vision_reviewer.py`).
* **Rencana Komponen Utama:** Korpus 150–200 pasangan teks–gambar warisan budaya Nusantara berlabel 4 jenis korupsi visual (*AI-slop*, *watermark*, *wrong Indonesian landmark*, *foreign stock*), evaluasi komparatif *CLIP/SigLIP vs Pixel Heuristics vs Multimodal VLM Verifier*, serta analisis biaya–kualitas konversi 16:9 WebP di produksi.
* **Aturan:** Belum dieksekusi sampai Paper 1 mencapai tahap *submitted* agar tidak memecah fokus.

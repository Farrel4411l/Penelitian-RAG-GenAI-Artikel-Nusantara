# ACV-RAG & NusantaraFact-250

**Atomic Claim-Level Asymmetric Cross-Model Verification & Surgical Paragraph Repair pada Artikel Faktual Berbahasa Indonesia**

[![Status](https://img.shields.io/badge/Fase_0--4-Selesai-15803d)]()
[![Benchmark](https://img.shields.io/badge/Dataset-NusantaraFact--250-1d4ed8)]()
[![Human Eval](https://img.shields.io/badge/Human_Eval-Siap_Edar_(0%25_Fabrikasi)-b45309)]()
[![Repo Policy](https://img.shields.io/badge/Isolasi-Zero_Internship_Prod_Code-0f172a)]()


> **Update v3.0 (2 Des 2026 — Pivot Bimbingan Dospem):** Rencana riset baru saja disinkronkan ke **Trainable ACV-RAG & Dataset Latih `NusantaraClaim-16K` (4-Kelas)** untuk *fine-tuning* 4 backbone encoder lokal (`IndoBERT-base/large`, `XLM-R-base`, `mDeBERTa-v3-base`), *Sub-Genre Purity Audit*, dan validasi eksternal ke `IndoNLI`. Lihat [`RESEARCH_IMPLEMENTATION_PLAN.md`](./research/RESEARCH_IMPLEMENTATION_PLAN.md) & [`logs.md`](./research/logs.md) (Entry #06).

Repositori ini berisi **benchmark evaluasi, korpus terbekukan (*frozen corpus*), implementasi algoritma verifikasi (`ACV-RAG`), log eksperimen mentah (`1.600+` run), skrip uji statistik, grafik `300 DPI`, serta UI/UX eksplorer riset interaktif**.  
*(Seluruh kode aplikasi produksi/magang di luar ruang riset—seperti webhook CMS, scheduler, dan `.env`—sengaja tidak disertakan untuk isolasi penuh dan kerahasiaan mitra.)*

---

## Navigasi Cepat untuk Dosen Pembimbing & Penguji

| Dokumen / Fitur | Kegunaan | Lokasi |
| :--- | :--- | :--- |
| **Brief Eksekutif Dospem (Satset)** | Ringkasan hasil inti, tabel statistik, & kesiapan bimbingan | [`research/results/DOSPEM_BRIEF_SATSET.md`](./research/results/DOSPEM_BRIEF_SATSET.md) |
| **Frontend UI/UX Interaktif** | Eksplorasi 6 fase, simulator 6 tahap `ACV-RAG`, bedah kasus nyata, heatmap `3×3`, & galeri 8 grafik | [`research/ui/index.html`](./research/ui/index.html) |
| **Protokol Evaluasi Manusia** | Rubrik `Task A` (240 klaim) & `Task B` (24 pasang blind) + peran Dospem sebagai Adjudicator | [`research/results/HUMAN_EVAL_PROTOCOL_GUIDE.md`](./research/results/HUMAN_EVAL_PROTOCOL_GUIDE.md) |
| **Benchmark `NusantaraFact-250`** | 250 topik terstratifikasi (`Head`, `Long-Tail`, `Multi-Hop`, `Counterfactual`, `Out-of-Context`) | [`research/benchmark_250.json`](./research/benchmark_250.json) |
| **Log Keputusan Riset** | Catatan kronologis iterasi, audit bug pilot, & metodologi | [`research/logs.md`](./research/logs.md) |

---

## Ringkasan Masalah & Kontribusi Utama

### 1. Masalah Empiris di Sistem Produksi Awal (Audit `N=60` Artikel & `B3 Self-RAG`)
- **50,0% (30/60)** artikel produksi memerlukan revisi berulang (`27.441,6` rata-rata token, puncak **`100.356` token**), dengan **`28,33%`** mentok di batas revisi (`rev=3`).
- **10,0% (6/60)** kegagalan *Function-Calling* terjadi (seluruh `6/6` pada `cohere`) namun **tetap lolos gate akhir (`final_check >= 92`, 6/6 Gate Bypass)**.
- Pada evaluasi ablasi, pendekatan revisi holistik satu-prosa menyebabkan **`31,1%` regresi revisi (`S3-Prose`)** dan **`32,5%` regresi (`B3 Self-RAG`, delta `-0.0059`)** — mengedit ulang paragraf yang sudah benar hingga memunculkan kesalahan baru.
- **Dense Embedding Retrieval (`B1`)** gagal pada nama entitas Nusantara (`24,78%` / `57/230` *false refusal* in-domain) yang sempat menyamarkan skor *Faithfulness All* (`0.8196` $\rightarrow$ anjlok ke **`0.7393`** saat *non-refusal* disaring).

### 2. Arsitektur Solusi: **`ACV-RAG` (`S3-Surgical`)**
1. **Hybrid RRF + CrossEncoder Retrieval:** Menggabungkan BM25 leksikal + Dense semantik + Reciprocal Rank Fusion + CrossEncoder (`Precision@10` melonjak **`0.5025` $\rightarrow$ `0.9100`**, `+40.75 pp`; *false refusal* turun **`24.78%` $\rightarrow$ `0.43%`**, `S3-Surgical` `0.87%`).
2. **Atomic Claim Decomposition:** Memecah draf beranotasi `[SUMBER i]` menjadi klaim mikro atomik terpetakan ke indeks paragraf.
3. **Asymmetric Cross-Model Verification:** Model *checker* terpisah mengaudit tiap klaim hanya terhadap kutipan bukti sumber (meningkatkan recall `entity_swap` dari **`65%` $\rightarrow$ `90%`**).
4. **Surgical Paragraph Patching + Zero-Regression Diff Guard:** Hanya paragraf dengan klaim bermasalah yang diedit ulang; paragraf bersih dikunci (`93,87%` preservasi, regresi turun menjadi **`0,93%`**).
5. **Deterministic Footer URL Guard (`$0` Token):** Memvalidasi URL referensi secara deterministik (menutup celah *citation tamper* dari **`50%` $\rightarrow$ `100%` (`18/18`)**).

---

## Ringkasan Hasil Eksperimen Terverifikasi

### A. Retrieval Gold Benchmark (`N=40`, `k=10`, `$0` API)
| Metode Retrieval | Precision@10 | Recall@10 | MRR | NDCG@10 | False Refusal In-Domain |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `B1_Dense` (MiniLM) | `0.5025` | `0.5667` | `0.7750` | `0.5960` | `57/230 (24.78%)` |
| **`B2_Hybrid_Rerank` (BM25 + Dense RRF + CrossEncoder)** | **`0.9100`** (`+40.75 pp`) | **`0.7667`** | **`0.9875`** | **`0.9286`** (`+33.26 pp`) | **`1/230 (0.43%)`** (`S3-Surgical 0.87%`) |

![Retrieval Baselines](./research/results/figures/fig2_retrieval_baselines_bar.png)

### B. Benchmark Utama Tier 1 (`N=250 × 4 = 1.000` Run, Friedman $\chi^2 = 88.1774, p = 0.0$) & Ablasi 7-Arm (`N=80 × 7 = 560` Baris, Friedman $\chi^2 = 226.9066, p = 0.0$)
| Arm Sistem | Tier 1 Faithfulness All (`N=250`) | Tier 1 Non-Refusal Only | NLI Non-Refusal (`mDeBERTa`) | Tier 2 7-Arm Faithfulness (`N=80`) | `p_holm` vs `S3-Surgical` (Tier 2) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `B0` (No-RAG) | — | — | — | `0.0000` | `0.000000` ($\delta=1.0000$) |
| `B1` (Dense RAG) | `0.8196` | `0.7393` (`n=173`) | `0.3526` | `0.8309` | `0.000945` ($\delta=0.2264$) |
| `B2` (Hybrid Only) | `0.7941` | `0.7764` (`n=229`) | `0.3328` | `0.8093` | `0.000000` ($\delta=0.5305$) |
| `B3` (Self-RAG Reflect) | — | — | — | `0.8122` (`32.5%` regresi) | `0.000001` ($\delta=0.4155$) |
| `S2` (Same-Model Prose) | — | — | — | `0.8065` | `0.000006` ($\delta=0.4155$) |
| `S3-Prose` (Asym Prose) | `0.8074` | `0.7898` (`n=229`) | `0.3397` | `0.8232` (`31.1%` regresi) | `0.000002` ($\delta=0.3912$) |
| **`S3-Surgical` (`ACV-RAG`)** | **`0.8597`** | **`0.8467`** (`n=228`) | **`0.4842`** | **`0.8782`** `[0.8597, 0.8958]` | **PROPOSED** |

![Faithfulness All Arms](./research/results/figures/fig3_faithfulness_all_arms_bar.png)
![Surgical Efficacy and Safety](./research/results/figures/fig4_surgical_efficacy_and_safety.png)

### C. Matriks Cross-Model `3×3` (`N=40 × 9 = 360` Run), Injeksi Halusinasi (`N=200`), & Triangulasi 3-Judge
- **Cross-Model `3×3`:** Kapasitas *Writer* mendominasi kualitas (`gemini-3.5-flash-lite`: `0.9160–0.9236`, pass `82.5%–92.5%`, ~`14.9k–19.2k` token vs `gpt-oss-120b`: `0.6916–0.7230`, pass `25.0%–47.5%`). Pada `qwen3.8-flash` Writer, *asymmetric checker* `gpt-oss-120b` meningkatkan *strict pass rate* dari `57.5%` $\rightarrow$ **`85.0%`** sekaligus menghemat `29.5%` token.
- **Injeksi Halusinasi 5 Kelas (`N=200`):** `ACV` unggul jauh pada **`entity_swap` (`90%` vs `65%`)** dan **`cultural_overgeneralization` (`85%` vs `70%`)** (`93.8%` 4-class content recall), serta **`citation_tamper` `100%` (`18/18` pasca-guard)** setelah Footer URL Guard dipasang.
- **Triangulasi 3-Judge & Audit Biaya:** Judge 1 `gpt-6-luna` Batch/Sync (`2.969` request sukses OpenAI, **`0.00%` error**, total biaya **`$2.39`** dari `$5.00`); Judge 2 kalibrasi `gpt-6.2-sol` (`N=60`, Pearson $r = 0.7188$, Spearman $\rho = 0.7294$, peringkat konsisten dengan `S3-Surgical = 0.9263`); Judge 3 NLI lokal non-LLM `mDeBERTa-v3` ($r = 0.5568, p = 1.7 \times 10^{-82}$).

<details>
<summary>Lihat Seluruh Galeri 8 Grafik 300 DPI (`fig1` – `fig8`)</summary>

1. ![Fig 1 Benchmark Strata](./research/results/figures/fig1_benchmark_strata_pie.png)
2. ![Fig 2 Retrieval Baselines](./research/results/figures/fig2_retrieval_baselines_bar.png)
3. ![Fig 3 Faithfulness All Arms](./research/results/figures/fig3_faithfulness_all_arms_bar.png)
4. ![Fig 4 Surgical Efficacy and Safety](./research/results/figures/fig4_surgical_efficacy_and_safety.png)
5. ![Fig 5 Strata and Pareto](./research/results/figures/fig5_strata_and_pareto.png)
6. ![Fig 6 Cross-Model Heatmap](./research/results/figures/fig6_cross_model_heatmap.png)
7. ![Fig 7 Injection and Production Pie](./research/results/figures/fig7_injection_and_production_pie.png)
8. ![Fig 8 MAST and 3-Judge Calibration](./research/results/figures/fig8_mast_and_3judge_calibration.png)

</details>

---

## Cara Membuka UI/UX Eksplorer Interaktif di Laptop

Cukup **klik dua kali** file `research/ui/index.html` lewat File Explorer untuk membukanya langsung di Chrome (100% *offline*), atau jalankan server lokal:

```powershell
python -m http.server 8765 --bind 127.0.0.1 --directory research
```
Lalu buka **`http://127.0.0.1:8765/ui/index.html`** di Google Chrome.

---

## Struktur Repositori & Reproduksibilitas

```text
├── research/
│   ├── benchmark_250.json                  # Dataset uji terstratifikasi NusantaraFact-250
│   ├── frozen_corpus_250.jsonl             # Snapshot korpus Wikipedia ID terbekukan (5.403 chunks)
│   ├── retrieval_gold_40.json              # 40 kueri gold untuk evaluasi retrieval
│   ├── logs.md                             # Log keputusan ilmiah & kronologi riset
│   ├── ui/index.html                       # Frontend UI/UX eksplorer alur kerja riset (offline-ready)
│   └── results/
│       ├── DOSPEM_BRIEF_SATSET.md          # Brief eksekutif presentasi ke Dosen Pembimbing
│       ├── HUMAN_EVAL_PROTOCOL_GUIDE.md    # Panduan protokol Human Eval Kampus
│       ├── human_eval_taskA_claims.csv     # Task A: 240 klaim mikro siap edar
│       ├── human_eval_blind_sheet.csv      # Task B: 24 pasang blind A/B (tanpa key publik!)
│       ├── generate_google_forms.gs        # Google Apps Script pembuat form Task A & B 1-klik
│       ├── figures/                        # 8 grafik publikasi 300 DPI
│       └── *.json / *.csv / *.jsonl        # Keluaran mentah & uji statistik seluruh eksperimen
└── src/evaluation/
    ├── surgical_verifier.py                # Implementasi inti ACV-RAG + Diff Guard + URL Guard
    ├── retrieval_baselines.py              # Indeks Hybrid BM25 + Dense RRF + CrossEncoder
    ├── statistical_analysis.py             # Uji Friedman, Holm-Wilcoxon, Cliff's delta (standalone)
    ├── visualize_results.py                # Generator 8 grafik 300 DPI (standalone)
    ├── mast_audit.py                       # Audit taksonomi kegagalan MAST (standalone)
    ├── nli_judge.py                        # Judge NLI lokal mDeBERTa-v3-base (standalone)
    ├── openai_batch_judge.py               # Pipeline OpenAI Batch API 50% discount (standalone)
    ├── openai_sync_judge.py                # Pipeline OpenAI Sync calibration (standalone)
    ├── build_frozen_corpus.py              # Pembuat snapshot korpus beku Wikipedia ID
    ├── experiment_runner.py                # Runner ablasi lintas arm (*)
    ├── ablation_study.py                   # Driver orkestrasi Tier 1 & Tier 2 (*)
    ├── cross_model_matrix.py               # Driver eksperimen matriks 3×3 (*)
    └── hallucination_injection.py          # Generator & penguji injeksi halusinasi 5 kelas (*)
```

> **Catatan Isolasi & Etika Data:**
> 1. Skrip evaluasi ulang data (`statistical_analysis.py`, `visualize_results.py`, `mast_audit.py`, `nli_judge.py`, `openai_batch_judge.py`) berjalan **mandiri**. Skrip bertanda `(*)` memanggil antarmuka *LLM factory* / *prompt adapter* eksternal yang berasal dari lingkungan aplikasi induk (tidak disalin ke repo publik ini untuk menjaga isolasi kode mitra magang).
> 2. **`human_eval_key.json`** sengaja **tidak dipublikasikan** pada repositori publik agar proses evaluasi buta (*blind rating*) oleh rater kampus tetap bebas bias dan valid (`0%` fabrikasi data manusia).

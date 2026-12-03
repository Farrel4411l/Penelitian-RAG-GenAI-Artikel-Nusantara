# Trainable ACV-RAG, NusantaraFact-250, & NusantaraClaim-16K

**Atomic Claim-Level Asymmetric Cross-Model Verification, 4-Backbone Local Verifier Training, & Surgical Paragraph Repair pada Artikel Faktual Berbahasa Indonesia**

[![Status](https://img.shields.io/badge/Fase_0--7B-Selesai-15803d)]()
[![Benchmark](https://img.shields.io/badge/Benchmark-NusantaraFact--250-1d4ed8)]()
[![Dataset](https://img.shields.io/badge/Dataset-NusantaraClaim--16K_(4_Class)-0d9488)]()
[![Human Eval](https://img.shields.io/badge/Human_Eval-3--Task_Siap_Edar_(0%25_Fabrikasi)-b45309)]()
[![Repo Policy](https://img.shields.io/badge/Isolasi-Zero_Internship_Prod_Code-0f172a)]()


> **Update v3.0 (Des 2026 — Pembaruan Arah Riset Sesuai Arahan Dosen):** Seluruh eksperimen **Fase 5A–7B** telah selesai dieksekusi: **Audit Kemurnian Sub-Genre** (`228` artikel / `1.211` paragraf), pembangunan dataset latih **`NusantaraClaim-16K`** (`12.000 / 2.000 / 2.000`, `0` *topic leakage*), *fine-tuning* **4 backbone encoder lokal** pada RTX 4070 (`bf16`), uji eksternal **`IndoNLI`**, serta integrasi end-to-end **`S3-Surgical-Local` (`$0` Checker API, `0.9444` Faithfulness)**. Lihat [`RINGKASAN_PENELITIAN_DOSEN.md`](./research/results/RINGKASAN_PENELITIAN_DOSEN.md) & [`logs.md`](./research/logs.md) (Entry #07).

Repositori ini berisi **dataset latih 4-kelas `NusantaraClaim-16K`, korpus terbekukan (*frozen corpus*), benchmark evaluasi, implementasi algoritma verifikasi (`ACV-RAG` + *Local Verifier*), log eksperimen mentah, skrip pelatihan & uji statistik, `11` grafik `300 DPI`, serta UI/UX eksplorer riset interaktif**.  
*(Seluruh kode aplikasi produksi/magang di luar ruang riset—seperti `app.py`, `src/automation/`, webhook CMS, model weights biner, kunci *blind human eval*, dan `.env`—sengaja tidak disertakan untuk isolasi penuh dan validitas penelitian.)*

---

## Navigasi Cepat untuk Dosen Pembimbing & Penguji

| Dokumen / Fitur | Kegunaan | Lokasi |
| :--- | :--- | :--- |
| **Ringkasan Eksekutif untuk Dosen (v3.0)** | Ringkasan arah penelitian baru (Dataset 16K, 4-Backbone, Sub-Genre, & `S3-Local`) | [`research/results/RINGKASAN_PENELITIAN_DOSEN.md`](./research/results/RINGKASAN_PENELITIAN_DOSEN.md) |
| **Frontend UI/UX Interaktif** | Eksplorasi 6 fase, simulator `ACV-RAG`, Tab v3.0 (`16K` & `4-Backbone`), & galeri 11 grafik | [`research/ui/index.html`](./research/ui/index.html) |
| **Protokol Evaluasi Manusia (v3.0)** | Rubrik `Task A` (420 klaim 4-kelas), `Task B` (24 pasang blind), & `Task C` (48 sub-genre) | [`research/HUMAN_EVALUATION_RUBRIC.md`](./research/HUMAN_EVALUATION_RUBRIC.md) |
| **Dataset Latih `NusantaraClaim-16K`** | Split 100% *Topic-Disjoint* (`train 12K / val 2K / test 2K`, 4-kelas granular) | [`research/dataset_16k/dataset_card_stats.json`](./research/dataset_16k/dataset_card_stats.json) |
| **Benchmark `NusantaraFact-250`** | 250 topik terstratifikasi (`Head`, `Long-Tail`, `Multi-Hop`, `Counterfactual`, `Out-of-Context`) | [`research/benchmark_250.json`](./research/benchmark_250.json) |
| **Log Keputusan Riset** | Catatan kronologis iterasi, audit bug pilot/`mDeBERTa fp16`, & metodologi | [`research/logs.md`](./research/logs.md) |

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

### D. Pivot v3.0 — Audit Sub-Genre, `NusantaraClaim-16K`, 4 Backbone Lokal, `IndoNLI`, & `S3-Surgical-Local`
- **Audit Kemurnian Sub-Genre (`228` artikel / `1.211` paragraf):** Tema primer cocok **`95.61%`** (kemurnian paragraf **`85.37%`**, entropi `0.2105`), namun **`43.42%`** artikel mengandung campuran sub-tema (*Budaya `56.14%` overlap ke Sejarah `16.39%`; Wisata `51.72%` overlap ke Sejarah `11.04%`*), memvalidasi perlunya audit level klaim mikro.
- **4 Backbone Encoder Lokal pada `NusantaraClaim-16K` (`test N=2.000`, `topic_leakage = 0`):**

| Model Verifier (`N=2.000`) | 4-Class Macro-F1 | Binary Macro-F1 | 3-Class NLI F1 | ECE | Latensi (`ms/klaim`) | `IndoNLI` Lay / Expert F1 | Stress `N=200` F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Zero-Shot* `mDeBERTa-v3-xnli` | — | `0.7217` | `0.5826` | — | `15.09 ms` | **`0.8094` / `0.7752`** | — |
| `indobert-base-p1` (~124M) | `0.7732` | `0.8310` | `0.7694` | `0.0402` | **`3.42 ms`** | `0.3576` / `0.3767` | `0.8788` |
| `xlm-roberta-base` (~278M) | `0.7794` | `0.8360` | `0.7797` | `0.0471` | `3.75 ms` | `0.3414` / `0.3510` | `0.8400` |
| `indobert-large-p1` (~335M) | `0.7809` | `0.8348` | `0.7793` | `0.0455` | `9.64 ms` | `0.3296` / `0.3865` | `0.8673` |
| **`mdeberta-v3-base` (~278M)** | **`0.8070`** (`Acc 0.8230`) | **`0.8635`** | **`0.8036`** | `0.0474` | `14.81 ms` | `0.4617` / `0.4417` | **`0.8934`** |

- **End-to-End `S3-Surgical-Local` (`36` Topik Held-Out):** Mengganti API Checker LLM dengan `mdeberta_v3_base` lokal (`$0` API Checker, `-31.6%` token verifikasi) mendorong Faithfulness ke **`0.9444`** (`+8.77 pp` vs `S3-Surgical` API `0.8567`, Wilcoxon $p = 0.000284$; `+15.98 pp` vs `S3-Prose` `0.7845`, $p = 7.5 \times 10^{-7}$), sekaligus unggul pada NLI Judge independen (`0.6065` vs `0.4944`).

<details>
<summary>Lihat Seluruh Galeri 11 Grafik 300 DPI (`fig1` – `fig11`)</summary>

1. ![Fig 1 Benchmark Strata](./research/results/figures/fig1_benchmark_strata_pie.png)
2. ![Fig 2 Retrieval Baselines](./research/results/figures/fig2_retrieval_baselines_bar.png)
3. ![Fig 3 Faithfulness All Arms](./research/results/figures/fig3_faithfulness_all_arms_bar.png)
4. ![Fig 4 Surgical Efficacy and Safety](./research/results/figures/fig4_surgical_efficacy_and_safety.png)
5. ![Fig 5 Strata and Pareto](./research/results/figures/fig5_strata_and_pareto.png)
6. ![Fig 6 Cross-Model Heatmap](./research/results/figures/fig6_cross_model_heatmap.png)
7. ![Fig 7 Injection and Production Pie](./research/results/figures/fig7_injection_and_production_pie.png)
8. ![Fig 8 MAST and 3-Judge Calibration](./research/results/figures/fig8_mast_and_3judge_calibration.png)
9. ![Fig 9 Sub-Genre Purity Heatmap](./research/results/figures/fig9_genre_subtopic_purity_heatmap.png)
10. ![Fig 10 4-Backbone & IndoNLI](./research/results/figures/fig10_4backbone_and_indonli_comparison.png)
11. ![Fig 11 Trainable ACV Local End-to-End](./research/results/figures/fig11_trainable_acv_comparison.png)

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
│   ├── dataset_16k/                        # Dataset latih NusantaraClaim-16K (train/val/test topic-disjoint)
│   ├── external_indonli/                   # Snapshot cache resmi IndoNLI (test_lay & test_expert)
│   ├── logs.md                             # Log keputusan ilmiah & kronologi riset (Entry #01–#07)
│   ├── ui/index.html                       # Frontend UI/UX eksplorer alur kerja riset v3.0 (offline-ready)
│   └── results/
│       ├── RINGKASAN_PENELITIAN_DOSEN.md     # Ringkasan eksekutif arah riset v3.0 untuk Dosen Pembimbing
│       ├── HUMAN_EVAL_PROTOCOL_GUIDE.md    # Panduan protokol Human Eval Kampus
│       ├── human_eval_taskA_*.csv          # Task A (240 & 420 klaim 4-kelas, tanpa key publik!)
│       ├── human_eval_blind_sheet.csv      # Task B (24 pasang blind A/B, tanpa key publik!)
│       ├── human_eval_taskC_subgenre.csv   # Task C (48 sampel kemurnian sub-genre, tanpa key publik!)
│       ├── generate_google_forms.gs        # Google Apps Script pembuat form Task A & B 1-klik
│       ├── figures/                        # 11 grafik publikasi 300 DPI (fig1–fig11)
│       └── *.json / *.csv / *.jsonl        # Keluaran mentah & uji statistik seluruh eksperimen
└── src/evaluation/
    ├── surgical_verifier.py                # Implementasi ACV-RAG + LocalClaimVerifier + Diff/URL Guard
    ├── genre_purity_audit.py               # Audit kemurnian sub-genre LOOCV ($0 API)
    ├── build_training_dataset.py           # Pembangun dataset topic-disjoint NusantaraClaim-16K
    ├── train_local_verifier.py             # Fine-tuning 4 backbone encoder lokal (RTX 4070 bf16)
    ├── evaluate_verifiers.py               # Benchmark 4-Class, McNemar, IndoNLI, & Stress Suite
    ├── retrieval_baselines.py              # Indeks Hybrid BM25 + Dense RRF + CrossEncoder
    ├── statistical_analysis.py             # Uji Friedman, Holm-Wilcoxon, Cliff's delta, Human IRR v3
    ├── visualize_results.py                # Generator 11 grafik 300 DPI (fig1–fig11)
    ├── mast_audit.py                       # Audit taksonomi kegagalan MAST (standalone)
    ├── nli_judge.py                        # Judge NLI lokal mDeBERTa-v3-base (CPU/CUDA)
    ├── openai_batch_judge.py               # Pipeline OpenAI Batch API 50% discount
    ├── openai_sync_judge.py                # Pipeline OpenAI Sync calibration
    ├── build_frozen_corpus.py              # Pembuat snapshot korpus beku Wikipedia ID
    ├── experiment_runner.py                # Runner ablasi lintas arm + S3-Surgical-Local (*)
    ├── ablation_study.py                   # Driver orkestrasi Tier 1 & Tier 2 (*)
    ├── cross_model_matrix.py               # Driver eksperimen matriks 3×3 (*)
    └── hallucination_injection.py          # Generator & penguji injeksi halusinasi 5 kelas (*)
```

> **Catatan Isolasi & Etika Data:**
> 1. Skrip evaluasi ulang data (`statistical_analysis.py`, `visualize_results.py`, `mast_audit.py`, `nli_judge.py`, `genre_purity_audit.py`, `train_local_verifier.py`, `evaluate_verifiers.py`) berjalan **mandiri**. Skrip bertanda `(*)` memanggil antarmuka *LLM factory* / *prompt adapter* eksternal dari lingkungan riset lokal (kode aplikasi mitra magang tidak disalin ke repo publik ini).
> 2. **Seluruh file kunci (`human_eval_*key.json`)** serta bobot model lokal sengaja **tidak dipublikasikan** pada repositori publik agar proses evaluasi buta (*blind rating*) oleh rater kampus tetap bebas bias dan valid (`0%` fabrikasi data manusia).

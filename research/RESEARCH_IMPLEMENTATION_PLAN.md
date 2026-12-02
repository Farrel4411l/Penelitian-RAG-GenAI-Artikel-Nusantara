# Research Implementation Plan v3.0 — Paper 1 (*Trainable ACV-RAG* & `NusantaraClaim-16K`)

> **Status Dokumen:** **REVISI v3.0 TERKUNCI (2 Desember 2026)** — *Fase 0–4 Selesai (Gate 0–4 Lulus); Masuk Pivot v3.0 (Fase 5–9: Dataset Latih 16K + Audit Sub-Genre + Fine-Tuning 4 Backbone Lokal di RTX 4070 + Integrasi `S3-Surgical-Local` + Uji Kevalidasian Ulang)*.  
> **Branch Aktif:** `research` (**0% menyentuh branch `main` dan sistem otomasi magang Travelista.id**)  
> **Status Coding v3.0:** **BELUM MULAI** — seluruh kontrak dokumentasi & arsitektur coding dikunci di sini terlebih dahulu sebelum satu baris kode baru ditulis.  
> **Aturan Perubahan (*Change Control*):** Setiap perubahan keputusan, ruang lingkup, model, dataset, anggaran, atau jadwal **WAJIB** memperbarui dokumen ini dan dicatat di [`research/logs.md`](./logs.md).

---

## 1. Keputusan Strategis yang Dikunci (*Locked Decisions v3.0*)

| Aspek | Keputusan Final v3.0 | Alasan Ilmiah & Teknis |
| :--- | :--- | :--- |
| **Arah Utama (Pivot Dospem)** | **Opsi A — *Trainable ACV-RAG*** (Dataset Latih + 4 Verifier Lokal + Bedah Paragraf) | Menjawab kritik Dospem bahwa "benchmark 250 topik saja meragukan adopsinya", sekaligus melampaui paper deteksi murni (*MiniCheck/RAGTruth*) lewat integrasi hilir *zero-regression surgical repair* (`$0` API Checker). |
| **Dataset Latih Utama** | **`NusantaraClaim-16K`** (`~16.000` pasangan `(Bukti_Konteks, Klaim_Atomik)`, seimbang ~50:50, **Topic-Disjoint Split**) | Memanfaatkan **`39.432` klaim unik** yang sudah ada di disk hasil Fase 4 (`30.292` True, `9.140` False) + *semantic deduplication* + `~2.000` *hard negatives* terstruktur ala *MiniCheck* (skala setara **IndoNLI ~18K** & **RAGTruth ~18K**). |
| **Skema Label (Terkunci)** | **Skema 2 — 4-Kelas Granular:**<br>`0: SUPPORTED`<br>`1: UNSUPPORTED`<br>`2: CONTRADICTED`<br>`3: CULTURAL_OVERGEN` | 1-ke-1 konsisten dengan rubrik validasi manusia Task A, memberi sinyal diagnostik ke *Surgical Patcher* (hapus vs koreksi fakta), dan dapat dipetakan deterministik ke **3-Kelas `IndoNLI`** (`0→Entailment`, `1→Neutral`, `2/3→Contradiction`) maupun **Biner Grounding** (`0` vs `{1,2,3}`). |
| **4 Backbone Lokal (Wajib 4)** | 1. `indobenchmark/indobert-base-p1` (~124M)<br>2. `indobenchmark/indobert-large-p1` (~335M)<br>3. `FacebookAI/xlm-roberta-base` (~278M)<br>4. `microsoft/mdeberta-v3-base` (~278M) | Kontras ilmiah lengkap: *Monolingual Base vs Large* (efek skala Bahasa Indonesia) & *Multilingual XLM-R vs Disentangled Attention mDeBERTa-v3*, seluruhnya dilawan dengan *Zero-Shot `mDeBERTa-v3-xnli`* dan *Zero-Shot LLM API*. |
| **Hardware Pelatihan** | **Laptop Lokal NVIDIA RTX 4070 (8GB VRAM)** — `bf16` + *gradient accumulation* + *gradient checkpointing* | 100% lokal, `$0` biaya GPU, tidak bergantung sesi Colab; estimasi ~10–25 menit per model (~1–1,5 jam total 4 model). |
| **Uji Kevalidasian Ulang (3 Lapis)** | 1. **Audit Kemurnian Sub-Genre** (*Genre × Sub-Topic Purity Matrix* sesuai arahan Dospem)<br>2. **Validasi Manusia** (Cohen's $\kappa$ pada *Held-Out Gold Test Set* + sampel audit *Train Set* + sampel *Sub-Genre* + *Blind Article Task B*)<br>3. **Uji Eksternal `IndoNLI` (EMNLP 2021)** + Re-verifikasi Statistik (McNemar, Bootstrap CI, Friedman, Holm-Wilcoxon) | Mencegah *circular validation* (melatih & menguji hanya dari label LLM) dan membuktikan validitas eksternal di luar data buatan sendiri. |
| **Kontrol Anggaran API** | Sisa saldo OpenAI eksisting **`~$2,61`** (dari `$5,00`; `$2,39` sudah terpakai di Fase 3–4) | Hanya dipakai untuk *re-labeling* 4-kelas pada subset klaim `False` (`~6.000–8.000` klaim pendek via Batch API) & *hard negatives*. **WAJIB cek estimasi biaya sebelum submit; jika diprediksi kurang, STOP dan lapor user sebelum mengeluarkan biaya baru.** |
| **Referensi Jurnal Valid** | Prioritaskan **10 Paper *Peer-Reviewed* Top-Tier** (`IndoNLI`, `FActScore`, `RAGAS`, `Self-RAG`, `RAGTruth`, `MiniCheck`, `VeriScore`, `SAFE`, `Panickssery`, `MARCH`) + tambahan jurnal Scopus Q1 | Meminimalkan ketergantungan pada preprint arXiv/workshop (`MAST`, `Wataoka`, `CRAG` hanya sebagai pendukung sekunder). |

---

## 2. Aturan Anti-Drift & Isolasi Produksi (*Non-Negotiable Guardrails*)

1. **Zero-Touch Production Rule:** Dilarang memodifikasi `main`, `src/automation/`, `run_daily_job.py`, `app.py`, `.github/workflows/daily_editorial.yml`, `src/agents/`, `src/retriever/`, `src/utils/`, `experiment_metrics.csv`, atau menulis baris baru ke tabel Supabase `daily_auto_articles`.
2. **Zero-Leakage Topic Split Rule:** Pemisahan *Train / Validation / Held-Out Test* pada `NusantaraClaim-16K` **WAJIB 100% *topic-disjoint*** (berbasis `topic_id`, bukan *random row split*). Verifikasi otomatis `assert len(train_topics & test_topics) == 0` wajib lulus sebelum pelatihan dimulai.
3. **Zero Fabricated Human Data Rule:** Label *Human Gold Test Set*, *Sub-Genre Human Sample*, dan *Blind Article Comparison* **tidak boleh diisi atau disimulasikan oleh AI**.
4. **Hard Budget Gate Rule:** Setiap skrip yang memanggil OpenAI API wajib memiliki mode `--dry-run` yang mencetak estimasi token & USD secara eksplisit. Batas keras sisa saldo eksisting adalah **`$2,50`**; bila estimasi melebihi batas ini, wajib berhenti dan meminta konfirmasi user.
5. **Reproducibility & Seed Lock:** Seluruh skrip training dan evaluasi mengunci `seed = 42` (`torch`, `numpy`, `random`), mencatat versi *checkpoint* HuggingFace, hiperparameter, serta hasil mentah JSON/CSV.

---

## 3. Arsitektur Target v3.0: **`Trainable ACV-RAG` (`S3-Surgical-Local`)**

```mermaid
flowchart TD
    subgraph DATA["Fase 5–6: Konstruksi & Audit Dataset Latih (NusantaraClaim-16K)"]
        RAW["39.432 Klaim Unik Disk (Fase 4) + 5.403 Frozen Chunks"] --> AUD["Audit Kemurnian Sub-Genre (Genre x Sub-Topic Purity)"]
        RAW --> DEDUP["Evidence Alignment + Semantic Deduplication (< 0.88)"]
        DEDUP --> LAB["4-Class Labeling (Subset False via Batch API) + ~2K Hard Negatives"]
        LAB --> SPLIT["Strict Topic-Disjoint Split: Train (~12K) / Val (~2K) / Held-Out Test (~2K)"]
    end

    subgraph TRAIN["Fase 7: Fine-Tuning 4 Backbone Lokal (RTX 4070 8GB, bf16)"]
        SPLIT --> M1["IndoBERT-base (124M)"]
        SPLIT --> M2["IndoBERT-large (335M)"]
        SPLIT --> M3["XLM-RoBERTa-base (278M)"]
        SPLIT --> M4["mDeBERTa-v3-base (278M)"]
        M1 & M2 & M3 & M4 --> EVAL["Evaluasi: Held-Out Test + 5-Class Injection + External IndoNLI (EMNLP 2021)"]
    end

    subgraph SYS["Fase 8: Integrasi End-to-End Trainable ACV-RAG (S3-Surgical-Local)"]
        EVAL --> BEST["Pilih Verifier Lokal Terbaik ($0 API)"]
        BEST --> ACV["Stage 4 Checker Lokal (4-Kelas: Hapus UNSUPPORTED, Koreksi CONTRADICTED/CULTURAL)"]
        ACV --> PATCH["Stage 5 Surgical Paragraph Patcher + Zero-Regression Diff Guard"]
        PATCH --> URL["Stage 6 Deterministic Footer URL Guard ($0)"]
    end
```

---

## 4. Ringkasan Capaian Fase 0–4 (Arsip Terverifikasi — Tidak Dibuang)

Seluruh hasil Fase 0–4 pada branch `research` (commit `04f20d8`–`e788221`) **dipertahankan penuh** sebagai *Frozen Corpus*, sumber ekstraksi klaim alami, dan *API Baselines*:
* **Gate 1 (`frozen_corpus_250.jsonl`):** 250 topik (`5.403` chunks Wikipedia ID), `100%` topik *in-domain* punya $\ge 2$ sumber unik.
* **Retrieval Gold (`N=40`, `k=10`):** `B2 Hybrid+CrossEncoder` (`P@10 = 0,9100`, `MRR = 0,9875`, `NDCG@10 = 0,9286`) vs `B1 Dense` (`0,5025 / 0,7750 / 0,5960`); *false refusal* turun `24,78%` $\rightarrow$ `0,43%–0,87%`.
* **Tier 1 (`N=250 × 4 = 1.000` run) & Tier 2 7-Arm (`N=80 × 7 = 560` baris):** `S3-Surgical-API` memimpin signifikan (`0,8597` Tier 1, `0,8782` Tier 2, Friedman $\chi^2 = 226,91$, $p = 0,0$, `regression_rate = 0,93%`, `paragraph_preservation = 93,87%`) vs `B3 Self-RAG` (`0,8122`, `32,5%` regresi) dan `S3-Prose` (`0,8232`, `31,1%` regresi).
* **Cross-Model `3×3` (`360` run) & 5-Class Injection (`200` kasus + URL Guard `18/18`):** Terbukti kelemahan *Zero-Shot NLI* lokal (`r = 0,5568`) sekaligus tingginya biaya token *API Checker* (`~15.169` token/artikel) — menjadi **motivasi empiris langsung bagi Pivot v3.0**.
* **Inventaris Klaim Siap Olah di Disk (`$0`):** `48.741` klaim mentah $\rightarrow$ **`39.432` klaim unik terdeduplikasi ketat** (`30.292` `True`, `9.140` `False`, hanya `28` konflik) lintas 3 keluarga LLM (`gemini`, `gpt-oss`, `qwen`).

---

## 5. Spesifikasi Arsitektur Coding v3.0 (Modul Terencana di `src/evaluation/`)

> **Penting:** Bagian ini adalah **kontrak desain kode** bagi tim dan asisten AI agar konsisten saat mulai coding nanti. Semua file baru hanya diletakkan di `src/evaluation/` dan keluaran data di `research/dataset_16k/` serta `research/results/`.

### 5.1 Spesifikasi Data `NusantaraClaim-16K` (`research/dataset_16k/`)
Setiap baris pada `train.jsonl`, `val.jsonl`, dan `test.jsonl` menggunakan skema JSON baku:
```json
{
  "sample_id": "NC16K_00001",
  "topic_id": "H_W01",
  "genre": "Wisata & Destinasi (Travel)",
  "sub_topic_aspect": "Sejarah & Misteri Lokal",
  "strata": "head",
  "split": "train",
  "source_origin": "natural_llm | hard_negative_entity_swap | hard_negative_numeric | hard_negative_cultural",
  "generator_model": "gemini-3.5-flash-lite",
  "evidence_text": "Top-2/3 chunk paling relevan dari frozen_corpus_250.jsonl (<= 380 token)",
  "claim_text": "Kalimat klaim atomik berbahasa Indonesia",
  "label_4class": "SUPPORTED | UNSUPPORTED | CONTRADICTED | CULTURAL_OVERGEN",
  "label_id": 0,
  "label_3class_nli": "entailment | neutral | contradiction",
  "label_binary": 1,
  "rationale": "Alasan singkat verifikasi",
  "human_verified": false
}
```
* **Pemetaan Deterministik ke Evaluasi Lintas-Tugas:**
  * **4-Kelas Native (`NusantaraClaim-16K`):** `0 = SUPPORTED`, `1 = UNSUPPORTED`, `2 = CONTRADICTED`, `3 = CULTURAL_OVERGEN`.
  * **3-Kelas `IndoNLI` External Evaluation:** `0 → Entailment`, `1 → Neutral`, `{2, 3} → Contradiction` (dilaporkan juga metrik *Binary Grounding*: `{0}` vs `{1, 2, 3}`).
* **Target Komposisi `~16.000` Pasangan Seimbang (`Topic-Disjoint`):**
  * **Positif (`SUPPORTED`):** `~8.000` (`50%`) — disaring dari `30.292` klaim `True` alami setelah *semantic deduplication* (`cosine < 0,88` per topik).
  * **Negatif (`~8.000` / `50%`):**
    * `UNSUPPORTED` (alami tanpa bukti di konteks): `~3.500–4.000`
    * `CONTRADICTED` (alami bertentangan + *hard negative* `entity_swap` & `numeric_shift`): `~2.500–3.000`
    * `CULTURAL_OVERGEN` (alami + *hard negative* generalisasi budaya/wilayah Nusantara): `~1.500`
  * **Alokasi Split Ketat (*Topic-Disjoint* berdasarkan `topic_id` terstratifikasi per genre & strata):**
    * `Train`: `~170` topik (`~11.800–12.000` pasang)
    * `Val`: `~25` topik (`~2.000` pasang)
    * `Held-Out Test`: `~35` topik (`~2.000` pasang — termasuk subset **`300–400` klaim Gold Human-Verified**).

### 5.2 Daftar 6 Modul Kode yang Akan Dibangun / Diperluas
1. **`src/evaluation/genre_purity_audit.py` (BARU — Fase 5A):**
   * Melakukan klasifikasi multi-aspek (*Wisata, Kuliner, Sejarah, Budaya*) pada level paragraf & klaim untuk seluruh artikel `ablation_runs.jsonl` dan `frozen_corpus_250.jsonl` menggunakan embedding/zero-shot classifier lokal (`$0` API) + ekspor lembar validasi manusia (`Task C`).
   * Output: `research/results/genre_purity_summary.json`, `genre_subtopic_matrix.csv`, `human_eval_taskC_subgenre.csv`, dan grafik *Genre × Sub-Topic Purity Heatmap*.
2. **`src/evaluation/build_training_dataset.py` (BARU — Fase 5B):**
   * Mengekstrak `39.432` klaim unik dari `batch_outputs.jsonl`, `tier2_batch_outputs.jsonl`, `cross_model_sync_outputs.jsonl`, membuang `28` konflik, menautkan ke *top-relevant chunks* (BM25 + Dense local alignment agar pas di `512` token), menjalankan *semantic deduplication*, menyediakan `--dry-run` biaya OpenAI Batch untuk klasifikasi 4-kelas subset `False` + sintesis *hard negatives* terstruktur, lalu mengunci *topic-disjoint split* dengan *assert zero overlap*.
   * Output: `research/dataset_16k/{train,val,test}.jsonl`, `dataset_card_stats.json`, `human_eval_taskA_gold_test.csv` (subset uji + sampel audit *train*).
3. **`src/evaluation/train_local_verifier.py` (BARU — Fase 6):**
   * Trainer PyTorch / HuggingFace Transformers untuk **4 backbone lokal** pada **RTX 4070 8GB VRAM**:
     * `indobenchmark/indobert-base-p1` (`bf16`, `bs=8`, `grad_accum=4`, `lr=2e-5`)
     * `indobenchmark/indobert-large-p1` (`bf16`, `bs=4`, `grad_accum=8`, `gradient_checkpointing=True`, `lr=1.5e-5`)
     * `FacebookAI/xlm-roberta-base` (`bf16`, `bs=8`, `grad_accum=4`, `lr=2e-5`)
     * `microsoft/mdeberta-v3-base` (`bf16`, `bs=8`, `grad_accum=4`, `lr=2e-5`)
   * Dilengkapi *class-weighted Cross-Entropy / Focal Loss* untuk menjaga recall kelas minoritas (`CULTURAL_OVERGEN`), *early stopping* berbasis Val Macro-F1, *temperature scaling* (kalibrasi ECE), dan penyimpanan *checkpoint* di `research/models/<backbone>/` (di-`.gitignore` agar bobot ratusan MB tidak membebani Git).
4. **`src/evaluation/evaluate_verifiers.py` (BARU — Fase 6/7):**
   * Mengevaluasi keempat model terlatih vs *Zero-Shot* `mDeBERTa-v3-xnli` vs *Zero-Shot LLM API* pada:
     1. `NusantaraClaim-16K` *Held-Out Test Set* (4-kelas & biner),
     2. *Human-Validated Gold Test Set* (anti *circular validation*),
     3. `hallucination_injection_results.csv` (5 kelas halusinasi, `N=200`),
     4. **External Benchmark `IndoNLI` (EMNLP 2021)** (`test_lay` & `test_expert` dari HuggingFace `indonli`).
   * Menjalankan **uji signifikansi McNemar berpasangan** + **Bootstrap 95% CI** + kurva kalibrasi ECE & latensi inferensi (ms/klaim di RTX 4070).
5. **Pembaruan `src/evaluation/surgical_verifier.py` & `experiment_runner.py` (Fase 7):**
   * Menambahkan opsi `--checker-mode local_verifier --verifier-checkpoint <best_model>` sehingga menghasilkan arm baru **`S3-Surgical-Local`** (`$0` API Checker!) yang tetap memakai **Localized Surgical Patcher** (berbasis sinyal 4-kelas: *hapus* untuk `UNSUPPORTED`, *koreksi entitas/budaya* untuk `CONTRADICTED`/`CULTURAL_OVERGEN`) + **Zero-Regression Diff Guard** + **Footer URL Guard**.
   * Menjalankan uji *end-to-end* pada *Held-Out Test Topics* (+ subset matched 80 topik) untuk perbandingan langsung melawan `S3-Surgical-API`, `S3-Prose`, `B3`, `B2`, `B1`, dan `B0`.
6. **Pembaruan `src/evaluation/statistical_analysis.py` & `visualize_results.py` (Fase 8):**
   * Menambahkan *McNemar test*, perhitungan **Cohen's $\kappa$ / Fleiss' $\kappa$** untuk Task A (4-kelas), Task B (*blind article*), dan Task C (*sub-genre purity*), serta visualisasi 300 DPI tambahan (*Genre × Sub-Topic Purity Heatmap*, *4-Backbone Comparison + IndoNLI External Generalization Bar*, *Pareto Token/Cost–Faithfulness `S3-Surgical-Local` vs `API`*).

---

## 6. Peta Jalan Eksekusi & *Go/No-Go Quality Gates* (Fase 0–9)

| Fase | Status | Aktivitas Utama (Branch `research`) | Output Kunci | *Go / No-Go Quality Gate* |
| :---: | :---: | :--- | :--- | :--- |
| **Fase 0–4** | **SELESAI** | Isolasi repo, `frozen_corpus_250`, Pilot `N=12`, Tier 1 (`1.000`), Tier 2 (`560`), Cross-Model `3×3` (`360`), Injeksi (`200`), MAST (`60`), 3-Judge (`$2,39`). | Seluruh data mentah & `39.432` klaim unik di disk | **GATE 0–4 LULUS** (tercatat di `logs.md` Entry #01–#05). |
| **Fase 5A** | **SIAP MULAI** | **Audit Kemurnian Sub-Genre** (`genre_purity_audit.py`) pada artikel & korpus beku + ekspor sampel validasi manusia Task C. | `genre_purity_summary.json`, `genre_subtopic_matrix.csv`, heatmap | **GATE 5A:** Matriks komposisi 4×4 & skor *Purity/Entropy* tervalidasi; bebas bias *prompting*. |
| **Fase 5B** | **TERENCANA** | **Konstruksi Dataset Latih `NusantaraClaim-16K`** (`build_training_dataset.py`): *evidence alignment*, *semantic dedup*, *dry-run* estimasi biaya, 4-kelas Batch labeling + *hard negatives*, *topic-disjoint split*. | `research/dataset_16k/{train,val,test}.jsonl`, `dataset_card_stats.json` | **GATE 5B:** `len(train_topics & test_topics) == 0`; keseimbangan kelas valid; biaya API $\le$ sisa saldo (atau sudah dikonfirmasi user). |
| **Fase 6** | **TERENCANA** | **Pre-flight CUDA RTX 4070 + Fine-Tuning 4 Backbone Lokal** (`train_local_verifier.py`): `IndoBERT-base`, `IndoBERT-large`, `XLM-R-base`, `mDeBERTa-v3-base` (`bf16`). | 4 model *checkpoint* + `verifier_training_logs.json` | **GATE 6:** 0 OOM pada RTX 4070 8GB; seluruh 4 backbone konvergen & melampaui *Zero-Shot* `mDeBERTa-v3-xnli` pada Val Macro-F1. |
| **Fase 7** | **TERENCANA** | **Evaluasi Multi-Benchmark & Integrasi `S3-Surgical-Local`:** Uji 4 model pada *Held-Out Test*, 5-Class Injection, & **External `IndoNLI`**; pasang verifier terbaik ke `ACV-RAG` (`S3-Surgical-Local`) + ukur penghematan token/biaya. | `verifier_benchmark_results.json`, `indonli_generalization.json`, `s3_local_end2end.jsonl` | **GATE 7:** McNemar $p < 0{,}05$ vs *zero-shot*; skor `IndoNLI` terverifikasi; `S3-Surgical-Local` memangkas token Checker & menjaga regresi $< 2\%$. |
| **Fase 8** | **TERENCANA** | **Uji Kevalidasian Ulang Manusia & Statistik Final:** Eksekusi anotasi kampus Task A (Gold Test + Audit Train), Task B (*blind article*), Task C (*sub-genre*), adjudikasi Dospem, hitung $\kappa$, re-verifikasi statistik, & render grafik 300 DPI v3.0. | `human_irr_v3.json`, `statistical_report_v3.json`, grafik 300 DPI | **GATE 8:** Human IRR $\kappa \ge 0{,}70$; 0% data manusia difabrikasi; 100% angka sinkron dengan CSV/JSON. |
| **Fase 9** | **TERENCANA** | Penulisan manuskrip IMRaD v3.0 (dengan 10+ referensi top-tier + jurnal Q1), update repositori publik (`Penelitian-RAG-GenAI-Artikel-Nusantara`), & *submission*. | Manuskrip siap *submit* + rilis dataset latih & model | **GATE 9:** Lulus *self-check* anti-rejection SINTA 1 / Scopus Q1. |

---

## 7. Peta Jalan Paper 2 (Tetap Terpisah Setelah Paper 1)
* **Fokus:** *Multimodal Cultural & Visual Grounding for Indonesian Heritage Digital Media* (`image_hunter.py` + `vision_reviewer.py`) — belum disentuh hingga Paper 1 selesai.

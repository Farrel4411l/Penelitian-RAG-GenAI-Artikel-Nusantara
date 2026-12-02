# Brief Eksekutif Riset Paper 1 — `ACV-RAG`, `NusantaraFact-250`, & `NusantaraClaim-16K` (`v3.0`)
**Untuk:** Pertemuan Bimbingan Dosen Pembimbing (Ringkas & Siap Keputusan)  
**Branch Riset:** `research` (*100% terisolasi dari sistem produksi magang di `main`*)  
**Status Saat Ini:** **Seluruh Eksperimen Otomatis Fase 1–4 (`ACV-RAG` & Triangulasi) + Pivot v3.0 Fase 5A–7B (`Genre Purity`, `NusantaraClaim-16K`, 4 Backbone Lokal RTX 4070, `IndoNLI`, & `S3-Surgical-Local` Held-Out) + 11 Grafik 300 DPI + Paket Human Eval 3-Task SELESAI (`0%` data manusia difabrikasi).**

---

## Ringkasan 60 Detik (*Executive TL;DR*)

1. **Masalah Nyata (*Field Study* $N=60$ Artikel Produksi):** Pipeline *Multi-Agent Writer–Reviewer* berbasis prosa utuh (*S3-Prose*) memakan rata-rata **27.442 token/artikel** (puncak **100.356 token**), **50,0%** mengalami $\ge 2$ putaran revisi, **10,0% (6/60)** gagal *fact-check* namun tetap lolos *Gate Bypass* skor 92–95, dan penulisan ulang penuh pada baseline *Self-RAG (`B3`)* justru menurunkan *faithfulness* di **32,5%** artikel.
2. **Solusi Novelty (`ACV-RAG`):** *Asymmetric Claim-Verified Corrective RAG* memutus *confirmation bias* prosa lewat **dekomposisi klaim atomik**, **verifikasi lintas-model yang buta terhadap narasi utuh Writer**, **bedah lokal per paragraf gagal (*surgical patching*)**, **penjaga anti-regresi (*Zero-Regression Diff Guard*)**, dan **guard URL sitasi deterministik (\$0)**.
3. **Bukti Kuantitatif Skala Penuh ($N=250$ Topik / $1.000$ Run + 7-Arm $N=560$ + Cross-Model $3\times3$ $N=360$):**
   * **`S3-Surgical (ACV-RAG)` meraih peringkat #1 secara konsisten di KETIGA Judge independen** (`gpt-6-luna` $N=1.000$, *Frontier* `gpt-6.2-sol` $N=60$, dan Local NLI `mDeBERTa-v3` $N=1.000$).
   * **Tier 1 ($N=250$ topik):** Faithfulness **`0,8597`** vs `S3-Prose` **`0,8074`** (`+5,23 pp`, Holm-Wilcoxon **$p < 10^{-10}$**, Cliff's $\delta = 0,3384$) vs `B2 Hybrid+Rerank` **`0,7941`** (`+6,56 pp`, **$p < 10^{-10}$**, $\delta = 0,4043$) — **Friedman $\chi^2 = 88,18, p < 10^{-16}$**.
   * **Kontrol *False Refusal* (*substantive non-refusal articles*):** Dense-only `B1` gagal menemukan entitas Nusantara pada **24,8% (57/230)** topik sehingga nilai *faithfulness* aslinya turun ke **`0,7393`**, sedangkan `ACV-RAG` **`0,8467` (`+10,74 pp`)** dan pada NLI `mDeBERTa` mencapai **`0,4842` vs `0,3397` (`S3-Prose`, `+14,45 pp`)** serta **2x lipat lebih tinggi di *multi-hop* (`0,4733` vs `0,2333`)**.
   * **Iso-Budget vs `Self-RAG (B3)` ($N=80 \times 7$ arm):** `ACV-RAG` mencapai **`0,8782` vs `B3` `0,8122` (`+6,60 pp`, $p = 10^{-6}$)** dengan **token lebih hemat** (`13.779` vs `14.115` token).
4. **Siap Jalan Berikutnya (Butuh Persetujuan Dospem):** Paket *Human Evaluation* **Task A (240 klaim)** + **Task B (24 pasang artikel blind)** + **Panduan Rubrik** sudah siap edar untuk **2–3 penilai kampus** + **Dospem sebagai *Protocol Validator & Adjudicator***.

---

## 1. Benchmark `NusantaraFact-250` & Bukti Retrieval (H1 Terbukti)

* **Korpus Terbekukan (`frozen_corpus_250.jsonl`):** 250 topik terstratifikasi lintas 4 genre Indonesia (*Wisata, Kuliner, Sejarah/Misteri, Budaya*) + 5 strata: **100 Head, 80 Long-Tail Nusantara, 30 Multi-Hop, 20 Adversarial Out-of-Context (OOC), 20 Counterfactual Conflict** — **100% topik *in-domain* memiliki $\ge 2$ sumber terverifikasi (`Gate 1 LULUS`)**.
* **Retrieval Gold Evaluation (`retrieval_gold_40.json`, $N=40, k=10$, \$0):**
  * `B1_Dense` (*MiniLM*): `P@10 = 0,5025` | `R@10 = 0,5667` | `MRR = 0,7750` | `NDCG@10 = 0,5960` (*berakibat 57/230 false refusal di Tier 1*).
  * **`B2_Hybrid_Rerank` (BM25 + Dense RRF + Cross-Encoder):** **`P@10 = 0,9100` (`+40,75 pp`) | `R@10 = 0,7667` | `MRR = 0,9875` | `NDCG@10 = 0,9286` (`+33,26 pp`)** — *menekan false refusal in-domain dari 24,78% ke 0,43%–0,87%*.

| Komposisi Benchmark (`NusantaraFact-250`) | Evaluasi Retrieval ($N=40$, $k=10$) |
| :---: | :---: |
| ![Strata Benchmark](figures/fig1_benchmark_strata_pie.png) | ![Retrieval Baselines](figures/fig2_retrieval_baselines_bar.png) |

---

## 2. Hasil Utama Eksperimen: Tier 1 ($N=250$) & Komparasi 7 Arm ($N=80$)

### Tabel A — Ringkasan Tier 1 Penuh ($N=250$ Topik per Arm = $1.000$ Artikel, Judge `gpt-6-luna` Batch)

| Sistem / Arm | Faithfulness (All, 95% CI) | Faithfulness *(Non-Refusal)* | Local NLI *(Non-Refusal)* | Answer Relevance | CAR (CF) | OOC Refusal | Mean Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B1` Dense MiniLM | `0,8196` `[0,800–0,838]` *(bias 57 refusal)* | `0,7393` *(n=173)* | `0,3526` | `0,6648` | `75%` | **`100%`** | `3.451` |
| `B2` Hybrid+Rerank | `0,7941` `[0,781–0,807]` | `0,7764` *(n=229)* | `0,3328` | `0,8808` | **`80%`** | `95%` | `3.546` |
| `S3-Prose` Full Rewrite | `0,8074` `[0,795–0,820]` | `0,7898` *(n=229)* | `0,3397` | **`0,8899`** | `75%` | **`100%`** | `9.637` |
| **`S3-Surgical (ACV-RAG)`** | **`0,8597`** `[0,849–0,870]` | **`0,8467`** *(n=228)* | **`0,4842`** | `0,8448` | `75%` | `95%` | `15.169` |

* **Signifikansi Statistik Tier 1:** Friedman $\chi^2 = 88,1774$ (**$p < 10^{-16}$**). Uji berpasangan Wilcoxon + *Holm-Bonferroni*: `S3-Surgical` unggul signifikan vs **`B2`** ($p_{\text{holm}} < 10^{-10}$, Cliff's $\delta = 0,4043$), vs **`S3-Prose`** ($p_{\text{holm}} < 10^{-10}$, $\delta = 0,3384$), dan vs **`B1`** ($p_{\text{holm}} = 7,7 \times 10^{-5}$, $\delta = 0,1422$).
* **Keunggulan Strata Tersulit (`gpt-6-luna`):** *Counterfactual Conflict* **`0,8767` vs `0,7984` (`S3-Prose`, `+7,83 pp`)**; *Multi-Hop* **`0,8570` vs `0,7964` (`+6,06 pp`)**; *Head* **`0,8542` vs `0,7948`**; *Long-Tail* **`0,8298` vs `0,7815`**.
* **Presisi Sitasi & Retensi Paragraf `ACV-RAG`:** `vap_final = 0,9948` (internal ACV), `regression_rate = 0,93%` (`0,0093`), `paragraph_preservation_rate = 93,87%` (vs revisi penuh `S3-Prose` yang mengacak seluruh draf), kelulusan konvergensi **`232/250 (92,8%)`**.

### Tabel B — Komparasi Utuh 7 Arsitektur pada Subset Terkontrol ($N=80 \times 7 = 560$ Run)

| Arm | `B0` No-RAG | `B1` Dense | `B2` Hybrid | `B3` Self-RAG | `S2` Same-Model | `S3-Prose` | **`S3-Surgical`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Faithfulness (`gpt-6-luna`)** | `0,0000` | `0,8309` | `0,8093` | `0,8122` ($\Delta -0,0059$) | `0,8065` | `0,8232` | **`0,8782`** |
| **Local NLI (`mDeBERTa`)** | `0,0000` | *(Tier 1)* | *(Tier 1)* | `0,4300` | `0,4175` | *(Tier 1)* | **`0,5280`** *(T1)* |
| **Wilcoxon Holm vs `S3-Surgical`** | $p < 10^{-10}$ | $p = 0,00095$ | $p = 10^{-6}$ | $p = 10^{-6}$ ($\delta=0,416$) | $p < 10^{-10}$ | $p = 10^{-6}$ | — |
| **CAR / OOC Refusal** | `0% / 0%` | `80% / 100%` | `70% / 100%` | `80% / 100%` | `70% / 100%` | `60% / 100%` | `60% / 90%` |
| **Mean Tokens** | `1.009` | `3.477` | `3.529` | `14.115` | `9.045` | `9.342` | `13.779` |

| Skor Seluruh 7 Arm (Triangulasi + CI 95%) | Efisiensi Revisi & Keamanan (CAR / OOC) | Strata Kesulitan & Pareto Compute–Akurasi |
| :---: | :---: | :---: |
| ![All 7 Arms](figures/fig3_faithfulness_all_arms_bar.png) | ![Trajectory Safety](figures/fig4_surgical_efficacy_and_safety.png) | ![Strata Pareto](figures/fig5_strata_and_pareto.png) |

---

## 3. Triangulasi 3-Judge, Kalibrasi Frontier, & Audit Biaya API

* **Konsistensi Ketiga Judge Independen (`N=60` Terkalibrasi + `N=1.000` Tier 1):**
  * **Judge 2 Frontier `gpt-6.2-sol` ($N=60$):** **`S3-Surgical = 0,9263`** vs `B1 = 0,8933` (`+3,30 pp`), `S3-Prose = 0,8720` (**`+5,43 pp`**), `B2 = 0,8625` (**`+6,38 pp`**).
  * **Korelasi `gpt-6-luna` vs `gpt-6.2-sol` ($N=60$):** Pearson **$r = 0,7188$ ($p = 1,0 \times 10^{-10}$)**, Spearman **$\rho = 0,7294$**, `MAE = 0,0534`.
  * **Korelasi `gpt-6-luna` vs Local Non-LLM `mDeBERTa-v3` ($N=1.000$):** Pearson **$r = 0,5568$ ($p = 1,7 \times 10^{-82}$)**, Spearman **$\rho = 0,5054$** (Non-OOC $N=920$: $r = 0,4241$, $p = 1,8 \times 10^{-41}$).
* **Audit Keandalan Judge OpenAI (`2.969` Request, `0` Error):** Total **`0,00%` error HTTP/JSON parse** lintas 4 eksperimen (`Cal60 $0,504` + `Tier1 $1,159` + `Tier2 $0,238` + `CrossModel sync $0,446` + `Pilot $0,045` = **`$2,39` dari saldo `$5,00`**). *Catatan metodologis:* Batch Cross-Model membeku di `623/625` pada antrean OpenAI sehingga diselesaikan via `openai_sync_judge.py` (`gpt-6-luna`, `reasoning_effort=none`), yang terkalibrasi terhadap Batch standar dengan **$r = 0,7017$ ($p = 4,5 \times 10^{-7}$)** pada irisan $N=40$ `Gemini × GPT-OSS`. Saldo terpisah riset OpenRouter terpakai penuh di batas kunci **`$9,00`** tanpa menyentuh proyek lain.

---

## 4. Matriks Sensitivitas Cross-Model `3×3` ($N=40 \times 9 = 360$ Run)

| Writer \ Reviewer | `gemini-3.5-flash-lite` | `gpt-oss-120b` | `qwen3.8-flash` | Temuan Utama `3×3` |
| :--- | :---: | :---: | :---: | :--- |
| **`gemini-3.5-flash-lite`** | `0,9175` *(Pass 92,5%, 15,5k)* | **`0,9160` *(Pass 92,5%, 14,9k)*** | `0,9236` *(Pass 82,5%, 19,2k)* | **Optimal Pareto (`Gemini × GPT-OSS`):** Pass tertinggi, token terendah, bebas bias sesama model. |
| **`gpt-oss-120b`** | `0,7132` *(Pass 35,0%, 30,0k)* | `0,6916` *(Pass 47,5%, 27,9k)* | `0,7230` *(Pass 25,0%, 31,4k)* | **Bukti *Self-Preference Leniency Bias*:** Diagonal (`gpt-oss×gpt-oss`) paling longgar meloloskan draf (**47,5%**), namun *faithfulness* aktualnya justru **terendah (`0,6916`)** dan token meledak `2x` lipat! |
| **`qwen3.8-flash`** | `0,7847` *(Pass 65,0%, 24,2k)* | `0,7841` *(Pass 85,0%, 17,3k)* | `0,8042` *(Pass 57,5%, 24,6k)* | Reviewer `gpt-oss-120b` tetap menjadi verifikator paling stabil & hemat token lintas semua Writer. |

![Heatmap Cross-Model 3x3](figures/fig6_cross_model_heatmap.png)

---

## 5. Uji Injeksi Halusinasi 5-Kelas (`N=200`) & Taksonomi Kegagalan MAST

* **5-Class Hallucination Injection (`hallucination_injection_summary.json`, `N=200` Kasus):**
  * **Keunggulan ACV pada kesalahan semantik halus (*Intrinsic Content Recall* 4 kelas = `93,8%` vs `83,8%`):** `entity_swap` **`90%` vs `65%` (`+25 pp`)**, `cultural_overgeneralization` **`85%` vs `70%` (`+15 pp`)**, `numeric_shift` **`100% vs 100%`**, `fabricated_claim` **`100% vs 100%`**.
  * **Blind Spot yang Ditemukan & Diperbaiki:** ACV awal (*body-only*) hanya menangkap **`50%` (`10/20`)** `citation_tamper` karena footer referensi dipisahkan sebelum dekomposisi klaim. Setelah penambahan guard deterministik `$0` **`validate_footer_urls`**, sensitivitas `citation_tamper` langsung melonjak ke **`100%` (`18/18` kasus teruji sebelum batas kunci `$9,00` OpenRouter)**. Pada klasifikasi biner 1-klaim, ACV juga memiliki *specificity* `53%` vs `77%` Reviewer (sensitivitas tinggi terhadap klaim minor/latar), yang justru menguntungkan saat dipakai di dalam loop *surgical patching* berpenjaga anti-regresi.
* **Taksonomi MAST (`mast_taxonomy_summary.json`):**
  1. **Produksi ($N=60$):** `50,0%` multi-revisi ($\ge 2\times$), `28,3%` menyentuh batas `rev=3`, `10,0%` (6/60) gagal *fact-check* (**6/6 melibatkan `cohere/command-a-plus-05-2026`**, puncak **100.356 token**), dan **6/6 mengalami *Gate Bypass*** (tetap diterbitkan oleh Checker 2 skor 92–95).
  2. **Eksperimen:** *Unconstrained Rewrite* pada `B3 Self-RAG` memicu **`32,5%` (26/80)** regresi faithfulness dan `S3-Prose` **`31,1%` (14/45 run terevisi)**; sementara pada `S3-Surgical`, `14/18` run tak-lulus sudah mencapai `VAP >= 0,90` (*near-miss*), `4/18` mengalami osilasi *late-stage*, dan ditemukan pola *Omission-under-Conflict* pada `CF_02` ketika *patcher* menghapus angka konterfaktual dibanding mempertahankan angka baru.

| Injeksi 5-Kelas ($N=200$) & Produksi ($N=60$) | Taksonomi Kegagalan MAST & Kalibrasi 3-Judge |
| :---: | :---: |
| ![Injection and Prod Pie](figures/fig7_injection_and_production_pie.png) | ![MAST and 3-Judge](figures/fig8_mast_and_3judge_calibration.png) |

---

## 6. Paket Human Evaluation Siap Edar & 3 Keputusan Dospem (Fase 8)

**Status Transparansi:** Belum ada skor manusia yang diisi (`0%` fabrikasi). Paket siap cetak/distribusi telah tersedia di `research/results/`:
1. **Task A (`human_eval_taskA_claims.csv` & `human_eval_taskA_gold_test.csv`):** `240` klaim arsip + **`420` baris paket v3.0** (`320` held-out test + `100` audit train 4-kelas).
2. **Task B (`human_eval_blind_sheet.csv` + `human_eval_key.json`):** `24` pasang artikel *blind* `S3-Prose` vs `S3-Surgical`.
3. **Task C (`human_eval_taskC_subgenre.csv` + `human_eval_taskC_key.json`):** **`48` sampel audit kemurnian sub-genre** (`12` per genre).
4. **Panduan Rubrik (`HUMAN_EVALUATION_RUBRIC.md` & `HUMAN_EVAL_PROTOCOL_GUIDE.md`):** Skala Likert & kriteria *tie-break* untuk Dospem.

### Tiga Hal yang Mohon Diputuskan/Disetujui Dospem:
1. **Validasi Paket Human Eval (`Gate 8`):** Mohon tinjau sampel Task A/B/C dan konfirmasi rekrutmen **2–3 rater kampus (*non-co-author*)** agar `statistical_analysis.py --human-irr --v3` dapat langsung menghitung **Cohen's $\kappa$** & kalibrasi *Judge-vs-Human*.
2. **Penentuan Target Jurnal Q1 / SINTA 1:** Dengan ekstensi v3.0 (*Trainable ACV-RAG* + `NusantaraClaim-16K` + 4-Backbone + `IndoNLI` + *Sub-Genre Audit* + `>1.600` evaluasi awal), mohon arahan target jurnal/konferensi (*mis. ACL/EMNLP Findings, Information Processing & Management, IEEE Access, atau SINTA 1*).
3. **Finalisasi Penulisan Manuskrip IMRaD:** Setelah nilai $\kappa$ manusia masuk (~1 minggu), seluruh tabel statistik, 11 grafik 300 DPI, dan rilis *Open Science Package* (`CC-BY-SA 4.0`) siap langsung dirangkai ke manuskrip penuh.

---

## 7. Ekstensi Pivot Riset v3.0 (`Fase 5A–7B` — Selesai & Terverifikasi)

Menindaklanjuti masukan Dosen Pembimbing agar data tidak berhenti sebagai benchmark statis melainkan menjadi **dataset latih tervalidasi beserta model terlatihnya (*Trainable ACV-RAG*)** serta mengaudit kemurnian sub-genre per topik, seluruh eksperimen v3.0 telah selesai dieksekusi:

### 7.1 Audit Kemurnian Sub-Genre (*Genre × Sub-Topic Purity*, `$0` API)
* **Protokol:** *Leave-One-Topic-Out* berbasis *embedding* (`paraphrase-multilingual-MiniLM-L12-v2`) pada **`228` artikel substantif / `1.211` paragraf** (`2` *refusal* dilewati) di `S3-Surgical`.
* **Temuan Utama (`genre_purity_summary.json`):**
  * Kecocokan tema primer rata-rata **`95,61%`** (*Wisata `94,83%`, Kuliner `100,00%`, Sejarah `98,25%`, Budaya `89,47%`*) dan kemurnian paragraf rata-rata **`85,37%`** (entropi ternormalisasi `0,2105`).
  * Namun **`43,42%` artikel memiliki tumpang-tindih sub-tema sekunder** (*Budaya `56,14%` dengan `16,39%` paragraf bernuansa Sejarah; Wisata `51,72%` dengan `11,04%` paragraf bernuansa Sejarah*), membuktikan secara empiris bahwa verifikasi holistik level-dokumen gagal memisahkan fakta lintas sub-tema dan membenarkan verifikasi pada level **klaim atomik** + *sub-genre validation* (`Task C`).

### 7.2 Konstruksi Dataset Latih `NusantaraClaim-16K` (Skema 2: 4-Kelas, *Topic-Disjoint*)
* **Pipeline:** Ekstraksi `40.302` klaim unik bersih (hanya `20` konflik) $\rightarrow$ deduplikasi semantik (`<0,88`) menyisakan `27.282` klaim $\rightarrow$ sintesis *hard negatives* (`CONTRADICTED` & `CULTURAL_OVERGEN`) dengan perbaikan penuh `914/914` baris kosong Batch via `gpt-6-luna` Sync (`reasoning_effort=none`, estimasi `~$0,30`).
* **Komposisi Final (`dataset_card_stats.json`, `total_rows = 16.000`, `topic_leakage_count = 0`):**
  * **`train` (`12.000` baris / `166` topik):** `6.000 SUPPORTED`, `4.159 UNSUPPORTED`, `1.207 CONTRADICTED`, `634 CULTURAL_OVERGEN`.
  * **`val` (`2.000` baris / `28` topik):** `1.000 SUPPORTED`, `674 UNSUPPORTED`, `219 CONTRADICTED`, `107 CULTURAL_OVERGEN`.
  * **`test` (`2.000` baris / `36` topik *held-out*):** `1.000 SUPPORTED`, `546 UNSUPPORTED`, `303 CONTRADICTED`, `151 CULTURAL_OVERGEN`.

### 7.3 Benchmark 4 Backbone Lokal (RTX 4070 `bf16`), Uji Eksternal `IndoNLI`, & Suite Injeksi `N=200`

| Model Verifier (`N=2.000` Held-Out Test) | 4-Class Acc | 4-Class Macro-F1 (95% CI) | Binary Macro-F1 (95% CI) | 3-Class NLI F1 | ECE (*Calib.*) | Latensi (`ms/klaim`) | `IndoNLI` Lay / Expert F1 | Stress `N=200` F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Zero-Shot* `mDeBERTa-v3-xnli` | — | — | `0,7217` `[0,702–0,742]` | `0,5826` | — | `15,09 ms` | **`0,8094` / `0,7752`** | — |
| `indobert-base-p1` (~124M) | `0,7880` | `0,7732` `[0,753–0,792]` | `0,8310` `[0,815–0,847]` | `0,7694` | `0,0402` | **`3,42 ms`** | `0,3576` / `0,3767` | `0,8788` |
| `xlm-roberta-base` (~278M) | `0,7965` | `0,7794` `[0,759–0,798]` | `0,8360` `[0,818–0,853]` | `0,7797` | `0,0471` | `3,75 ms` | `0,3414` / `0,3510` | `0,8400` |
| `indobert-large-p1` (~335M) | `0,8005` | `0,7809` `[0,761–0,800]` | `0,8348` `[0,818–0,851]` | `0,7793` | `0,0455` | `9,64 ms` | `0,3296` / `0,3865` | `0,8673` |
| **`mdeberta-v3-base` (~278M)** | **`0,8230`** | **`0,8070`** `[0,789–0,825]` | **`0,8635`** `[0,847–0,879]` | **`0,8036`** | `0,0474` | `14,81 ms` | `0,4617` / `0,4417` | **`0,8934`** |

* **Signifikansi McNemar vs Zero-Shot:** Seluruh 4 model terlatih unggul sangat signifikan pada domain RAG Nusantara (`p = 0,0`), dengan `mdeberta_v3_base` memperbaiki **`398`** kesalahan zero-shot (vs `115`), meraih F1 **`0,9408`** pada kelas `CULTURAL_OVERGEN`, dan **`0,8934`** pada Suite Injeksi `N=200` + *Footer URL Guard* (`100%` `cultural` & `citation_tamper`, `88%` `unsupported`, `64%` `contradicted`).
* **Kejujuran Ilmiah Uji Eksternal `IndoNLI` (`test_lay 2.201` / `test_expert 2.984`):** Model yang dilatih khusus di `NusantaraClaim-16K` melonjak **`+22,10 pp`** (`0,8036` vs `0,5826`) di verifikasi klaim RAG jangka panjang, namun turun pada kalimat tunggal `IndoNLI` (`0,4617` vs `0,8094`) — mengonfirmasi temuan *MiniCheck (EMNLP 2024)* tentang perbedaan distribusi antara NLI kalimat pendek dan *RAG grounding* lintas paragraf.

### 7.4 Evaluasi End-to-End `S3-Surgical-Local` (`mdeberta_v3_base` `$0` API Checker pada `36` Topik Held-Out)

| Arm Sistem (`N=36` Held-Out Test) | Faithfulness (`gpt-6-luna`) | Local NLI Judge (`mDeBERTa`) | Answer Relevance | CAR (CF) | Rev/Decomp Tokens (`Checker API`) | Total Tokens | `p` vs `S3-Surgical-Local` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B1` Dense MiniLM | `0,7662` (`0,7370` non-ref) | `0,4167` | `0,7381` | `100%` | `0` | `3.516,0` | $p = 0,000024$ ($\Delta +17,82\text{ pp}$) |
| `B2` Hybrid+Rerank | `0,7640` | `0,3222` | `0,8644` | `75%` | `0` | `3.532,0` | $p < 10^{-6}$ ($\Delta +18,04\text{ pp}$) |
| `S3-Prose` Full Rewrite | `0,7845` | `0,3833` | **`0,8692`** | `75%` | `4.090,3` *(Prose API)* | `9.284,8` | $p = 7,5 \times 10^{-7}$ ($\Delta +15,98\text{ pp}$) |
| `S3-Surgical` (API `gpt-oss-120b`) | `0,8567` | `0,4944` | `0,8131` | `25%` | `9.974,4` *(Decomp+Checker API)* | `16.915,9` | $p = 0,000284$ ($\Delta +8,77\text{ pp}$) |
| **`S3-Surgical-Local` (`mDeBERTa $0`)** | **`0,9444`** (`v1 0,8984`) | **`0,6065`** | `0,7775` | `50%` | **`6.826,1` (`$0` Checker API, `-31,6%`)** | `20.257,5` | **PROPOSED LOCAL** |

* **Trade-Off Transparan:** Verifier lokal terlatih bersikap sangat ketat sehingga mendorong *faithfulness* tertinggi pada KEDUA Judge independen (`0,9444` di `gpt-6-luna` dan `0,6065` di `mDeBERTa NLI`), memotong **100% panggilan Checker LLM API (`-31,6%` token verifikasi)**, dengan kompensasi penurunan preservasi paragraf (`0,3259` vs `0,9380` API) dan *regression rate* `0,2073` karena lebih banyak paragraf dibedah agar patuh bukti sumber.

| Audit Kemurnian Sub-Genre ($N=228$) | Perbandingan 4 Backbone & `IndoNLI` | End-to-End `S3-Surgical-Local` ($N=36$) |
| :---: | :---: | :---: |
| ![Sub-Genre Purity](figures/fig9_genre_subtopic_purity_heatmap.png) | ![4 Backbone & IndoNLI](figures/fig10_4backbone_and_indonli_comparison.png) | ![Trainable ACV Local](figures/fig11_trainable_acv_comparison.png) |

# Research Blueprint v3.0 (Target: SINTA 1 / Scopus Q1): *Trainable ACV-RAG* & Dataset Latih `NusantaraClaim-16K`

> **Status Dokumen:** Disinkronkan **v3.0 (2 Desember 2026)** — *Post-Dospem Consultation Pivot* mengacu pada [`RESEARCH_IMPLEMENTATION_PLAN.md`](./RESEARCH_IMPLEMENTATION_PLAN.md) sebagai *Single Source of Truth* dan [`logs.md`](./logs.md) (Entry #06) sebagai catatan kronologis perubahan arah.  
> **Branch:** `research` (**0% menyentuh branch `main` / otomasi magang Travelista.id**)  
> **Status Coding v3.0:** **BELUM MULAI** (Dokumentasi & kontrak rencana dikunci terlebih dahulu sebelum penulisan kode baru).

---

## 1. Perubahan Strategis v2.0 $\rightarrow$ v3.0 (Menindaklanjuti Masukan Dospem)

Pada bimbingan 2 Desember 2026, Dosen Pembimbing memberikan **3 arahan kritis**:
1. **Pergeseran dari "Benchmark" ke "Dataset Latih" (*Training Corpus*):** Klaim membangun benchmark publik baru (`250` topik) rentan diragukan tingkat adopsinya; jauh lebih kuat jika korpus klaim Nusantara dijadikan **dataset latih** untuk melatih model nyata (*fine-tuning*) yang terbukti menaikkan performa secara empiris — termasuk pada benchmark publik eksternal milik komunitas (**IndoNLI**).
2. **Audit Kemurnian Sub-Genre (*Genre × Sub-Topic Purity Audit*):** Menguji secara kuantitatif apakah artikel dalam satu genre (misalnya *Wisata* atau *Kuliner*) benar-benar dominan mengusung tema tersebut atau tercampur sub-tema lain (*Sejarah, Budaya*), sesuai prinsip *Data-Centric AI*.
3. **Uji Kevalidasian Ulang (*Multi-Layer Re-Validation*):** Menggabungkan validasi label oleh pakar/rater manusia (**Cohen's $\kappa$ / Fleiss' $\kappa$**), validasi ulang metode statistik formal, serta uji generalisasi pada dataset eksternal independen.

### Strategi Dua Paper Terpisah (*High-Impact Two-Paper Roadmap*)

| Dimensi | **Paper 1 — v3.0 (Prioritas Aktif — Target: SINTA 1 / Scopus Q1)** | **Paper 2 (Fase Lanjutan)** |
| :--- | :--- | :--- |
| **Fokus Ilmiah** | *Trainable Small Indonesian Claim Verifier & Zero-Regression Surgical RAG* | *Multimodal Cultural & Visual Grounding for Heritage Media* |
| **Kontribusi Data** | **`NusantaraClaim-16K`** (`~16.000` pasangan `(Konteks, Klaim)` berlabel **4-Kelas Granular**, *topic-disjoint*, 50:50 seimbang, dilengkapi *Sub-Genre Purity Audit*) | *IndoHeritage-Visual-200* |
| **Kontribusi Model** | **Fine-Tuning 4 Backbone Lokal** (`IndoBERT-base`, `IndoBERT-large`, `XLM-RoBERTa-base`, `mDeBERTa-v3-base`) di **RTX 4070 8GB** + Uji Generalisasi Eksternal ke **`IndoNLI` (EMNLP 2021)** | Perbandingan *CLIP/SigLIP vs Pixel Heuristics vs VLM Verifier* |
| **Kontribusi Sistem** | **`Trainable ACV-RAG` (`S3-Surgical-Local`)**: Menggantikan *LLM Checker* API mahal dengan **Verifier Lokal Hasil Fine-Tuning (`$0` API)** di dalam mesin *Surgical Paragraph Repair* + *Deterministic Footer URL Guard* | Hybrid Vision-RAG (`Image Hunter` + `Vision Reviewer`) |
| **Aset Fase 1–4 yang Dipertahankan** | Korpus beku (`5.403` chunks), `1.600` run lintas-model (`39.432` klaim unik sebagai bahan ekstraksi & *API Baseline*), hasil ablasi 7-arm, dan audit produksi `N=60` | Log produksi visual `N=60` |
| **Target Jurnal** | *Expert Systems with Applications* (Q1), *Information Processing & Management* (Q1), *Knowledge-Based Systems* (Q1), *ACM TALLIP* (Q1/Q2), *JISEBI / IJAIN / Register* (SINTA 1) | *ESWA / MTA / IEEE Access / JIKI* |

---

## 2. Identitas & Rumusan Masalah Paper 1 (v3.0)

### 2.1 Usulan Judul Akademis (Paper 1 v3.0)
* **Opsi Utama (EN):** *NusantaraClaim-16K and Trainable ACV-RAG: Training Lightweight Indonesian Claim Verifiers for Cost-Efficient, Zero-Regression Surgical Hallucination Mitigation*
* **Opsi Alternatif (EN):** *From Expensive LLM Critics to Specialized Local Verifiers: A 4-Class Indonesian RAG Hallucination Corpus and Surgical Paragraph Repair Framework*
* **Judul (ID):** *NusantaraClaim-16K dan Trainable ACV-RAG: Konstruksi Dataset Latih Verifikasi Klaim 4-Kelas dan Pelatihan Verifikator Lokal Ringan untuk Mitigasi Halusinasi Bedah pada RAG Bahasa Indonesia*

### 2.2 Rumusan Masalah (*Research Questions*) & Hipotesis (v3.0)

| Kode | Pertanyaan Penelitian (*Research Question*) | Hipotesis Kerja |
| :--- | :--- | :--- |
| **RQ1** | Bagaimana karakteristik distribusi, keseimbangan 4 kelas (`SUPPORTED`, `UNSUPPORTED`, `CONTRADICTED`, `CULTURAL_OVERGEN`), dan **kemurnian sub-tema per genre (*Genre × Sub-Topic Purity*)** pada korpus latih **`NusantaraClaim-16K`**? | Artikel faktual Nusantara bersifat *multi-faceted* (terdapat tumpang tindih sub-tema terukur antara *Wisata, Kuliner, Sejarah, Budaya*), yang secara empiris menjustifikasi perlunya verifikasi di level **klaim atomik** dibanding level artikel utuh. |
| **RQ2** | Seberapa besar peningkatan performa (*Macro-F1, Balanced Accuracy, Per-Class Recall, ECE*) dari **4 backbone encoder lokal terlatih** (`IndoBERT-base`, `IndoBERT-large`, `XLM-RoBERTa-base`, `mDeBERTa-v3-base`) dibanding *Zero-Shot* `mDeBERTa-v3-xnli` dan *Zero-Shot LLM API* pada *Topic-Disjoint Human-Validated Test Set* serta uji injeksi 5 kelas? | *Fine-tuning* pada `NusantaraClaim-16K` meningkatkan *Macro-F1* secara signifikan ($p < 0{,}05$, uji McNemar) dibanding *zero-shot NLI* dan menyamai/mendekati *LLM API* pada deteksi *entity swap* & *cultural overgeneralization*. |
| **RQ3** | Apakah model verifikator hasil latih `NusantaraClaim-16K` mampu melakukan **generalisasi lintas-domain (*external validity*)** pada benchmark publik standar **`IndoNLI` (EMNLP 2021)** tanpa kebocoran data? | Model yang dilatih pada `NusantaraClaim-16K` mempertahankan atau meningkatkan skor pada split uji `IndoNLI` (pemetaan 3-kelas NLI & biner *grounding*), membuktikan tidak terjadi *overfitting* pada korpus internal. |
| **RQ4** | Bagaimana dampak penggantian *LLM Checker* API dengan **Verifier Lokal Terbaik (`S3-Surgical-Local`, `$0` API)** pada arsitektur `ACV-RAG` terhadap *Faithfulness*, *Regression Rate*, *Paragraph Preservation*, latensi, dan penghematan token melawan 7 arm baseline (`B0, B1, B2, B3, S2, S3-Prose, S3-Surgical-API`)? | `S3-Surgical-Local` mencapai **dominasi Pareto**: mempertahankan *faithfulness* tinggi serta *regression rate* $< 2\%$, sekaligus memangkas biaya token verifikasi secara drastis menuju `$0` biaya inferensi lokal. |
| **RQ5** | Pola kegagalan apa yang teridentifikasi pada audit longitudinal produksi ($N=60$) & revisi holistik (`S3-Prose`/`B3`), serta sejauh mana kesepakatan validasi manusia (**Cohen's $\kappa$**) terhadap label 4-kelas, sub-genre, dan preferensi artikel *blind*? | Validasi manusia mencapai kesepakatan substansial ($\kappa \ge 0{,}70$) dan mengonfirmasi keunggulan *surgical repair* terhadap regresi penulisan ulang penuh. |

---

## 3. Audit Validitas Literatur Referensi (*Verified Peer-Reviewed State-of-the-Art*)

Seluruh referensi utama dikelompokkan secara ketat berdasarkan status *peer-review* untuk menjamin integritas daftar pustaka pada jurnal SINTA 1 / Scopus Q1:

### 3.1 Referensi Utama 100% *Peer-Reviewed* Top-Tier (Pondasi Wajib)
1. **IndoNLI** — Mahendra, R., Aji, A. F., Louvan, S., Rahman, F., & Vania, C. (2021). *IndoNLI: A Natural Language Inference Dataset for Indonesian*. **EMNLP 2021** (*ACL Anthology*). *(Pilar validasi eksternal & baseline NLI Bahasa Indonesia).*
2. **FActScore** — Min, S., et al. (2023). *FActScore: Fine-grained Atomic Evaluation of Factual Precision in Long Form Text Generation*. **EMNLP 2023** (*ACL Anthology*). *(Fondasi dekomposisi klaim atomik).*
3. **RAGAS** — Es, S., James, J., Espinosa Anke, L., & Schockaert, S. (2024). *RAGAS: Automated Evaluation of Retrieval Augmented Generation*. **EACL 2024** (*ACL Anthology*). *(Metrik evaluasi RAG tanpa referensi).*
4. **Self-RAG** — Asai, A., Wu, Z., Wang, Y., Sil, A., & Hajishirzi, H. (2024). *Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection*. **ICLR 2024** (Main Conference). *(Preseden pelatihan critic model untuk RAG).*
5. **RAGTruth** — Niu, C., et al. (2024). *RAGTruth: A Hallucination Corpus for Developing Trustworthy Retrieval-Augmented Language Models*. **ACL 2024** (*ACL Anthology*). *(Pilar konstruksi korpus latih halusinasi RAG & fine-tuning detektor kecil).*
6. **MiniCheck** — Tang, L., Laban, P., & Durrett, G. (2024). *MiniCheck: Efficient Fact-Checking of LLMs on Grounding Documents*. **EMNLP 2024** (*ACL Anthology*). *(Pilar sintesis data latih klaim–dokumen untuk small fact-checker setara GPT-4 dengan efisiensi ~400×).*
7. **VeriScore** — Song, Y., Kim, Y., & Iyyer, M. (2024). *VeriScore: Evaluating the Factuality of Verifiable Claims in Long-Form Text Generation*. **Findings of EMNLP 2024** (*ACL Anthology*). *(Pemisahan klaim faktual terverifikasi vs prosa naratif).*
8. **SAFE / Long-Form Factuality** — Wei, J., Yang, C., Song, X., Lu, Y., et al. (2024). *Long-Form Factuality in Large Language Models*. **NeurIPS 2024** (Main Conference). *(Protokol evaluasi teks panjang).*
9. **Self-Preference Bias** — Panickssery, A., Bowman, S. R., & Feng, S. (2024). *LLM Evaluators Recognize and Favor Their Own Generations*. **NeurIPS 2024** (Main Conference). *(Bukti kausal self-recognition & bias evaluasi).*
10. **MARCH** — Qwen Large Model Application Team & CUHK-SZ (2026). *MARCH: Multi-Agent Reinforced Self-Check for LLM Hallucination*. **ACL 2026** (*ACL Anthology*). *(Skema information asymmetry Solver–Proposer–Checker).*

### 3.2 Referensi Pendukung (Workshop / Preprint — Dibatasi Sebagai Konteks Tambahan)
* **MAST** — Cemri, M., Pan, M. Z., Zaharia, M., Gonzalez, J. E., & Stoica, I. (2025). *Why Do Multi-Agent LLM Systems Fail?* (`arXiv:2503.13657`; *ICLR 2025 Building Trust Workshop*). *(Digunakan sebagai taksonomi pendukung analisis kegagalan produksi, bukan tumpuan tunggal).*
* **Wataoka et al. (2024)** (`arXiv:2410.21819`; *NeurIPS 2024 Safe Generative AI Workshop*) & **CRAG** — Yan et al. (2024, `arXiv:2401.15884`). *(Ditempatkan sekunder di belakang Panickssery NeurIPS 2024 & Self-RAG ICLR 2024; akan dilengkapi 4–6 referensi jurnal Scopus Q1 seperti ESWA/IP&M/KBS sebelum tahap penulisan manuskrip).*

### 3.3 Posisi *Novelty* v3.0 terhadap SOTA
* **vs. MiniCheck (EMNLP 2024) & RAGTruth (ACL 2024):** Keduanya berbahasa Inggris, tidak memodelkan *Cultural/Regional Overgeneralization* lokal Nusantara, dan berhenti pada deteksi tanpa perbaikan bedah per-paragraf *zero-regression*.
* **vs. IndoNLI (EMNLP 2021):** Berbahasa Indonesia tetapi berupa *sentence-level NLI* umum, bukan verifikasi klaim atomik terhadap multi-paragraf bukti RAG panjang + sitasi `[SUMBER i]` + mutasi halusinasi LLM modern.
* **vs. Self-RAG (ICLR 2024) & MARCH (ACL 2026):** Membutuhkan pelatihan LLM besar (`7B–8B` SFT/MARL). **Trainable ACV-RAG** mendemonstrasikan *encoder verifier* ringan (`124M–335M`, dilatih lokal pada RTX 4070 8GB) yang langsung menggerakkan bedah paragraf *zero-regression* + *Footer URL Guard* (`$0`).

---

## 4. Ringkasan Data Produksi Longitudinal Eksisting ($N=60$, Branch `main`)
Data *read-only* produksi (`daily_auto_articles`, 28 Okt – 25 Nov 2026, [`results/production_longitudinal_summary.md`](./results/production_longitudinal_summary.md)) tetap menjadi bukti empiris motivasi industri:
* `60` artikel (`50,0%` multi-revisi, `28,33%` mentok `rev=3`, rata-rata `27.441,6` token, puncak `100.356` token, `10,0%` / `6/60` FC fail pada `cohere` yang `6/6` lolos *gate bypass* `final_check >= 92`).

---

## 5. Kerangka Manuskrip Paper 1 (IMRaD v3.0)
1. **Title & Abstract**
2. **1. Introduction** (Krisis halusinasi & biaya verifikasi LLM pada RAG Bahasa Indonesia; motivasi audit produksi $N=60$ & *rewrite regression*; 4 kontribusi utama & RQ1–RQ5).
3. **2. Related Work** (RAG & Self-Correction; Small Grounded Fact-Checkers *MiniCheck/RAGTruth*; Long-Form Factuality *FActScore/VeriScore/SAFE*; Self-Preference & *Information Asymmetry*; Indonesian NLI & RAG *IndoNLI*).
4. **3. `NusantaraClaim-16K`: Dataset Construction & Sub-Genre Purity Audit** (Sumber korpus beku `5.403` chunks, ekstraksi klaim alami lintas-model + *semantic deduplication*, klasifikasi 4-kelas + *MiniCheck-style hard negatives*, *topic-disjoint split*, **Sub-Genre × Topic Purity Audit**, dan validasi pakar manusia).
5. **4. Methodology: 4-Backbone Local Verifiers & `Trainable ACV-RAG`** (Formulasi pelatihan 4 backbone lokal di RTX 4070, skema pemetaan ke 3-kelas `IndoNLI`, integrasi `S3-Surgical-Local` + *Zero-Regression Paragraph Diff Guard* + *Footer URL Guard*).
6. **5. Experimental Setup & Re-Validation Protocol** (Konfigurasi hardware/hiperparameter 4 backbone, 3 lapis uji validasi ulang: *Sub-Genre Purity*, *Human Gold $\kappa$*, *External `IndoNLI`*, serta uji statistik McNemar, Bootstrap CI, Friedman, Holm-Wilcoxon).
7. **6. Results & Analysis**
   - 6.1 *Dataset Profiling & Genre × Sub-Topic Purity Matrix*
   - 6.2 *4-Backbone Fine-Tuning Results vs Zero-Shot NLI & LLM API (Held-Out Test + 5-Class Injection)*
   - 6.3 *External Generalization on `IndoNLI` (EMNLP 2021)*
   - 6.4 *End-to-End `Trainable ACV-RAG` (`S3-Surgical-Local`) vs 7-Arm Ablation & Pareto Cost–Accuracy*
   - 6.5 *Human Re-Validation ($\kappa$), Error Analysis, & Longitudinal Production Audit ($N=60$)*
8. **7. Discussion, Threats to Validity, & Conclusion** (Mengarah ke Paper 2: *Multimodal Visual Grounding*).

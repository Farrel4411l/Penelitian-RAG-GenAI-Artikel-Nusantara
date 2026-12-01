# Research Blueprint (Beyond SINTA 1 / Scopus Q1): Paper 1 & Paper 2 Master Framing

> **Status Dokumen:** Disinkronkan v2.0 (27 November 2026) — mengacu pada [`RESEARCH_IMPLEMENTATION_PLAN.md`](./RESEARCH_IMPLEMENTATION_PLAN.md) sebagai *Single Source of Truth* dan [`logs.md`](./logs.md) sebagai catatan kronologis keputusan riset.  
> **Branch:** `research` (**0% menyentuh branch `main` / otomasi magang Travelista.id**)

---

## 1. Strategi Dua Paper Terpisah (*High-Impact Two-Paper Roadmap*)

Dari satu ekosistem rekayasa (`GenAI-trusted-article-writer` / `Travelista.id`), penelitian dipecah menjadi **2 publikasi independen yang sama-sama tajam dan mendalam**:

| Dimensi | **Paper 1 (Prioritas Aktif — Target: Scopus Q1 / SINTA 1)** | **Paper 2 (Fase Lanjutan — Target: SINTA 1 / Scopus Q1–Q2)** |
| :--- | :--- | :--- |
| **Fokus Ilmiah** | *Textual Long-Form Hallucination Mitigation & Attribution* | *Multimodal Cultural & Visual Grounding for Heritage Media* |
| **Metode Usulan** | **ACV-RAG**: *Asymmetric Claim-Verified Corrective RAG with Surgical Patching & Zero-Regression Guard* | *Hybrid Vision-RAG (`Image Hunter`) + Multimodal Visual Fact-Checker (`Agent Vision Reviewer`)* |
| **Dataset / Benchmark** | **`NusantaraFact-250`** (250 topik, 5 strata termasuk *Long-Tail* & *Counterfactual Context-Conflict*, rilis terbuka `CC-BY-SA 4.0`) | *IndoHeritage-Visual-200* (150–200 pasangan teks–gambar warisan budaya berlabel 4 kelas korupsi visual) |
| **Studi Empiris Tambahan** | **MAST Longitudinal Failure Analysis** pada 60 artikel produksi nyata Travelista.id | Audit produksi visual 16:9 WebP & perbandingan *CLIP/SigLIP vs Pixel Heuristics vs VLM Verifier* |
| **Target Jurnal** | *Expert Systems with Applications* (Q1), *Information Processing & Management* (Q1), *Knowledge-Based Systems* (Q1), *ACM TALLIP* (Q1/Q2), *JISEBI / IJAIN / Register* (SINTA 1) | *Expert Systems with Applications* (Q1), *Multimedia Tools & Applications* (Q1/Q2), *IEEE Access* (Q1/Q2), *JIKI / Register* (SINTA 1) |

---

## 2. Identitas & Rumusan Masalah Paper 1

### 2.1 Usulan Judul Akademis (Paper 1)
* **Opsi Utama (EN):** *ACV-RAG: Information-Asymmetric Claim-Level Cross-Model Verification and Surgical Patching for Hallucination Mitigation in Indonesian Long-Form Journalism*
* **Opsi Alternatif (EN):** *Breaking Confirmation Bias and Rewrite Regression in Multi-Agent RAG: An Empirical Study and Benchmark for Indonesian Long-Form Content Generation*
* **Judul (ID):** *ACV-RAG: Verifikasi Lintas-Model Asimetris Berbasis Klaim dan Perbaikan Bedah Lokal untuk Mitigasi Halusinasi pada Generasi Artikel Panjang Berbahasa Indonesia*

### 2.2 Rumusan Masalah (*Research Questions*) & Hipotesis

| Kode | Pertanyaan Penelitian (*Research Question*) | Hipotesis Kerja |
| :--- | :--- | :--- |
| **RQ1** | Sejauh mana **ACV-RAG (`S3-Surgical`)** meningkatkan *Verifiable Atomic Precision (VAP)*, *Inline Citation Attribution*, dan *Context Adherence Rate (CAR)* dibanding baseline non-agentic modern (`B1` Dense RAG, `B2` Hybrid+Reranker), *iso-budget voting* (`B3`), *Same-Model* (`S2`), dan *Full-Prose Multi-Agent* (`S3-Prose`) pada 250 topik terstratifikasi (`NusantaraFact-250`)? | `S3-Surgical` melampaui seluruh baseline secara signifikan (*p < 0.05*), terutama pada strata *Long-Tail Nusantara*, *Multi-Hop*, dan *Counterfactual Context-Conflict*. |
| **RQ2** | Apakah **Information-Asymmetric Claim Verification + Surgical Patching** secara signifikan menurunkan *Regression Rate* dan biaya token revisi dibanding *Full-Prose Rewrite* (`S3-Prose`), serta berapa *Precision/Recall/F1* Checker pada 5 kategori halusinasi sintetis (termasuk *Cultural/Regional Over-generalization*)? | `S3-Surgical` meningkatkan efisiensi perbaikan per 1.000 token (*SEE*) dan menekan *Regression Rate* mendekati 0% dibanding penulisan ulang penuh. |
| **RQ3** | Bagaimana efek pasangan model lintas-keluarga (*Cross-Model*: `Gemini Flash`, `Cohere Command A+`, `Groq GPT-OSS 120B`) vs model sejenis (*Same-Model*) terhadap *self-preference bias*, *over-rejection*, dan tingkat konvergensi? | Pasangan lintas-model mengurangi *self-approval bias*, namun memiliki karakteristik sensitivitas penolakan yang berbeda nyata antar keluarga model. |
| **RQ4** | Pola kegagalan sistemik apa saja (mengacu taksonomi **MAST**) yang muncul pada deployment otonom longitudinal ($N=60$ artikel nyata Travelista.id), dan bagaimana *trade-off* kualitas–biaya–latensinya (*Pareto Frontier*)? | Analisis MAST mengungkap kegagalan nyata (*truncation*, kebocoran aksara lintas-bahasa, *topic drift*, *over-strict rejection*) yang dapat dimitigasi oleh lapisan *guardrail* deterministik + *surgical patching*. |

---

## 3. Posisi terhadap Literatur (*State-of-the-Art Positioning* 2024–2026)

1. **Standard & Corrective RAG:** Lewis et al. (2020); **CRAG** (Yan et al., 2024); **Self-RAG** (Asai et al., 2024) — mengatasi retrieval buta, tetapi rentan misclassification evaluator dan latensi tinggi.
2. **Long-Form Factuality & Attribution:** **FActScore** (Min et al., 2023); **RAGAS** (Es et al., 2024); **SAFE** (Wei et al., Google DeepMind 2024); **VeriScore** (Song et al., 2024) — menegaskan perlunya evaluasi berbasis klaim atomik dan pemisahan klaim faktual terverifikasi vs prosa naratif non-verifiable.
3. **Self-Preference Bias & Information Asymmetry:** **Panickssery, Bowman, & Feng (NeurIPS 2024)**; **Wataoka, Takahashi, & Ri (2025)**; **MARCH (2025/2026)** — membuktikan bahwa LLM mengenali/memihak teksnya sendiri dan bahwa menyembunyikan prosa utuh generator dari verifier (*information asymmetry*) mematahkan *confirmation bias*.
4. **Multi-Agent Failure Modes:** **MAST** (Cemri, Zaharia, Stoica et al., UC Berkeley 2025) & analisis kelemahan *Multi-Agent Debate* (*"Talk Isn't Always Cheap"*) — mengungkap tingkat kegagalan 41%–86,7% dan fenomena *negative ROI* vs *single-agent voting* pada anggaran komputasi setara.
5. **Indonesian RAG & Cultural Grounding:** Literatur Indo-RAG 2024–2026 mengidentifikasi halusinasi khas berupa *cultural/regional over-generalization* serta kelangkaan benchmark publik untuk jurnalisme panjang Bahasa Indonesia.

---

## 4. Ringkasan Data Produksi Longitudinal Eksisting ($N=60$, Branch `main`)

Data produksi nyata dari Supabase `daily_auto_articles` (28 Okt – 25 Nov 2026, diekspor *read-only* di [`results/production_longitudinal_summary.md`](./results/production_longitudinal_summary.md)) digunakan secara sah pada **Section 4.X: Longitudinal Field Study & MAST Failure Analysis**:
* **Volume:** 60 artikel across 4 genre (*Kuliner*: 15, *Budaya*: 13, *Sejarah*: 17, *Wisata*: 15) + **4.824 chunks** di `pgvector`.
* **Checker 1 Convergence Rate:** **54/60 (90,00%)** (*First-Pass*: 30/60 = 50,0%; Iterasi 2: 13/60; Iterasi 3: 11/60; Gagal: 6/60).
* **Temuan Kritis Antar-Model:** 5 dari 6 kegagalan terjadi pada pasangan `gemini-3.5-flash` $\rightarrow$ `cohere/command-a-plus-05-2026` (83,9% lulus, rata-rata 245,8 dtk), sementara `gemini-3.5-flash` $\rightarrow$ `groq/openai/gpt-oss-120b` lulus **12/12 (100%)** dalam rata-rata 1,50 iterasi (144,9 dtk).
* **Konsumsi Token Rata-Rata Produksi (`S3-Prose`):** ~27.442 token/artikel (`writer`: 10.517, `reviewer`: 11.286, `grader`: 1.550, `final_checker`: 4.089) — menjadi bukti empiris urgensi **Surgical Patching** untuk memangkas pemborosan token *full rewrite*.

---

## 5. Kerangka Penulisan Manuskrip Paper 1 (IMRaD)

1. **Title & Abstract**
2. **1. Introduction** (Urgensi jurnalisme panjang Bahasa Indonesia, risiko halusinasi budaya/sejarah, masalah *bias* & *rewrite bloat* Multi-Agent RAG, 4 kontribusi utama & RQ1–RQ4).
3. **2. Related Work** (RAG/CRAG, Long-Form Factuality & VeriScore, Self-Preference Bias & MARCH, MAST Multi-Agent Failures, Indonesian NLP/RAG).
4. **3. Proposed Methodology: ACV-RAG & `NusantaraFact-250`** (Arsitektur 5 tahap + Pseudocode Algoritma 1, formulasi metrik `VAP`, `SEE`, `RR`, `CAR`, konstruksi korpus 250 topik + *Frozen Snapshot*).
5. **4. Experimental Setup** (*Two-Tier* arms `B0–B3`, `S2`, `S3-Prose`, `S3-Surgical`, *Dual-Judge* `OpenAI Batch` + `mDeBERTa-v3-xnli`, protokol *Human Micro-Annotation* & *Adjudicator*, uji statistik).
6. **5. Results & Analysis**
   - 5.1 *Tier 1 Head-to-Head Results ($N=250$, Head vs Long-Tail vs Multi-Hop vs OOC vs Counterfactual)*
   - 5.2 *Tier 2 Deep Ablation, Iso-Budget Comparison, & Cross-Model Matrix*
   - 5.3 *Surgical Patching Efficiency, Regression Rate, & 5-Class Hallucination Injection Confusion Matrix*
   - 5.4 *Dual-Judge Triangulation & Human Evaluation ($\kappa$, Judge–Human Correlation)*
   - 5.5 *Longitudinal Production Field Study (`Travelista.id`, $N=60$) & MAST Failure Taxonomy*
7. **6. Discussion, Practical Implications, & Threats to Validity**
8. **7. Conclusion & Future Work** (Mengarah ke Paper 2: *Multimodal Cultural Grounding*).

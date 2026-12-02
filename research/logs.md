# Research Lab Notebook & Decision Log (`logs.md`)

Dokumen ini mencatat secara kronologis seluruh proses berpikir ilmiah, perubahan perencanaan, hambatan teknis/kuota, keputusan metodologis, catatan bimbingan dosen, dan temuan sementara selama pelaksanaan penelitian.  
*(Catatan: Semua perubahan pada rencana wajib disinkronkan dengan [`RESEARCH_IMPLEMENTATION_PLAN.md`](./RESEARCH_IMPLEMENTATION_PLAN.md)).*

---

## [2026-11-26] Entry #01 — Audit Awal Repositori, Inventaris Data Produksi, & Isolasi Branch `research`

### Kondisi & Temuan Lapangan
* **Status Sistem Magang (`main`, commit `38d2599`):** Pipeline otomasi harian Travelista.id sudah berjalan stabil di produksi (GitHub Actions cron 21:15 WIB H-1, Supabase PostgreSQL + `pgvector`, Next.js CMS webhook, Streamlit dashboard).
* **Inventaris Data Produksi Riil di Supabase (Read-Only Check):**
  * Tabel `daily_auto_articles`: **60 artikel** (28 Okt – 25 Nov 2026) lintas 4 genre (*Kuliner*: 15, *Budaya*: 13, *Sejarah*: 17, *Wisata*: 15).
  * Tabel `langchain_pg_embedding`: **4.824 chunks** terindeks.
  * *Checker 1 Convergence Rate*: **54/60 (90,00%)** (30 lulus iterasi 1, 13 iterasi 2, 11 iterasi 3, 6 gagal).
  * *Checker 2 Pass Rate*: **58/60 (96,67%)**; rata-rata skor SEO **98,27/100** ($n=49$); skor Vision **90,33/100** ($n=60$, 100% `wikimedia_real`).
  * **Anomali Temuan Awal (Berharga untuk Error Analysis):** 5 dari 6 kegagalan Checker 1 terjadi pada pasangan `gemini/gemini-3.5-flash` $\rightarrow$ `cohere/command-a-plus-05-2026` (26/31 = 83,9%; rata-rata 245,8 dtk), sedangkan `gemini/gemini-3.5-flash` $\rightarrow$ `groq/openai/gpt-oss-120b` mencatat **12/12 (100%)** kelulusan dengan rata-rata 1,50 iterasi dan 144,9 dtk.
* **Hambatan / Gap Kritis yang Ditemukan:**
  1. `src/evaluation/ablation_study.py` rusak (signature `search_context` tidak cocok) dan `ablation_study_results.csv` hanya berisi 3 soal mainan dari Sep 2026 (`0.0` faithfulness).
  2. `src/evaluation/ragas_eval.py` masih mock 2 baris, dan paket `ragas` di Python 3.14 mengalami error impor `langchain_community.chat_models.vertexai`.
  3. Data produksi 60 artikel tidak menyimpan `retrieved_context` maupun `draft_v1`, sehingga *RAGAS Faithfulness* eksak dan *Correction Efficacy* ($\Delta$) tidak bisa dihitung mundur dari DB produksi.
  4. `ResilientChatModel` melakukan *silent failover* di produksi tanpa mengubah label model yang tercatat di DB (tidak boleh terjadi pada eksperimen riset).

### Keputusan & Aksi
* Membuat branch terpisah **`research`** (`126f61e`) agar eksperimen riset 100% terisolasi dari otomasi magang di `main`.
* Mengekspor ringkasan produksi secara *read-only* ke `research/results/production_longitudinal_summary.md` & `.csv`.
* Membangun fondasi awal modul evaluasi terisolasi (`src/evaluation/`).

---

## [2026-11-27] Entry #02 — Penetapan Strategi "Beyond SINTA 1 (Scopus Q1)", Skala 250 Topik, & Strategi Anggaran

### Analisis Literatur SOTA 2024–2026 & Proses Berpikir
* **Masalah Kritis di Standar Q1:** Penelusuran literatur terbaru menunjukkan bahwa *Full-Prose Writer–Reviewer Loop* biasa rentan terhadap:
  1. *Self-Preference & Perplexity Familiarity Bias* (Panickssery et al., NeurIPS 2024; Wataoka et al., 2025).
  2. *Rhetorical Confirmation Bias* ketika Reviewer melihat prosa utuh Writer (*MARCH*, 2025/2026 — solusinya: **Information Asymmetry**).
  3. *Multi-Agent Systemic Failures & Token Bloat* (*MAST*, Cemri et al., UC Berkeley 2025: 41%–86,7% tingkat kegagalan; *full rewrite* berisiko merusak klaim yang awalnya benar).
  4. *Data Contamination* pada benchmark Wikipedia populer dan penalti tidak adil terhadap prosa naratif (*VeriScore*, Song et al., 2024).

### Hambatan Nyata yang Diidentifikasi
1. **Tidak Ada Penilai dari Travelista:** Tim redaksi Travelista terlalu sibuk sehingga tidak bisa menjadi evaluator *human review*. Penilai tunggal dari dosen pembimbing saja tidak dapat dihitung Cohen's $\kappa$ dan berisiko *co-author bias*.
2. **Keterbatasan Dana Riset & Risiko Saldo OpenRouter Tercampur:** Tidak ada anggaran riset khusus, sementara akun OpenRouter dipakai di beberapa proyek lain (saldo wallet bersifat *account-wide* sehingga berisiko tersedot proyek lain jika tidak diatur *per-key limit*).
3. **Ketersediaan Saldo OpenAI Eksisting:** Pengecekan dashboard `platform.openai.com` menunjukkan saldo bersih **US\$5,00** (`US$0,00 / US$5,00` terpakai) dengan akses **Batch API (diskon 50%)** dan model efisien `gpt-6-luna` (\$0,05/1M in, \$0,25/1M out Batch) serta `gpt-4o-mini` (\$0,075/\$0,30 Batch).
4. **Tekanan Waktu vs Kualitas:** Keinginan selesai cepat (~1 bulan) berbenturan dengan batasan *free tier* generasi pada skala 250 topik dan koordinasi anotasi manusia.

### Keputusan Final yang Dikunci (Menunggu Persetujuan Dospem)
1. **Pemisahan 2 Paper:**
   * **Paper 1 (Sekarang):** Fokus *Textual Long-Form RAG* — **`ACV-RAG`** (*Information-Asymmetric Claim-Level Cross-Model Verification + Surgical Patching + Zero-Regression Guard + Inline Citation*) + Benchmark Publik **`NusantaraFact-250`** (5 strata termasuk *Long-Tail* & *Counterfactual Context-Conflict*) + *Longitudinal MAST Failure Study* ($N=60$).
   * **Paper 2 (Berikutnya):** Fokus *Multimodal Cultural & Visual Grounding* (`Image Hunter + Vision Reviewer`).
2. **Desain Eksperimen *Two-Tier* ($N=250$):** Tier 1 penuh ($N=250 \times 4$ arm inti: `B1`, `B2`, `S3-Prose`, `S3-Surgical`) + Tier 2 mendalam ($N=80$: `B0`, `B3` Best-of-N *iso-budget*, `S2` Same-Model, matriks $3 \times 3$, dan 200 kasus *Hallucination Injection*). Menggunakan *Frozen Corpus Snapshot* untuk reproduksibilitas penuh.
3. **Skema Biaya Optimal (\$0 Pengeluaran Baru di Awal):**
   * Generasi pakai *Free Tier* (`Gemini Flash`, `Groq`, `Cohere`) dengan *auto-resume* ter-pacing.
   * *Dual-Judge*: **Judge 1** pakai saldo OpenAI eksisting (\$5,00) via **OpenAI Project terpisah (cap \$4,00)** + **Batch API (`gpt-6-luna` / `gpt-4o-mini`)** (~estimasi < \$1,50 untuk seluruh 250 topik + kalibrasi subset model lebih besar ~\$2,00) + **Judge 2 lokal gratis** (`mDeBERTa-v3-base-xnli-multilingual`).
   * Tidak melakukan top-up OpenRouter di tahap awal agar tidak tercampur proyek lain.
4. **Solusi Human Evaluation:** Rekrut **2–3 penilai independen kampus (non-co-author)** untuk tugas ringan ~90 menit (240 *atomic claim micro-annotation* + 24 pasang artikel *blind*), dengan **Dosen Pembimbing sebagai *Protocol Validator & Adjudicator***.
5. **Timeline Quality-First:** Mengunci target **6–7 minggu** dengan 6 fase dan *Go/No-Go Quality Gates* (Pilot $N=12$ wajib lulus sebelum skala 250).
6. **Status Coding:** **BELUM mulai coding** di Fase 2 sampai dokumen perencanaan direview dan disetujui oleh pengguna & Dosen Pembimbing.

---

## [2026-11-27] Entry #03 — Eksekusi & Verifikasi Fase 1 (`NusantaraFact-250` + *Frozen Corpus*) dan Fase 2 (`ACV-RAG` + Baselines + Dual-Judge)

### Progres & Artefak yang Berhasil Dibangun (Branch `research`)
1. **Fase 1 — Kurasi Korpus Terbekukan (`NusantaraFact-250`):**
   * `research/benchmark_250.json`: **250 kasus uji terstratifikasi** (100 *Head*, 80 *Long-Tail Nusantara*, 30 *Multi-Hop*, 20 *Adversarial Out-of-Context*, 20 *Counterfactual Context-Conflict*).
   * `src/evaluation/build_frozen_corpus.py` & `research/frozen_corpus_250.jsonl`: Seluruh dokumen Wikipedia ID dibekukan sekali (memanfaatkan 182 artikel pre-cache *read-only* dari `pgvector` + API MediaWiki & HTML CDN fallback).
   * `research/retrieval_gold_40.json`: 40 *gold retrieval queries* (10 per genre).
   * **Gate 1 Audit (`gate1_corpus_audit.json`) LULUS (`gate1_passed: true`):** 230/230 topik *in-domain* & *counterfactual* memiliki $\ge 2$ sumber URL unik valid (`missing_sources_topics = []`).
2. **Fase 2 — Implementasi Terisolasi di `src/evaluation/`:**
   * `retrieval_baselines.py`: Indeks *in-memory* Dense (`paraphrase-multilingual-MiniLM-L12-v2`) + BM25 + Reciprocal Rank Fusion + opsi Cross-Encoder Reranker + evaluasi `Precision@k, Recall@k, MRR, NDCG@k`.
   * `surgical_verifier.py`: Implementasi **ACV-RAG (`S3-Surgical`)** — *Grounded Inline-Citation Writer*, *VeriScore-style Claim Decomposer*, *Information-Asymmetric Cross-Model Checker* (buta terhadap prosa utuh), *Localized Surgical Patcher*, dan *Zero-Regression Diff Guard* (`VAP`, `SEE`, `Regression Rate`).
   * `experiment_runner.py` & `ablation_study.py`: Mendukung 7 arm (`B0`, `B1`, `B2`, `B3` Best-of-3, `S2`, `S3-Prose`, `S3-Surgical`) di atas *Frozen Corpus* tanpa *silent failover*.
   * `openai_batch_judge.py`: Pipeline **OpenAI Batch API (diskon 50%)** untuk `gpt-6-luna` / `gpt-4o-mini` lengkap dengan proteksi *budget cap* \$4,00 dan evaluasi *Counterfactual Adherence Rate (CAR)*.
   * `nli_judge.py`: Judge 2 non-LLM lokal berbasis `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` (\$0).
   * `hallucination_injection.py`: Diperluas ke **5 kelas halusinasi** termasuk `cultural_overgeneralization`.
   * `statistical_analysis.py`: Ditambah koreksi *Holm-Bonferroni* untuk uji *Wilcoxon* ganda.

### Hambatan & Perbaikan Selama Fase 1–2
* **Hambatan 1 (Wikimedia Rate Limit Burst):** Pemanggilan 6 thread paralel memicu *throttling* Wikipedia dan sempat meng-cache hasil kosong (`urls=0`). **Solusi:** Menurunkan worker ke 2 dengan *HTTP Keep-Alive*, *429 exponential backoff*, dan menonaktifkan cache untuk hasil gagal $\rightarrow$ seluruh 230 topik tuntas dengan $\ge 2$ sumber.
* **Hambatan 2 (Bug `NDCG@k > 1.0` pada Chunk Retrieval):** Pada pengujian awal `retrieval_baselines.py`, `NDCG@10` sempat melebihi `1.0` (`1.17`–`1.63`) karena beberapa chunk berasal dari 1 URL *gold* yang sama sementara pembagi `IDCG` memakai jumlah URL unik. **Solusi:** Memisahkan *chunk-level* `Precision@k` dari *deduplicated URL-level* `Recall@k, MRR, NDCG@k` sehingga seluruh metrik terikat ketat di `[0.0, 1.0]`.

### Hasil Uji Awal ($0 API Cost) & Verifikasi Gate 2
* **Hasil Benchmark Retrieval Awal (`retrieval_gold_40.json`, $k=10$, mode `--no-cross-encoder`):**
  * `B1_Dense`: `Precision@10 = 0.5025`, `Recall@10 = 0.5667`, `MRR = 0.7750`, `NDCG@10 = 0.5960`.
  * `B2_Hybrid_Rerank` (BM25 + Dense RRF): `Precision@10 = 0.7325`, `Recall@10 = 0.7750`, `MRR = 0.9250`, `NDCG@10 = 0.7926`.
* **Gate 2 Verification:** `py_compile` (11 file) lulus (`exit=0`), seluruh unit test offline *ACV-RAG*, 5-class injection, counterfactual adherence, Holm-Bonferroni, dan Batch API JSONL builder lulus (`GATE_2_ALL_UNIT_TESTS_PASSED`), serta `git diff main` pada seluruh file produksi = **0 perubahan**.

### Langkah Berikutnya (Menunggu Izin User)
* Masuk ke **Fase 3 (Gate 3 Pilot Audit $N=12$)** dengan menjalankan 12 topik terstratifikasi + estimasi biaya OpenAI Batch API sebelum membuka eksekusi skala penuh 250 topik.

---

## [2026-11-27] Entry #04 — Gate 3 Pilot Audit ($N=12 \times 4 = 48$ Runs) + Dual-Judge (`OpenAI Batch` & `mDeBERTa NLI`)

### Kondisi & Progres Saat Ini
1. **Eksekusi Pilot Seragam (`48/48` run selesai, `0` error) ke `research/results/pilot_runs.jsonl`:**
   * Pasangan model eksperimen terkunci (`strict_model=True`, 0 failover): **Writer/Decomposer/Grader** = `gemini/gemini-3.5-flash-lite` (`5,5s`/call, terpisah dari kuota `gemini-3.5-flash` produksi magang), **Cross-Model Reviewer/Asymmetric Checker** = `groq/openai/gpt-oss-120b`.
2. **Evaluasi Dual-Judge:**
   * **Judge 1 (OpenAI Batch API, `gpt-6-luna`):** Batch `batch_6b098d165d34819087e54a001a6b30c2` tuntas **75/75 request sukses** (`0,00%` *JSON parse error*). Biaya aktual = **`$0,0447`** (`169.231` in + `144.892` out token); proyeksi penuh 250 topik $\times$ 4 arm = **~$0,93** (atau **~$1,63** untuk 7 arm) — sangat aman di bawah batas `$4,00`.
   * **Judge 2 (Local NLI, `mDeBERTa-v3-base-xnli`):** Mengoptimasi `nli_judge.py` dengan *batched CPU inference* & *focused 2-sentence evidence window* (`max_length=224`, 12 kalimat merata per artikel), memproses 48/48 artikel (\$0).
3. **Hasil Awal Pilot (`N=12` topik per arm):**
   * `B1` (Dense RAG): Faithfulness `0,8626`, NLI Entail `0,5486`, Relevance `0,8075`, CAR `100%`, OOC `100%`.
   * `B2` (Hybrid+Rerank): Faithfulness `0,8218`, NLI Entail `0,4375`, Relevance **`0,8708`**, CAR `100%`, OOC `100%`.
   * `S3-Prose` (Cross-Model Full Prose): Faithfulness `0,8228`, NLI Entail `0,4861`, Relevance `0,7825`, **CAR turun ke `50%` (1/2)**, OOC `100%`.
   * **`S3-Surgical` (ACV-RAG):** Faithfulness **`0,9448` (`+12,2 poin` vs `S3-Prose`/`B2`)**, NLI Entail **`0,7569` (`+27,1 poin` vs `S3-Prose`)**, `vap_final = 1,0000`, `cit_prec = 1,0000`, CAR **`100%`**, OOC **`100%`**, Relevance `0,7192`.
   * **Korelasi Cross-Judge ($N=40$ non-OOC):** Pearson $r = 0,7590$ ($p = 1,38 \times 10^{-8}$), Spearman $\rho = 0,7311$ ($p = 8,44 \times 10^{-8}$).
   * **Exploratory Paired Wilcoxon (`S3-Surgical` > Baseline, $N=12$):** vs `B1` $p = 0,0195$; vs `B2` $p = 0,00098$; vs `S3-Prose` $p = 0,00586$.

### Hambatan / Anomali yang Ditemukan & Solusi
1. **Kuota & Stabilitas Provider Free-Tier:** `gemini-3.5-flash` terkena kuota harian 429; `gemini-3-flash-preview` habis ~20 RPD; `gemini-3.1-flash-lite` lambat (60–190s); `cohere/command-a-plus-05-2026` mengalami putus soket `WinError 10054`. **Solusi:** Mengunci pasangan cepat & stabil **`gemini/gemini-3.5-flash-lite` + `groq/openai/gpt-oss-120b`** (dan `groq/qwen/qwen3.8-27b` sebagai cadangan).
2. **Parameter Model Baru OpenAI (`gpt-6-luna`):** Menolak `max_tokens` dan `temperature=0.0`. **Solusi:** Menyesuaikan `openai_batch_judge.py` dan `_eval_utils.py` agar hanya mengirim `temperature=0.0` pada model `gpt-4*`.
3. **3 Perbaikan Teknis Teridentifikasi Sebelum Fase 4 (lihat `research/results/pilot_audit.md`):**
   * *Trade-off Relevance (`0,7192`):* `ACV_WRITER_SYSTEM_PROMPT` terlalu ensiklopedis sehingga `gpt-6-luna` memberi skor relevansi wisata lebih rendah dibanding `B1/B2` (yang justru berhalusinasi tips wisata dari memori parametrik). Perlu penyesuaian prompt agar menyorot sudut pandang wisata/kuliner/budaya **yang ada di konteks**.
   * *Granularitas Decomposer (`10–14` vs `23–39` klaim Judge):* Naikkan target klaim Decomposer ke `16–22` klaim agar klaim halus yang belum didukung ikut terjaring di Iterasi 1.
   * *False Regression Jitter (`H_B01` `reg_rate=0,30` padahal 5/5 paragraf identik):* Akibat variasi parafrase LLM Decomposer di Iterasi 2 + pembatas `"***"` dianggap paragraf. Perlu filter pembatas pendek di `_split_body_and_refs` dan *paragraph-anchored regression check*.

### Keputusan & Langkah Berikutnya
* **Gate 3 Pilot Audit dinyatakan LULUS** (error parsing `0,00%`, 0 failover siluman, biaya `$0,0447`, sinyal statistik kuat di kedua Judge).
* **Menunggu persetujuan user** untuk menerapkan 3 perbaikan minor di `surgical_verifier.py` lalu langsung meluncurkan **Fase 4 (Eksekusi Penuh 250 Topik Tier 1 + Tier 2)** beserta *OpenAI Batch Judge*.

---

## Template Catatan Berikutnya (Salin untuk Setiap Sesi / Bimbingan)

```markdown
## [YYYY-MM-DD] Entry #XX — [Judul Singkat Aktivitas / Bimbingan]

### Kondisi & Progres Saat Ini
* ...

### Hambatan / Anomali yang Ditemukan
* ...

### Keputusan & Perubahan Rencana
* ... *(Catat jika ada pembaruan pada `RESEARCH_IMPLEMENTATION_PLAN.md`)*

### Langkah Berikutnya
* ...
```


---

## [2026-11-30] Entry #05 — Tuntas Fase 4 Penuh (`N=250` Tier 1 + `N=80×7` Tier 2 + `3×3` Cross-Model + `200` Injeksi Halusinasi) & Siap Bimbingan Dospem (`Gate 4 LULUS`)

### Kondisi & Progres Saat Ini
1. **Penyelesaian Seluruh Generasi Eksperimen Fase 4 (`1.600` Run Artikel Terisolasi di `research`):**
   * **Tier 1 Penuh (`ablation_runs.jsonl`):** **1.000/1.000 run tuntas** ($N=250 \times 4$: `B1`, `B2`, `S3-Prose`, `S3-Surgical`), tanpa *failover* siluman; konvergensi `S3-Surgical` mencapai **232/250 (92,8%)**, `vap_final = 0,9948`, `regression_rate = 0,93%`, `paragraph_preservation_rate = 93,87%`.
   * **Tier 2 (`tier2_ablation_80.jsonl`):** **240/240 run tuntas** ($N=80 \times 3$: `B0`, `B3` Self-RAG, `S2` Same-Model).
   * **Cross-Model `3×3` (`cross_model_all_360.jsonl`):** **360/360 run tuntas** lintas 9 pasangan (`gemini-3.5-flash-lite` $\times$ `gpt-oss-120b` $\times$ `qwen3.8-flash`); kandidat `cohere/command-a-plus-05-2026` didrop dari matriks karena kebocoran *CoT* Inggris dan `vap=0,0`, digantikan oleh `qwen3.8-flash`.
   * **Retrieval Gold (`retrieval_baseline_comparison.json`, $N=40, k=10$):** `B2 Hybrid+Reranker` mencetak `P@10 = 0,9100`, `R@10 = 0,7667`, `MRR = 0,9875`, `NDCG@10 = 0,9286` vs `B1 Dense` (`0,5025 / 0,5667 / 0,7750 / 0,5960`). Fix *RRF* pada `retrieve_corrective` berhasil menurunkan *false refusal* *in-domain* dari `24,78%` (`57/230` di `B1`) menjadi `0,43%–0,87%`.
2. **Evaluasi Triangulasi 3-Judge (`2.969` Request OpenAI `0,00%` Parse Error + `1.240` Local NLI):**
   * **Judge 1 (`gpt-6-luna`, `evaluated_metrics.csv` & `tier2_combined_7arms.csv`):**
     * Tier 1 ($N=250$): `S3-Surgical` **`0,8597`** vs `S3-Prose` `0,8074` (**$+5,23\text{ pp}$**, $p_{\text{holm}} < 10^{-10}$, $\delta = 0,3384$), `B2` `0,7941` (**$+6,56\text{ pp}$**, $p_{\text{holm}} < 10^{-10}$, $\delta = 0,4043$), `B1` `0,8196` (atau **`0,7393` vs `0,8467` = $+10,74\text{ pp}$** pada artikel non-refusal) — Friedman $\chi^2 = 88,18, p < 10^{-16}$.
     * 7-Arm Matched ($N=80 \times 7$): `S3-Surgical` **`0,8782`** vs `B3 Self-RAG` `0,8122` (**$+6,60\text{ pp}$**, $p = 10^{-6}$, $\delta = 0,4155$, **hemat token `13.779` vs `14.115`**) vs `S2` `0,8065` vs `B0` `0,0000` (Friedman $\chi^2 = 226,91, p < 10^{-16}$).
   * **Judge 2 Calibration (`gpt-6.2-sol` Batch, $N=60$):** `S3-Surgical` **`0,9263`** vs `S3-Prose` `0,8720` (`+5,43 pp`), `B2` `0,8625` (`+6,38 pp`); korelasi vs `gpt-6-luna` Pearson $r = 0,7188$ ($p = 1,0 \times 10^{-10}$), $\rho = 0,7294$, `MAE = 0,0534`.
   * **Judge 3 Local Non-LLM (`mDeBERTa-v3`, `1.000` Tier 1 + `240` Tier 2, `$0`):** Pada artikel substantif non-refusal Tier 1, `S3-Surgical` **`0,4842`** mengungguli `S3-Prose` (`0,3397`, **`+14,45 pp`**), `B2` (`0,3328`), dan `B1` (`0,3526`); $r = 0,5568$ ($p = 1,7 \times 10^{-82}$) vs `gpt-6-luna`.
   * **Cross-Model `3×3` ($N=360$):** Pair terbaik `gemini-3.5-flash-lite` $\times$ `gpt-oss-120b` (Faithfulness `0,9160`, Pass `92,5%`, `14.939` token); diagonal `gpt-oss × gpt-oss` membuktikan *self-preference leniency* (`47,5%` pass tertinggi di barisnya namun faithfulness terendah `0,6916`).
3. **5-Class Hallucination Injection (`200` Kasus) & MAST Taxonomy (`mast_taxonomy_summary.json`):**
   * *Body-only ACV* unggul di kelas semantik halus (`entity_swap 90% vs 65%`, `cultural_overgen 85% vs 70%`, 4-class recall `93,8% vs 83,8%`), namun sempat melewatkan `50%` `citation_tamper` karena footer dipisah. Penambahan guard `$0` `validate_footer_urls` di `surgical_verifier.py` dan `hallucination_injection.py` mengangkat deteksi `citation_tamper` menjadi **`100%` (`18/18` kasus teruji sebelum batas kunci OpenRouter)**.
   * Audit MAST mencatat `32,5%` regresi faithfulness di `B3 Self-RAG`, `31,1%` di `S3-Prose` terevisi, serta `10%` kegagalan/bypass pada `60` log produksi (`100%` melibatkan `cohere/command-a-plus-05-2026`).
4. **Deliverables Bimbingan Pagi & Paket Human Eval:**
   * 8 grafik 300 DPI (`research/results/figures/fig1...fig8`) seluruhnya ter-render dan terverifikasi visual bebas tumpang-tindih.
   * Paket *Human Evaluation* (`human_eval_taskA_claims.csv` 240 klaim, `human_eval_blind_sheet.csv` 24 pasang, `HUMAN_EVAL_PROTOCOL_GUIDE.md`) dan ringkasan eksekutif [`DOSPEM_BRIEF_SATSET.md`](./results/DOSPEM_BRIEF_SATSET.md) siap dipresentasikan (**0% data manusia difabrikasi**).

### Hambatan / Anomali Teknis & Mitigasi
1. **Stall Antrean OpenAI Batch (`623/625` Cross-Model):** `tier1_gpt6_luna` selesai penuh `1834/1834` setelah ~2,8 jam, sementara `crossmodel_gpt6_luna` terhenti >2 jam di `623/625`. **Mitigasi:** Membangun `src/evaluation/openai_sync_judge.py` (`gpt-6-luna`, `reasoning_effort=none`, parser teruji **100% exact match** terhadap CSV Batch Tier 2), menuntaskan `625/625` dalam ~2 menit (`$0,446`), terkalibrasi $r = 0,7017$ ($p = 4,5 \times 10^{-7}$) vs Batch standar. Total biaya OpenAI seluruh riset = **`$2,39`** dari saldo `$5,00`.
2. **Batas Kredit OpenRouter `$9,00`:** Tercapai pada sampel `88/100` saat verifikasi ulang *post-URL-guard* `hallucination_injection.py` (`task-1372`); tidak ada penambahan dana tanpa izin dan hasil lengkap $N=200$ (`task-1086`) tetap utuh sementara hasil `18/18` *citation_tamper* dicatat terpisah secara jujur di `hallucination_injection_acv_urlguard_88_log_summary.json`.

### Langkah Berikutnya (Fase 5 Human Eval & Fase 6 Penulisan)
* Minta persetujuan Dospem pagi ini atas `DOSPEM_BRIEF_SATSET.md` dan paket *Human Evaluation* (`Task A & B`), lalu distribusikan ke **2–3 penilai independen kampus** (~90 menit/penilai) dan jalankan `python src/evaluation/statistical_analysis.py --human-irr` setelah anotasi terkumpul.


---

## [2026-12-02] Entry #06 — Bimbingan Dospem & Pivot Strategis v3.0: Dari "Benchmark" ke Dataset Latih `NusantaraClaim-16K`, *Trainable ACV-RAG* (4 Backbone Lokal RTX 4070), Audit Sub-Genre, & Validasi Referensi

### Catatan Bimbingan Dosen Pembimbing
1. **Pergeseran Posisi Data (Benchmark $\rightarrow$ Dataset Latih):** Dospem menilai memposisikan `NusantaraFact-250` semata sebagai *"benchmark baru"* berisiko diragukan tingkat adopsinya di komunitas; Dospem menyarankan mengolahnya menjadi **dataset latih (*training corpus*)** agar dampak kontribusinya terukur langsung melalui pelatihan model nyata.
2. **Mandat Uji Kevalidasian Ulang (3 Lapis):**
   * Validasi ulang isi & label oleh pakar/rater manusia (**Cohen's $\kappa$ / Fleiss' $\kappa$**).
   * Validasi ulang metode & perhitungan statistik formal.
   * **Audit Kemurnian Sub-Genre (*Genre × Sub-Topic Purity*):** Memetakan apakah artikel dalam satu genre (misalnya *Wisata* / *Kuliner*) benar-benar dominan mengusung tema utamanya atau tercampur sub-tema lain (*Sejarah*, *Budaya*), untuk mencegah *confounding bias* sekaligus membuktikan secara empiris mengapa verifikasi harus bekerja pada level **klaim atomik**.
3. **Audit Kevalidan Jurnal Referensi:** Dilakukan verifikasi publikasi seluruh referensi utama:
   * **10 Referensi *Peer-Reviewed* Top-Tier Terverifikasi:** `IndoNLI` (Mahendra et al., **EMNLP 2021**), `FActScore` (Min et al., **EMNLP 2023**), `RAGAS` (Es et al., **EACL 2024**), `Self-RAG` (Asai et al., **ICLR 2024**), `RAGTruth` (Niu et al., **ACL 2024**), `MiniCheck` (Tang et al., **EMNLP 2024**), `VeriScore` (Song et al., **Findings of EMNLP 2024**), `SAFE` (Wei et al., **NeurIPS 2024**), `Self-Preference Bias` (Panickssery et al., **NeurIPS 2024**), dan `MARCH` (Qwen Team & CUHK-SZ, **ACL 2026**).
   * **3 Referensi Sekunder (Workshop/Preprint — Dibatasi Sebagai Pendukung):** `MAST` (`arXiv:2503.13657`, *ICLR 2025 Building Trust Workshop*), `Wataoka et al.` (`arXiv:2410.21819`, *NeurIPS 2024 Workshop*), `CRAG` (`arXiv:2401.15884`).

### Audit Inventaris Data & Hardware Eksisting (Read-Only Check)
* **Inventaris Klaim Atomik di Disk (Hasil Fase 4, `$0` biaya baru):** Ditemukan **`48.741` klaim mentah** di 5 file output judge; setelah deduplikasi ketat global pada 3 file utama (`batch_outputs.jsonl`, `tier2_batch_outputs.jsonl`, `cross_model_sync_outputs.jsonl`), tersedia **`39.432` klaim unik** (**`30.292` `True`** + **`9.140` `False`**, hanya `28` konflik) di atas **`5.403` chunks** korpus beku — sangat memadai untuk disaring menjadi **`~16.000` pasangan bersih & seimbang**.
* **Hardware Pelatihan Lokal:** Laptop peneliti memiliki **NVIDIA RTX 4070 (8GB VRAM)** yang mendukung `bf16` (*Ada Lovelace*) — kuat melatih model *encoder* `124M–335M` secara lokal dalam ~10–25 menit/model tanpa bergantung sesi Colab.
* **Sisa Anggaran OpenAI:** **`~$2,61`** dari `$5,00` (`$2,39` sudah terpakai di Fase 3–4). Wajib `--dry-run` estimasi biaya sebelum submit Batch API dan berhenti/melapor ke peneliti jika diproyeksikan kurang.

### Keputusan Final v3.0 yang Dikunci (Seluruh Dokumen Perencanaan Diperbarui Sebelum Coding!)
1. **Arah Riset:** **Opsi A — *Trainable ACV-RAG*** (Konstruksi Dataset Latih `NusantaraClaim-16K` $\rightarrow$ *Fine-Tuning* 4 Backbone Lokal $\rightarrow$ Uji Eksternal `IndoNLI` $\rightarrow$ Integrasi Verifier Terbaik `$0` API ke dalam `S3-Surgical-Local` + *Zero-Regression Diff Guard* + *Footer URL Guard*). Seluruh hasil Fase 1–4 tetap dipertahankan sebagai *Frozen Corpus*, sumber ekstraksi klaim, & *API Baseline*.
2. **Skema Label:** **Skema 2 (4-Kelas Granular)** — `0: SUPPORTED`, `1: UNSUPPORTED`, `2: CONTRADICTED`, `3: CULTURAL_OVERGEN` (dengan pemetaan deterministik ke 3-kelas `IndoNLI` & biner *grounding*), split wajib **100% *Topic-Disjoint*** (`assert len(train_topics & test_topics) == 0`).
3. **4 Backbone Lokal Terkunci (Wajib 4):**
   1. `indobenchmark/indobert-base-p1` (~124M)
   2. `indobenchmark/indobert-large-p1` (~335M)
   3. `FacebookAI/xlm-roberta-base` (~278M)
   4. `microsoft/mdeberta-v3-base` (~278M)
4. **Dokumen yang Telah Disinkronkan ke v3.0 (0 Baris Kode Baru Ditulis):**
   * `research/RESEARCH_BLUEPRINT_SINTA1.md` (v3.0 — RQ1–RQ5, Novelty, Audit 10 Referensi Top-Tier, IMRaD v3.0)
   * `research/RESEARCH_IMPLEMENTATION_PLAN.md` (v3.0 — Kontrak skema JSON `NusantaraClaim-16K`, spesifikasi 6 modul coding `src/evaluation/`, Roadmap Fase 5–9 & Gates 5A–9)
   * `research/EXPERIMENT_GUIDE.md` (v3.0 — Runbook pre-flight CUDA RTX 4070 & CLI Fase 5–8)
   * `research/HUMAN_EVALUATION_RUBRIC.md` (v3.0 — Protokol 3-Task: Task A Gold Test + Audit Train, Task B Blind Article, Task C Sub-Genre Purity)
   * `research/logs.md` (Entry #06 ini)

### Langkah Berikutnya (Menunggu Konfirmasi Mulai Coding dari Peneliti)
* Menunggu konfirmasi user atas seluruh dokumen v3.0 sebelum memulai **Fase 5A (`genre_purity_audit.py`)** dan **Fase 5B (`build_training_dataset.py --dry-run`)** serta pengecekan CUDA RTX 4070 lokal.

---

## [2026-12-02] Entry #07 — Tuntas Eksekusi Penuh v3.0: Audit Sub-Genre (`Fase 5A`), Dataset `NusantaraClaim-16K` (`Fase 5B`), Fine-Tuning 4 Backbone RTX 4070 (`Fase 6`), & End-to-End `S3-Surgical-Local` (`Fase 7`)

### Kondisi & Progres Saat Ini
1. **Audit Kemurnian Sub-Genre (`Fase 5A`, `src/evaluation/genre_purity_audit.py`, `$0` API):**
   * Mengevaluasi `228` artikel / `1.211` paragraf *in-domain* (`2` refusal dilewati) menggunakan LOOCV *cosine similarity* (`paraphrase-multilingual-MiniLM-L12-v2`).
   * **Hasil (`research/results/genre_purity_summary.json`):** `overall_primary_theme_match_rate = 0,9561`, `overall_mean_paragraph_purity = 0,8537`, `overall_multi_theme_overlap_rate = 0,4342`, `overall_mean_normalized_entropy = 0,2105`. Genre *Kuliner* (`100%` match, `88,04%` purity), *Sejarah* (`98,25%`, `90,76%`), *Wisata* (`94,83%`, `51,72%` overlap ke Sejarah `11,04%`), dan *Budaya* (`89,47%`, `56,14%` overlap ke Sejarah `16,39%`). Menghasilkan `human_eval_taskC_subgenre.csv` (`48` baris) + `human_eval_taskC_key.json` (private).
2. **Konstruksi Dataset Latih `NusantaraClaim-16K` (`Fase 5B`, `src/evaluation/build_training_dataset.py`):**
   * Dari `40.302` klaim unik bersih (`20` konflik dibuang), deduplikasi semantik (`<0,88`) menghasilkan `27.282` klaim (`18.914` positif + `8.368` negatif).
   * Split **100% *Topic-Disjoint*** (`research/dataset_16k/dataset_card_stats.json`, **`topic_leakage_count = 0`**, **`total_rows = 16.000`**): `train = 12.000` (`166` topik), `val = 2.000` (`28` topik), `test = 2.000` (`36` topik *held-out*), plus `human_eval_taskA_gold_test.csv` (`420` baris) & `human_eval_taskA_v3_key.json` (private).
3. **Pelatihan 4 Backbone Lokal pada RTX 4070 8GB (`Fase 6`, `src/evaluation/train_local_verifier.py`, `bf16` + *Temperature Scaling*):**
   * `indobert-base-p1`: Best Epoch `4`, `val_macro_f1 = 0,7972`, `T = 1,5011` (`ECE 0,0848 -> 0,0189`), `660,5s`.
   * `indobert-large-p1`: Best Epoch `2`, `val_macro_f1 = 0,8084`, `T = 1,0891` (`ECE 0,0322 -> 0,0218`), `2.610,0s`.
   * `xlm-roberta-base`: Best Epoch `2`, `val_macro_f1 = 0,8009`, `T = 1,1907` (`ECE 0,0480 -> 0,0215`), `800,7s`.
   * **`mdeberta-v3-base`:** Best Epoch `4`, **`val_macro_f1 = 0,8248`**, `T = 1,3005` (`ECE 0,0574 -> 0,0235`), `2.151,3s`.
4. **Evaluasi Multi-Benchmark & Generalisasi `IndoNLI` (`Fase 7A`, `src/evaluation/evaluate_verifiers.py`):**
   * **Held-Out Test (`N=2.000`):** **`mdeberta_v3_base`** mendominasi dengan **`4class_acc = 0,8230`**, **`4class_macro_f1 = 0,8070` (`[0,7888, 0,8251]`)**, **`nli_3class_macro_f1 = 0,8036`**, **`binary_macro_f1 = 0,8635`**, **`CULTURAL_OVERGEN F1 = 0,9408`**, latensi **`14,81 ms/klaim`**, McNemar vs zero-shot `mDeBERTa-XNLI` (`binary_macro_f1 = 0,7217`, `nli_3class = 0,5826`) **`p = 0,0`** (`398` vs `115`). Peringkat berikutnya: `indobert_large` (`0,7809`), `xlmr_base` (`0,7794`), `indobert_base` (`0,7732`, tercepat `3,42 ms`).
   * **Eksternal `IndoNLI` (`test_lay 2.201` / `test_expert 2.984`):** Zero-shot `mDeBERTa-XNLI` meraih `0,8094 / 0,7752`, sedangkan model khusus RAG kami mendapat `0,4617 / 0,4417` (`mdeberta_v3_base`), `0,3576 / 0,3767` (`indobert_base`), `0,3296 / 0,3865` (`indobert_large`), `0,3414 / 0,3510` (`xlmr_base`) — dilaporkan jujur sebagai *task-distribution shift* antara kalimat pendek NLI dan klaim RAG multi-paragraf (*sejalan dengan MiniCheck EMNLP 2024*).
   * **Suite Injeksi `N=200` + URL Guard:** **`mdeberta_v3_base`** meraih **`F1 = 0,8934`** (`Acc 0,8950`, `Spec 0,9100`, `100%` `cultural` & `citation_tamper`, `88%` `unsupported`, `64%` `contradicted`).
5. **Integrasi End-to-End `S3-Surgical-Local` (`Fase 7B`, `36` Topik Held-Out):**
   * Dieksekusi lewat `experiment_runner.py --held-out-only --verifier-checkpoint research/models/mdeberta_v3_base` (`s3_local_end2end.jsonl`), lalu dinilai dengan Judge `gpt-6-luna` (`108/108` Sync, `~$0,082`, `s3_local_evaluated_metrics.csv`) serta Local NLI Judge pada GPU CUDA (`s3_local_nli_scores.csv`).
   * **Hasil (`s3_local_comparison_summary.json`):** **`S3-Surgical-Local` mencetak Faithfulness `0,9444`** (`v1 0,8984`) vs `S3-Surgical (API)` `0,8567` (**`+8,77 pp`**, Wilcoxon `$p = 0,000284$`), `S3-Prose` `0,7845` (**`+15,98 pp`**, $p = 7,5 \times 10^{-7}$), `B1` `0,7662` ($p = 0,000024$), `B2` `0,7640` ($p < 10^{-6}$). Pada Judge independen NLI `mDeBERTa`, **`S3-Surgical-Local = 0,6065`** vs `S3-Surgical (API) = 0,4944` (**`+11,20 pp`**). Menghilangkan **100% biaya API Checker (`-31,6%` token verifikasi: `6.826,1` vs `9.974,4`)**, dengan *trade-off* preservasi paragraf turun (`0,3259` vs `0,9380`) dan regresi `0,2073` karena verifikator lokal bertindak jauh lebih ketat.
6. **Visualisasi Tambahan (`fig9–fig11`) & Pembaruan UI:** Merender 3 grafik 300 DPI tambahan di `visualize_results.py --v3` dan memperbarui `DOSPEM_BRIEF_SATSET.md`, `research/ui/index.html`, serta `README.md` publik.

### Hambatan / Anomali Teknis & Solusi
1. **`gpt-6-luna` Empty Output Batch (`batch_6b0fb93735848190b04b4b14b4390188`):** `914` request gagal mengembalikan teks akibat konsumsi *reasoning token* default pada OpenAI Batch. **Solusi:** Menambahkan subperintah `--step repair-sync --reasoning-effort none` di `build_training_dataset.py` yang memulihkan **`914/914` (`100%`)** secara akurat (`~$0,296`).
2. **`mdeberta-v3-base` NaN Gradient & HF `kernels-community` 502 Error:** Checkpoint HF `microsoft/mdeberta-v3-base` memuat bobot berjenis `float16` asli sehingga memicu `AdamW` *gradient underflow/NaN* sejak *step* 1 di `transformers 5.25.0`, sementara modul `kernels` HF sempat melempar HTTP `502 Bad Gateway`. **Solusi:** Memaksa pemuatan bobot `dtype=torch.float32` + `use_kernels=False` + `torch.amp.autocast("cuda", dtype=torch.bfloat16)` + `HF_HUB_DISABLE_XET=1` di `train_local_verifier.py` dan `surgical_verifier.py` (serta CUDA `use_kernels=False` di `nli_judge.py` yang mempercepat inferensi NLI `>50x`).

### Langkah Berikutnya (Fase 8 — Validasi Manusia & Naskah Final)
* Membagikan 3 paket evaluasi manusia (*0% fabrikasi*: `Task A` klaim, `Task B` artikel *blind*, `Task C` audit sub-genre `48` topik) ke 2–3 rater kampus + Dospem (*Adjudicator*), lalu menjalankan `.\venv\Scripts\python.exe src/evaluation/statistical_analysis.py --human-irr --v3` untuk melampirkan **Cohen's $\kappa$ / Fleiss' $\kappa$** ke manuskrip IMRaD final.

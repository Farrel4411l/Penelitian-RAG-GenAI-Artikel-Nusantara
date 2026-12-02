# Panduan Eksekusi Eksperimen & Coding Paper 1 — v3.0 (*Trainable ACV-RAG* & `NusantaraClaim-16K`)

> **Status:** Dokumentasi v3.0 (2 Desember 2026). Fase 1–4 sudah selesai; Fase 5–8 di bawah ini adalah **runbook terencana** (skrip Fase 5–7 baru akan ditulis setelah seluruh dokumentasi disetujui).  
> **Isolasi Mutlak:** Semua skrip berjalan di branch `research` (`src/evaluation/` & `research/`) tanpa menyentuh `main`, `src/automation/`, `run_daily_job.py`, `app.py`, `experiment_metrics.csv`, maupun menulis ke Supabase `daily_auto_articles`.

---

## Prasyarat Hardware & Lingkungan (RTX 4070 8GB VRAM)

Sebelum memulai Fase 6 (*Fine-Tuning* 4 Backbone Lokal), wajib cek kesiapan PyTorch + CUDA lokal:
```powershell
nvidia-smi
python -c "import torch; print('CUDA:', torch.cuda.is_available(), 'GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, 'BF16:', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"
```
* Target spesifikasi VRAM aman pada **RTX 4070 8GB**: `bf16=True`, `max_length=512`, `batch_size=8` + `grad_accum=4` (untuk model `-base`), dan `batch_size=4` + `grad_accum=8` + `--gradient-checkpointing` (untuk `IndoBERT-large`).
* Folder bobot model (`research/models/`) wajib diabaikan oleh `.gitignore` agar repositori Git tetap ringan.

---

## Fase 5A (Biaya `$0`): Audit Kemurnian Sub-Genre (*Genre × Sub-Topic Purity*)
*Menjawab arahan Dospem untuk memetakan komposisi sub-tema (`Wisata, Kuliner, Sejarah, Budaya`) di dalam setiap genre artikel.*

```powershell
# [TERENCANA] Audit komposisi sub-tema lintas paragraf & klaim (menggunakan model lokal $0)
python src/evaluation/genre_purity_audit.py --input research/results/ablation_runs.jsonl --corpus research/frozen_corpus_250.jsonl --out-dir research/results
```
* **Keluaran Target:** `research/results/genre_purity_summary.json`, `research/results/genre_subtopic_matrix.csv`, `research/results/human_eval_taskC_subgenre.csv` (sampel validasi manusia).

---

## Fase 5B (Budget Guard Wajib!): Konstruksi Dataset Latih `NusantaraClaim-16K` (Skema 4-Kelas)
*Mengekstrak `39.432` klaim unik di disk $\rightarrow$ evidence alignment $\rightarrow$ semantic deduplication (`< 0,88`) $\rightarrow$ klasifikasi 4-kelas pada subset `False` + sintesis ~`2.000` Hard Negatives $\rightarrow$ Topic-Disjoint Split (`Train/Val/Test`).*

1. **Langkah 1 — Ekstraksi Lokal, Deduplikasi Semantik, & Dry-Run Estimasi Biaya API (WAJIB `$0`):**
   ```powershell
   # [TERENCANA] Cek jumlah klaim bersih + estimasi persis biaya OpenAI Batch sebelum mengirim 1 request pun!
   python src/evaluation/build_training_dataset.py --step prepare --target-size 16000 --seed 42 --dry-run
   ```
   > **Aturan Budget Gate:** Sisa saldo OpenAI saat ini `~$2,61` (dari `$5,00`). Jika `--dry-run` memproyeksikan biaya $> \$2{,}50$, **STOP dan konfirmasi ulang ke peneliti** sebelum menjalankan `--submit`.
2. **Langkah 2 — Eksekusi Klasifikasi 4-Kelas & Hard Negatives (Batch API) + Finalisasi Split:**
   ```powershell
   # [TERENCANA] Submit batch 4-kelas untuk subset negatif + bangun hard negatives terstruktur
   python src/evaluation/build_training_dataset.py --step submit-batch --model gpt-6-luna --max-budget 2.50
   python src/evaluation/build_training_dataset.py --step finalize --batch-id <BATCH_ID> --seed 42
   ```
* **Verifikasi Gate 5B:** Wajib mencetak `TOPIC_LEAKAGE_COUNT = 0` (`len(train_topics & test_topics) == 0`), distribusi 4 kelas & keseimbangan ~50:50 di `research/dataset_16k/dataset_card_stats.json`, serta menghasilkan `research/results/human_eval_taskA_gold_test.csv`.

---

## Fase 6 (Biaya `$0` GPU Lokal): Fine-Tuning 4 Backbone Verifier di RTX 4070 8GB

Keempat backbone dilatih dengan split `train.jsonl` / `val.jsonl` yang **100% identik** (`seed=42`, *class-weighted loss*, *early stopping* berbasis Val Macro-F1):

```powershell
# [TERENCANA] 1. IndoBERT-base (~124M, Monolingual ID)
python src/evaluation/train_local_verifier.py --model indobenchmark/indobert-base-p1 --out-dir research/models/indobert_base --batch-size 8 --grad-accum 4 --lr 2e-5 --epochs 4 --bf16 --seed 42

# [TERENCANA] 2. IndoBERT-large (~335M, Monolingual ID Large)
python src/evaluation/train_local_verifier.py --model indobenchmark/indobert-large-p1 --out-dir research/models/indobert_large --batch-size 4 --grad-accum 8 --lr 1.5e-5 --epochs 4 --bf16 --gradient-checkpointing --seed 42

# [TERENCANA] 3. XLM-RoBERTa-base (~278M, Cross-Lingual Standard)
python src/evaluation/train_local_verifier.py --model FacebookAI/xlm-roberta-base --out-dir research/models/xlmr_base --batch-size 8 --grad-accum 4 --lr 2e-5 --epochs 4 --bf16 --seed 42

# [TERENCANA] 4. mDeBERTa-v3-base (~278M, Disentangled Attention SOTA)
python src/evaluation/train_local_verifier.py --model microsoft/mdeberta-v3-base --out-dir research/models/mdeberta_v3_base --batch-size 8 --grad-accum 4 --lr 2e-5 --epochs 4 --bf16 --seed 42
```

---

## Fase 7: Evaluasi Multi-Benchmark (`Held-Out`, `Injection`, `IndoNLI`) & Integrasi `S3-Surgical-Local`

1. **Komparasi 4 Backbone Terlatih vs *Zero-Shot* `mDeBERTa-v3-xnli` vs *Zero-Shot LLM API*:**
   ```powershell
   # [TERENCANA] Evaluasi internal (Held-Out Test + 5-Class Injection) + Eksternal (IndoNLI EMNLP 2021) + uji McNemar
   python src/evaluation/evaluate_verifiers.py --models-dir research/models --test-jsonl research/dataset_16k/test.jsonl --eval-indonli --eval-injection
   ```
2. **Integrasi Verifier Lokal Terbaik ke dalam `ACV-RAG` (`S3-Surgical-Local`, `$0` API Checker):**
   ```powershell
   # [TERENCANA] Jalankan Trainable ACV-RAG pada Held-Out Test Topics & subset matched 80 topik
   python src/evaluation/experiment_runner.py --arms S3-Surgical-Local --checker-mode local_verifier --verifier-checkpoint research/models/<BEST_BACKBONE> --writer-model gemini/gemini-3.5-flash-lite --held-out-only
   ```

---

## Fase 8: Uji Kevalidasian Ulang Manusia ($\kappa$), Statistik Final, & Grafik 300 DPI

```powershell
# [TERENCANA] Hitung Cohen's/Fleiss' Kappa untuk Task A (Gold Test + Audit Train), Task B (Blind Article), & Task C (Sub-Genre)
python src/evaluation/statistical_analysis.py --human-irr --v3
python src/evaluation/statistical_analysis.py --ablation --include-local-acv
python src/evaluation/visualize_results.py --v3
```

---

<details>
<summary>Arsip Perintah Fase 1–4 yang Sudah Selesai Dieksekusi (Referensi Reproduksibilitas)</summary>

* **Fase 1 (Korpus Beku & Retrieval Gold):**
  * `python src/evaluation/build_frozen_corpus.py`
  * `python src/evaluation/retrieval_baselines.py --k 10`
* **Fase 3 (Pilot Audit `N=12`):**
  * `python src/evaluation/ablation_study.py --pilot --arms B1 B2 S3-Prose S3-Surgical --skip-eval`
* **Fase 4 (Tier 1 `N=250`, Tier 2 `N=80`, Cross-Model `3×3`, Injeksi `200`, 3-Judge, MAST, Grafik):**
  * `python src/evaluation/experiment_runner.py`
  * `python src/evaluation/openai_batch_judge.py` / `openai_sync_judge.py`
  * `python src/evaluation/nli_judge.py`
  * `python src/evaluation/hallucination_injection.py`
  * `python src/evaluation/mast_audit.py`
  * `python src/evaluation/statistical_analysis.py --production --ablation`
  * `python src/evaluation/visualize_results.py`

</details>

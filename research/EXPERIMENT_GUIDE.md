# Panduan Eksekusi Eksperimen Paper 1 (Branch `research`)

Semua skrip berjalan **terisolasi penuh** di atas `research/frozen_corpus_250.jsonl` tanpa menyentuh `main`, `src/automation/`, `run_daily_job.py`, `app.py`, `experiment_metrics.csv`, maupun menulis ke Supabase `daily_auto_articles`.

---

## Fase 1 (Biaya \$0): Frozen Corpus & Retrieval Gold Evaluation
1. **Bangun / verifikasi Frozen Corpus Snapshot (`N=250`):**
   ```powershell
   python src/evaluation/build_frozen_corpus.py
   ```
2. **Evaluasi metrik Retrieval murni (`B1` Dense vs `B2` Hybrid BM25+Dense+Reranker, biaya \$0):**
   ```powershell
   python src/evaluation/retrieval_baselines.py --k 10
   ```

---

## Fase 3: Gate 3 Pilot Audit ($N = 12$ Topik Sebelum Skala 250)
Jalankan uji coba pada 12 topik terstratifikasi untuk memverifikasi kelancaran, parsing JSON, *zero silent failover*, dan proyeksi biaya:
```powershell
python src/evaluation/ablation_study.py --pilot --arms B1 B2 S3-Prose S3-Surgical --writer-model gemini/gemini-3.5-flash --reviewer-model groq/openai/gpt-oss-120b --skip-eval
```
Siapkan & cek estimasi biaya Batch API sebelum submit:
```powershell
python src/evaluation/openai_batch_judge.py --prepare --model gpt-6-luna
```

---

## Fase 4: Eksekusi Penuh Two-Tier (`NusantaraFact-250`)
1. **Tier 1 ($N=250 \times 4$ arm inti, gunakan *auto-resume* bertahap):**
   ```powershell
   python src/evaluation/experiment_runner.py --arms B1 B2 S3-Prose S3-Surgical --writer-model gemini/gemini-3.5-flash --reviewer-model groq/openai/gpt-oss-120b --cooldown 3
   ```
2. **Tier 2 ($N=80$ subset terstratifikasi: `B0`, `B3` Best-of-N, `S2` Same-Model):**
   ```powershell
   python src/evaluation/experiment_runner.py --arms B0 B3 S2 --strata long_tail multi_hop counterfactual out_of_context --writer-model gemini/gemini-3.5-flash --cooldown 3
   ```
3. **Evaluasi Dual-Judge:**
   - **Judge 1 (OpenAI Batch API 50% off, pakai Project API Key berbatas \$4,00):**
     ```powershell
     python src/evaluation/openai_batch_judge.py --prepare --model gpt-6-luna
     python src/evaluation/openai_batch_judge.py --submit --model gpt-6-luna --max-budget 4.0
     python src/evaluation/openai_batch_judge.py --collect <BATCH_ID> --model gpt-6-luna
     ```
   - **Judge 2 (Non-LLM Lokal `mDeBERTa-v3-xnli`, \$0):**
     ```powershell
     python src/evaluation/nli_judge.py
     ```
4. **Uji Injeksi Halusinasi 5-Kelas (*Confusion Matrix*, 200 kasus):**
   ```powershell
   python src/evaluation/hallucination_injection.py --reviewer-model groq/openai/gpt-oss-120b --max-samples 100
   ```

---

## Fase 5: Uji Statistik & Human Micro-Annotation ($\kappa$)
```powershell
python src/evaluation/statistical_analysis.py --production
python src/evaluation/statistical_analysis.py --ablation
python src/evaluation/statistical_analysis.py --human-template --arm-left S3-Prose --arm-right S3-Surgical
python src/evaluation/statistical_analysis.py --human-irr
```

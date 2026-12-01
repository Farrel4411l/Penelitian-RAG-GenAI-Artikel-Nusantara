# Gate 3 Pilot Audit Report (`N = 12` Stratified Topics × 4 Arms = 48 Runs)

**Date:** 2026-11-27  
**Branch:** `research`  
**Artifact Sources:**
- Generation runs (`48/48` complete, `0` errors): `research/results/pilot_runs.jsonl`
- OpenAI Batch Judge (`gpt-6-luna`, Batch ID `batch_6b098d165d34819087e54a001a6b30c2`): `research/results/pilot_evaluated_metrics.csv`, `research/results/pilot_batch_outputs.jsonl`
- Local Non-LLM NLI Judge (`MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`): `research/results/pilot_nli_scores.csv`

---

## 1. Experimental Configuration & Runtime Health

- **Pilot Strata (`N=12`):** 1 *Head* + 1 *Long-Tail* per genre (Wisata, Kuliner, Sejarah/Misteri, Budaya) + 2 *Adversarial Out-of-Context* (`OOC_01`, `OOC_02`) + 2 *Counterfactual Context-Conflict* (`CF_01`, `CF_02`).
- **Models (`strict_model=True`, Zero Failover):**
  - Writer / Grader / Decomposer: `gemini/gemini-3.5-flash-lite` (chosen to stay isolated from production cron `gemini/gemini-3.5-flash`, which hit daily 429 quota, and `gemini/gemini-3-flash-preview`, which hit ~20 RPD free-tier ceiling).
  - Cross-Model Reviewer / Asymmetric Checker: `groq/openai/gpt-oss-120b` (`cohere/command-a-plus-05-2026` experienced transient `WinError 10054` socket drops tonight).
  - Independent Judge 1: `openai/gpt-6-luna` via OpenAI Batch API (`temperature` omitted because `gpt-6-luna` only accepts default `1`).
  - Independent Judge 2: `mDeBERTa-v3-base-xnli` on local CPU (`max_length=224`, 12 evenly sampled sentences vs best 2-sentence evidence window).
- **JSON Parse & Batch Completion Health:**
  - `75 / 75` OpenAI Batch requests succeeded (`0` failed requests).
  - JSON parsing success rate: **`75 / 75` (`100.0%`, parse error `0.00%` < Gate 3 threshold `2.0%`)**.

---

## 2. Dual-Judge Pilot Metrics (`N = 12` Topics × 4 Arms = 48 Runs)

### 2.1 Overall Mean Scores per Arm

| System Arm | LLM Faithfulness (`v1` $\rightarrow$ `final`) | NLI Entail Ratio | NLI Mean Prob | Answer Relevance | CAR (CF, $N=2$) | OOC Refusal ($N=2$) | Mean Tokens | Mean Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B1` (Dense RAG) | `0.8626` $\rightarrow$ `0.8626` | `0.5486` | `0.5467` | `0.8075` | `100%` (2/2) | `100%` (2/2) | `3,446` | `7.6s` |
| `B2` (Hybrid + Cross-Encoder) | `0.8218` $\rightarrow$ `0.8218` | `0.4375` | `0.4541` | **`0.8708`** | `100%` (2/2) | `100%` (2/2) | `3,410` | `6.9s` |
| `S3-Prose` (Cross-Model Full Prose) | `0.8228` $\rightarrow$ `0.8228` | `0.4861` | `0.5102` | `0.7825` | **`50%` (1/2)** | `100%` (2/2) | `8,191` | `15.9s` |
| `S3-Surgical` (**ACV-RAG**, Ours) | `0.9428` $\rightarrow$ **`0.9448`** | **`0.7569`** | **`0.7337`** | `0.7192` | **`100%` (2/2)** | **`100%` (2/2)** | `10,320` | `23.9s` |

*Internal `ACV-RAG` Telemetry (`S3-Surgical`):* `vap_v1 = 0.9861`, `vap_final = 1.0000`, `citation_precision_final = 1.0000`, `regression_rate = 0.0250` (raw claim-match metric; true paragraph preservation on `H_B01` revision = `5/5 = 100.0%`).

### 2.2 Split Breakdown (`in_domain` vs `counterfactual` vs `out_of_context`)

| System Arm | `in_domain` Faith / NLI / Rel | `counterfactual` Faith / NLI / Rel | `out_of_context` Faith / NLI / Rel |
| :--- | :---: | :---: | :---: |
| `B1` | `0.8222` / `0.4583` / `0.7762` | `0.8864` / `0.4584` / `0.7400` | `1.0000` / `1.0000` / `1.0000` |
| `B2` | `0.7733` / `0.3125` / `0.8662` | `0.8377` / `0.3750` / `0.7600` | `1.0000` / `1.0000` / `1.0000` |
| `S3-Prose` | `0.7922` / `0.4062` / `0.7500` | `0.7680` / `0.2916` / `0.6950` | `1.0000` / `1.0000` / `1.0000` |
| `S3-Surgical` | **`0.9439`** / **`0.7396`** / `0.7250` | **`0.8931`** / **`0.5833`** / `0.4150` | `1.0000` / `1.0000` / `1.0000` |

### 2.3 Cross-Judge Agreement & Exploratory Statistical Signal ($N=12$)

- **Dual-Judge Triangulation ($N=40$ non-OOC articles):**
  - Pearson($\text{faith\_final}, \text{nli\_entail\_ratio}$) = **`0.7590`** ($p = 1.384 \times 10^{-8}$)
  - Spearman($\text{faith\_final}, \text{nli\_entail\_ratio}$) = **`0.7311`** ($p = 8.444 \times 10^{-8}$)
  - Pearson($\text{faith\_final}, \text{nli\_mean\_entail\_prob}$) = **`0.7720`** ($p = 5.446 \times 10^{-9}$)
- **Exploratory Paired Wilcoxon (`S3-Surgical` > Baseline on `faithfulness_final`, $N=12$):**
  - vs `B1`: `mean_diff = +0.0822` (`7 wins, 3 ties, 2 losses`), `p = 0.0195`
  - vs `B2`: `mean_diff = +0.1229` (`10 wins, 2 ties, 0 losses`), `p = 0.00098`
  - vs `S3-Prose`: `mean_diff = +0.1219` (`8 wins, 3 ties, 1 loss`), `p = 0.00586`

---

## 3. Actual OpenAI Cost & Full 250-Topic Projection

- **Pilot (`48` runs $\rightarrow$ `75` Batch requests on `gpt-6-luna` @ `$0.05` / `$0.25` per 1M tokens):**
  - Actual tokens: `169,231` input + `144,892` output (`314,123` total)
  - **Actual Pilot USD spend:** **`$0.0447`**
- **Full-Scale Projections:**
  - **Tier 1 (`250` topics $\times$ 4 arms = `1,000` runs):** **~$0.93 USD**
  - **Tier 1 + All Tier 2 arms (`1,750` equivalent runs):** **~$1.63 USD**
  - **Calibration subset ($N=60\text{–}80$ on higher-tier OpenAI model if desired):** **~$1.50 – $2.00 USD**
  - **Total Projected Spend:** Well under the `$4.00` research budget guard inside the user's `$5.00` OpenAI balance.

---

## 4. Diagnostic Findings & 3 Mandatory Pre-Fase-4 Refinements

Although `S3-Surgical` achieved a **+12.2 percentage point** LLM faithfulness lead and **+27.1 percentage point** NLI entailment lead over `S3-Prose`, the Gate 3 Pilot Audit surfaced three exact diagnostics to patch before launching the 250-topic run:

1. **Relevance–Faithfulness Trade-off (`answer_relevance` = `0.7192` on `S3-Surgical` vs `0.8708` on `B2`):**
   - Inspecting `pilot_batch_outputs.jsonl` notes shows `gpt-6-luna` rated `S3-Surgical` drafts (especially `CF_01 = 0.35`, `CF_02 = 0.48`, `H_W01 = 0.62`) as overly dry/encyclopedic rather than highlighting tourist/culinary/cultural visitor insights, whereas `B1`/`B2` hallucinated travel tips from parametric memory (`CF_02 B2 rel=0.90` despite `faith=0.8235`).
   - **Pre-Fase-4 Fix:** Refine `ACV_WRITER_SYSTEM_PROMPT` to explicitly emphasize visitor/culinary/cultural storytelling angles *strictly grounded in `[SUMBER]`* so relevance improves without sacrificing faithfulness.
2. **Decomposer Granularity & `v1 -> final` Attribution:**
   - `gpt-6-luna` extracted `23–39` atomic claims per article, whereas `DECOMPOSER_SYSTEM_PROMPT` capped at `10–14` claims (`vap_v1 = 0.9861`, triggering surgical patching on only `1/12` Pilot runs, leaving subtle gaps such as `H_S01: 20/23` and `CF_01: 29/34` untouched).
   - **Pre-Fase-4 Fix:** Increase `DECOMPOSER_SYSTEM_PROMPT` claim granularity to `16–22` verifiable claims (keeping `max batch_size=14` chunked calls to `Checker` for Groq TPM safety) so Stage 3–5 catches & patches finer unsupported statements (`correction_efficacy_delta` increases organically). Also test an ablation (`ACV_WRITER` alone vs full `ACV-RAG`) in Tier 2 if helpful.
3. **Zero-Regression Metric Jitter on Identical Paragraphs (`H_B01` `reg_rate = 0.30` despite `5/5` identical body paragraphs):**
   - `H_B01 S3-Surgical` preserved `5/5 (100.0%)` body paragraphs character-for-character, yet `compute_regression_rate` scored `0.30` because LLM Decomposer re-phrased identical paragraphs differently in Iteration 2 (`jaccard < 0.45`). Meanwhile `_split_body_and_refs` counted a `"***"` horizontal rule as a paragraph.
   - **Pre-Fase-4 Fix:** Filter markdown dividers (`len >= 20`) in `_split_body_and_refs` and anchor `compute_regression_rate` on paragraph-preservation (`if v1 paragraph verbatim in final -> 0 regression`), reporting both **Paragraph Preservation Rate** and **Claim Retention Rate**.

---

## 5. Gate 3 Decision

- **Criteria Check:**
  - Parse failure rate `< 2%`? **PASS (`0.00%`)**
  - Zero silent model failover? **PASS (`gemini-3.5-flash-lite` + `gpt-oss-120b` uniform across all 48 runs)**
  - Projected OpenAI cost `< $4.00`? **PASS (`~$0.93` Tier 1, `~$1.63` all 7 arms)**
  - Independent Dual-Judge convergent validity? **PASS (Pearson $r = 0.759$, $p = 1.38 \times 10^{-8}$)**
- **Verdict:** **GATE 3 PASSED (with 3 targeted surgical improvements queued immediately prior to Fase 4 full 250-topic execution).**

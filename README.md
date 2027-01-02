# Observed ED resource use and ESI discordance with a locally run LLM (MIMIC-IV-ED, external validation in MC-MED)

Analysis code for a manuscript in preparation (Narong Jongaramrueng).

**This repository contains code only. It contains no MIMIC or MC-MED data, no chief-complaint text and no model outputs.**

## Data access

MIMIC-IV (v3.1), MIMIC-IV-ED (v2.2), MIMIC-IV-Note (v2.2) and MC-MED (v1.0.1) are available on PhysioNet to credentialed users who have signed the data use agreement: <https://physionet.org/>. Row-level data and anything derived from it must not be shared, uploaded to online AI services or synchronized to cloud storage. The pipeline refuses to run if `data_dir` is inside OneDrive, iCloud or similar folders.

## What the pipeline does

| Step | Script | Purpose |
|---|---|---|
| 00 | `s00_check_env.py` | Check environment, locate MIMIC files, check disk encryption |
| 01 | `s01_ingest.py` | Convert `.csv.gz` files to Parquet (DuckDB) |
| 02 | `s02_cohort.py` | Analytic cohort and participant flow |
| 03a–c | `s03a_link_events.py`, `s03b_outcome.py`, `s03c_critical_outcomes.py` | ESI resource label (strict, primary, liberal) and 24-hour critical outcome |
| 04 | `s04_features.py` | Triage-time features only |
| 05a–d | `s05a_unique_cc.py`, `s05b_llm_cc.py`, `s05c_embed_cc.py`, `s05d_check_llm.py` | Local LLM labels (Qwen3-14B via Ollama) and embeddings (nomic-embed-text) of chief complaints |
| 06–07 | `s06_split.py`, `s07_matrix.py` | Era-based temporal split and modelling matrix |
| 08 | `s08_models.py` | Logistic regression, LightGBM, XGBoost across feature sets A–E |
| 09 | `s09a_descriptives.py`, `s09b_evaluate.py`, `s09c_table3.py` | Aggregate evaluation (bootstrap CIs, calibration, decision curves, nurse-versus-model comparison); counts below 11 are suppressed |
| 10 | `s10_shap_subgroups.py` | TreeSHAP and subgroup tables |
| 11 | `s11a_review_sample.py`, `s11b_review_agreement.py` | Blinded single-reviewer check of LLM labels |
| 05e | `s05e_prompt_train_check.py` | Prompt and string-selection check in the training era only; optional labelling of the missing training-era strings |
| 08b | `s08b_ablation.py` | Feature sets F, G and H: what the LLM labels add to words and embeddings |
| 08c | `s08c_trainera_labels.py` | Sensitivity analysis with the LLM label pool chosen from the training era only |
| 12 | `s12_mcmed_check.py` | MC-MED feasibility check (aggregate counts, no model) |
| 13a–c | `s13a_mcmed_build.py`, `s13b_mcmed_llm.py`, `s13c_external_validation.py` | External validation: harmonized features and outcomes, local LLM labels, evaluation without refitting on MC-MED |
| 14 | `s14_robustness.py` | Further checks with the fitted models (no refitting): stays removed by the year restriction, restricted resource labels, single-model thresholds, calibration by nurse-assigned level |
| 15 | `s15_lab_imaging.py` | Post hoc comparison of both databases on the closest common endpoint (laboratory and imaging only), patient characteristics at ESI 3-5, and calibration of the shared-predictor model by nurse-assigned level. Fits the shared-predictor model once more and stops if step 13c is not reproduced |

All outputs written to `outputs/` are aggregate tables with small cells suppressed.

## Running

```bash
cp config.example.yaml config.yaml      # then edit the three MIMIC paths
bash run_all.sh                         # steps 00-02: venv, ingest, cohort
# Local LLM services must be running: ollama pull qwen3:14b && ollama pull nomic-embed-text
source ~/venvs/edml/bin/activate        # created by run_all.sh; run the rest from the repository root
python src/s03a_link_events.py          # 03a-03c: link events, ESI resource label, critical outcomes
python src/s03b_outcome.py
python src/s03c_critical_outcomes.py
python src/s04_features.py              # triage-time features
python src/s05a_unique_cc.py            # distinct chief-complaint strings
python src/s05b_llm_cc.py --model qwen3:14b --top 30000   # local LLM labels (slow, resumable)
python src/s05d_check_llm.py            # aggregate check of the LLM labels
python src/s06_split.py                 # temporal train/validation/test split
zsh run_models.sh                       # 05c, 07-10: embeddings, matrix, models, evaluation, SHAP
python src/s09c_table3.py               # Table 3 (after run_models.sh; about 1 minute)
python src/s11a_review_sample.py        # optional: blinded review sample of LLM labels
python src/s11b_review_agreement.py     # optional: agreement, after the review file is completed
```

Added analyses (after the steps above):

```bash
python src/s08b_ablation.py --task resource               # sets F, G, H
python src/s08b_ablation.py --task critical
python src/s05e_prompt_train_check.py                     # aggregate check, no LLM call
python src/s05e_prompt_train_check.py --label-missing     # labels the missing training-era strings (slow, resumable)
python src/s08c_trainera_labels.py                        # after labelling has finished
# External validation: MC-MED CSV files in a local folder that is not synchronized to a cloud service
python src/s12_mcmed_check.py --dir ~/MC-MED
python src/s13a_mcmed_build.py --dir ~/MC-MED
python src/s13b_mcmed_llm.py                              # local LLM labels and embeddings (slow, resumable)
python src/s13c_external_validation.py
python src/s14_robustness.py --mcmed-dir ~/MC-MED
caffeinate -i python src/s15_lab_imaging.py               # about 3 minutes on an Apple M-series laptop
```

Local LLM services: [Ollama](https://ollama.com) 0.40.22 with `qwen3:14b` and `nomic-embed-text`. They are used only through `localhost`. The 30,000 most frequent chief-complaint strings are labelled (about 3 seconds per string on an Apple M-series laptop); the rest receive the label of the nearest labelled string in embedding space.

## Environment used

Python 3.12.16 (macOS arm64); DuckDB 2.0.1, pandas 3.1.2, scikit-learn 1.10.0, LightGBM 4.7.0, XGBoost 3.4.1, Optuna 5.1.0, SHAP 0.54.1. See `requirements.txt`. The random seed is set in `config.yaml` (`seed`).

## Versions

- **1.1.0** (January 2027): added step 15 (`s15_lab_imaging.py`). No earlier step was changed, and earlier results are unaffected.
- **1.0.0** (December 2026): first archived version, steps 00-14.

## Citation

Manuscript in preparation. Citation details will be added upon publication.

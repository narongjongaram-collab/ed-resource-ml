# ED resource need and ESI discordance with a locally run LLM (MIMIC-IV-ED)

Analysis code for the manuscript *Predicting Emergency Severity Index Resource Need at Triage With Machine Learning and Locally Deployed Large Language Models: An Era-Based Temporal Evaluation of ESI–Resource Discordance* (Narong Jongaramrueng; submitted to IEEE Access).

**This repository contains code only. It contains no MIMIC data, no chief-complaint text and no model outputs.**

## Data access

MIMIC-IV (v3.1), MIMIC-IV-ED (v2.2) and MIMIC-IV-Note are available on PhysioNet to credentialed users who have signed the data use agreement: <https://physionet.org/>. Row-level data and anything derived from it must not be shared, uploaded to online AI services or synchronized to cloud storage. The pipeline refuses to run if `data_dir` is inside OneDrive, iCloud or similar folders.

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

All outputs written to `outputs/` are aggregate tables with small cells suppressed.

## Running

```bash
cp config.example.yaml config.yaml      # then edit the three MIMIC paths
bash run_all.sh                         # steps 00-02: venv, ingest, cohort
# then run steps 03a ... 05b in order (see the table), then:
./run_models.sh                         # steps 05c-10
```

Local LLM services: [Ollama](https://ollama.com) 0.40.22 with `qwen3:14b` and `nomic-embed-text`. They are used only through `localhost`. The 30,000 most frequent chief-complaint strings are labelled (about 3 seconds per string on an Apple M-series laptop); the rest receive the label of the nearest labelled string in embedding space.

## Environment used

Python 3.12.16 (macOS arm64); DuckDB 2.0.1, pandas 3.1.2, scikit-learn 1.10.0, LightGBM 4.7.0, XGBoost 3.4.1, Optuna 5.1.0, SHAP 0.54.1. See `requirements.txt`. The random seed is set in `config.yaml` (`seed`).

## Citation

Please cite the manuscript once published. Until then: N. Jongaramrueng, "Predicting Emergency Severity Index resource need at triage with machine learning and locally deployed large language models," manuscript under review.

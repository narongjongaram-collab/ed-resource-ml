"""Step 04 — Triage-time feature table (no information from after triage).

Allowed at triage : demographics, arrival mode, triage vital signs, pain, chief complaint,
                    arrival time, and history strictly BEFORE this ED arrival (prior stays that
                    had already ended).
NOT used          : later vital signs, medrecon of this stay, pyxis, labs, imaging, disposition,
                    diagnosis, anything after `intime`. (disposition/admitted stay out of features.)

Row-level output (never share): data_dir/derived/features.parquet
Aggregate outputs (safe to share), outputs/:
    s04_feature_list.json      names, type and role of each column
    s04_feature_summary.csv    missingness and distribution of each feature (overall)
    s04_table1_by_esi.csv      Table 1: median [IQR] or n (%) by nurse ESI
    s04_vital_cleaning.csv     number of implausible values set to missing
"""
from __future__ import annotations

import pandas as pd

from common import connect, load_config, log, pq, write_json

# (column, low, high) in the units MIMIC-IV-ED uses (temperature in Fahrenheit)
VITAL_LIMITS = {
    "temperature": (80.0, 115.0), "heartrate": (20.0, 300.0), "resprate": (3.0, 100.0),
    "o2sat": (40.0, 100.0), "sbp": (30.0, 300.0), "dbp": (10.0, 200.0),
}
NUMERIC = ["age", "temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp", "pain_num",
           "map", "shock_index", "pulse_pressure", "arrival_hour", "arrival_dow", "arrival_month",
           "cc_n_chars", "cc_n_words",
           "prior_ed_visits_365d", "prior_ed_visits_30d", "prior_admissions_365d",
           "days_since_last_ed", "prior_esi_min_365d", "prior_esi_mean_365d"]
CATEGORICAL = ["gender", "arrival_transport", "pain_text_flag"]
MISSING_FLAGS = ["temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp", "pain_num"]
SUBGROUP_ONLY = ["race_group", "anchor_year_group"]          # reported, not model inputs
MIN_CELL = 11


def main() -> None:
    cfg = load_config()
    out, dd = cfg["output_dir"], cfg["derived_dir"]
    if not (dd / "cohort.parquet").exists():
        raise SystemExit("cohort.parquet not found. Run step 02 first.")
    con = connect(cfg)
    coh = (dd / "cohort.parquet").as_posix()

    # ---- vitals with plausibility limits ---------------------------------------------------
    cases = []
    for col, (lo, hi) in VITAL_LIMITS.items():
        cases.append(f"CASE WHEN TRY_CAST(t.{col} AS DOUBLE) BETWEEN {lo} AND {hi} "
                     f"THEN TRY_CAST(t.{col} AS DOUBLE) END AS {col}")
    con.execute(f"""
        CREATE TEMP TABLE base AS
        SELECT c.stay_id, c.subject_id, c.intime, c.outtime, c.esi_nurse, c.anchor_year_group,
               c.age_at_visit AS age, c.gender, c.arrival_transport, c.race,
               {', '.join(cases)},
               TRY_CAST(CAST(t.pain AS VARCHAR) AS DOUBLE)                      AS pain_raw,
               CAST(t.pain AS VARCHAR)                                          AS pain_str,
               LOWER(TRIM(COALESCE(t.chiefcomplaint, '')))                      AS cc_text
        FROM '{coh}' c
        LEFT JOIN {pq(cfg, 'triage')} t USING (stay_id)""")

    # count of implausible values (aggregate)
    cl = []
    for col, (lo, hi) in VITAL_LIMITS.items():
        n_raw, n_ok = con.execute(f"""
            SELECT COUNT(TRY_CAST(t.{col} AS DOUBLE)),
                   COUNT(CASE WHEN TRY_CAST(t.{col} AS DOUBLE) BETWEEN {lo} AND {hi} THEN 1 END)
            FROM '{coh}' c JOIN {pq(cfg, 'triage')} t USING (stay_id)""").fetchone()
        cl.append({"vital": col, "lower": lo, "upper": hi, "n_recorded": int(n_raw),
                   "n_set_missing": int(n_raw - n_ok)})
    pd.DataFrame(cl).to_csv(out / "s04_vital_cleaning.csv", index=False)

    # ---- prior-visit history (strictly earlier, already finished stays) ----------------------
    con.execute(f"""
        CREATE TEMP TABLE prior AS
        SELECT b.stay_id,
               COUNT(p.stay_id)                                                          AS prior_ed_visits_365d,
               COUNT(CASE WHEN p.intime >= b.intime - INTERVAL 30 DAY THEN 1 END)        AS prior_ed_visits_30d,
               COUNT(CASE WHEN UPPER(p.disposition) = 'ADMITTED' THEN 1 END)             AS prior_admissions_365d,
               MIN(p.esi_nurse)                                                          AS prior_esi_min_365d,
               AVG(p.esi_nurse)                                                          AS prior_esi_mean_365d
        FROM base b
        LEFT JOIN '{coh}' p
               ON p.subject_id = b.subject_id
              AND p.outtime <= b.intime
              AND p.intime >= b.intime - INTERVAL 365 DAY
        GROUP BY b.stay_id""")
    con.execute(f"""
        CREATE TEMP TABLE lastvisit AS
        SELECT b.stay_id,
               DATE_DIFF('hour', MAX(p.outtime), b.intime) / 24.0 AS days_since_last_ed
        FROM base b
        LEFT JOIN '{coh}' p ON p.subject_id = b.subject_id AND p.outtime <= b.intime
        GROUP BY b.stay_id, b.intime""")

    # ---- assemble ----------------------------------------------------------------------------
    flags = ",\n".join(f"({c} IS NULL)::INT AS {c}_missing" for c in MISSING_FLAGS)
    con.execute(f"""
        CREATE TEMP TABLE feat AS
        SELECT b.stay_id, b.subject_id, b.anchor_year_group, b.esi_nurse,
               b.age, b.gender, b.arrival_transport,
               CASE WHEN UPPER(b.race) LIKE 'WHITE%' THEN 'White'
                    WHEN UPPER(b.race) LIKE 'BLACK%' THEN 'Black'
                    WHEN UPPER(b.race) LIKE 'HISPANIC%' OR UPPER(b.race) LIKE 'SOUTH AMERICAN%' THEN 'Hispanic/Latino'
                    WHEN UPPER(b.race) LIKE 'ASIAN%' THEN 'Asian'
                    WHEN UPPER(b.race) IN ('UNKNOWN', 'UNABLE TO OBTAIN', 'PATIENT DECLINED TO ANSWER') OR b.race IS NULL
                         THEN 'Unknown' ELSE 'Other' END AS race_group,
               b.temperature, b.heartrate, b.resprate, b.o2sat, b.sbp, b.dbp,
               CASE WHEN b.pain_raw BETWEEN 0 AND 10 THEN b.pain_raw END AS pain_num,
               (b.pain_raw IS NULL AND b.pain_str IS NOT NULL AND TRIM(b.pain_str) <> '')::INT AS pain_text_flag,
               (b.dbp + (b.sbp - b.dbp) / 3.0)          AS map,
               b.heartrate / NULLIF(b.sbp, 0)           AS shock_index,
               (b.sbp - b.dbp)                          AS pulse_pressure,
               EXTRACT(hour FROM b.intime)::INT         AS arrival_hour,
               EXTRACT(dow  FROM b.intime)::INT         AS arrival_dow,
               EXTRACT(month FROM b.intime)::INT        AS arrival_month,
               LENGTH(b.cc_text)                        AS cc_n_chars,
               CASE WHEN b.cc_text = '' THEN 0
                    ELSE LENGTH(b.cc_text) - LENGTH(REPLACE(b.cc_text, ' ', '')) + 1 END AS cc_n_words,
               COALESCE(p.prior_ed_visits_365d, 0)      AS prior_ed_visits_365d,
               COALESCE(p.prior_ed_visits_30d, 0)       AS prior_ed_visits_30d,
               COALESCE(p.prior_admissions_365d, 0)     AS prior_admissions_365d,
               l.days_since_last_ed,
               p.prior_esi_min_365d, p.prior_esi_mean_365d,
               {flags},
               b.cc_text
        FROM base b
        LEFT JOIN prior p USING (stay_id)
        LEFT JOIN lastvisit l USING (stay_id)""")
    dst = (dd / "features.parquet").as_posix()
    con.execute(f"COPY feat TO '{dst}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    n = con.execute("SELECT COUNT(*) FROM feat").fetchone()[0]
    log(f"Row-level features written (do not share): {dst}  ({n:,} stays)")

    # ---- aggregate outputs -----------------------------------------------------------------
    miss_cols = [f"{c}_missing" for c in MISSING_FLAGS]
    model_features = NUMERIC + CATEGORICAL + miss_cols
    write_json(out / "s04_feature_list.json", {
        "numeric": NUMERIC, "categorical": CATEGORICAL, "missing_flags": miss_cols,
        "text": ["cc_text (used in step 05/07 only)"],
        "subgroup_only_not_model_inputs": SUBGROUP_ONLY,
        "id_and_label_columns": ["stay_id", "subject_id", "anchor_year_group", "esi_nurse"],
        "excluded_post_triage": ["disposition", "admitted", "later vitalsign", "medrecon (this stay)",
                                 "pyxis", "labs", "imaging", "diagnosis"],
        "n_model_features_without_text": len(model_features),
    })

    rows = []
    for c in NUMERIC:
        r = con.execute(f"""SELECT COUNT(*) - COUNT({c}), MEDIAN({c}), QUANTILE_CONT({c}, 0.25),
                                   QUANTILE_CONT({c}, 0.75) FROM feat""").fetchone()
        rows.append({"feature": c, "type": "numeric", "n_missing": int(r[0]),
                     "pct_missing": round(100 * r[0] / n, 2),
                     "median": r[1], "q1": r[2], "q3": r[3]})
    for c in CATEGORICAL + SUBGROUP_ONLY:
        for k, v in con.execute(f"SELECT CAST({c} AS VARCHAR), COUNT(*) FROM feat GROUP BY 1 ORDER BY 2 DESC").fetchall():
            if v >= MIN_CELL:
                rows.append({"feature": c, "type": "categorical", "level": k, "n": int(v),
                             "pct": round(100 * v / n, 2)})
    pd.DataFrame(rows).to_csv(out / "s04_feature_summary.csv", index=False)

    t1 = []
    for esi in [None, 1, 2, 3, 4, 5]:
        where = "" if esi is None else f"WHERE esi_nurse = {esi}"
        lab = "all" if esi is None else str(esi)
        ns = con.execute(f"SELECT COUNT(*) FROM feat {where}").fetchone()[0]
        t1.append({"esi_nurse": lab, "variable": "n_stays", "level": "", "value": int(ns)})
        for c in NUMERIC:
            r = con.execute(f"SELECT MEDIAN({c}), QUANTILE_CONT({c}, 0.25), QUANTILE_CONT({c}, 0.75) "
                            f"FROM feat {where}").fetchone()
            t1.append({"esi_nurse": lab, "variable": c, "level": "median [IQR]",
                       "value": None if r[0] is None else f"{r[0]:.1f} [{r[1]:.1f}-{r[2]:.1f}]"})
        for c in CATEGORICAL + ["race_group"]:
            for k, v in con.execute(f"SELECT CAST({c} AS VARCHAR), COUNT(*) FROM feat {where} "
                                    f"GROUP BY 1 ORDER BY 1").fetchall():
                if v >= MIN_CELL:
                    t1.append({"esi_nurse": lab, "variable": c, "level": k,
                               "value": f"{v} ({100 * v / ns:.1f}%)"})
    pd.DataFrame(t1).to_csv(out / "s04_table1_by_esi.csv", index=False)
    log("Aggregate outputs written: s04_feature_list.json, s04_feature_summary.csv, "
        "s04_table1_by_esi.csv, s04_vital_cleaning.csv")


if __name__ == "__main__":
    main()

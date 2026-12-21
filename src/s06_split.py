"""Step 06 — Temporal train / validation / test split.

anchor_year_group is a property of the PATIENT (all of a patient's stays share it), so splitting
by it is automatically patient-level: no patient appears in more than one split.

    train       2008 - 2010, 2011 - 2013
    validation  2014 - 2016      (hyper-parameter tuning, early stopping, calibration choice)
    test        2017 - 2019      (touched once, for the final report)

Prospective safeguard: stays of train/validation patients whose estimated calendar year is later than
TRAIN_VALID_MAX_YEAR (2017) are flagged `use_primary = 0` and left out of the primary analysis, so
that every training/validation stay precedes every test stay (test stays are estimated 2018-2019).
They are kept for a sensitivity analysis (all stays).

Caveat reported in the paper: anchor_year_group is the year range of the patient's anchor year;
later stays of the same patient can fall in later calendar years. `est_year` (group start + 1 +
offset from the anchor year) is written to quantify that overlap.

Row-level output (never share): data_dir/derived/split.parquet  (stay_id, subject_id, split, est_year, use_primary)
Aggregate outputs (safe to share), outputs/:
    s06_split_summary.csv        stays/patients, ESI mix, resource class, critical events per split
    s06_est_year_counts.csv      stays per anchor group x estimated year
    s06_est_year_by_group.csv    estimated calendar-year range of stays within each anchor group
"""
from __future__ import annotations

import pandas as pd

from common import connect, fail, load_config, log

TRAIN_VALID_MAX_YEAR = 2017
SPLIT = {"2008 - 2010": "train", "2011 - 2013": "train", "2014 - 2016": "valid", "2017 - 2019": "test"}


def main() -> None:
    cfg = load_config()
    dd, out = cfg["derived_dir"], cfg["output_dir"]
    for f in ("cohort", "outcome", "critical"):
        if not (dd / f"{f}.parquet").exists():
            fail(f"{f}.parquet not found. Run steps 02-03 first.")
    con = connect(cfg)
    m = pd.DataFrame({"anchor_year_group": list(SPLIT), "split": list(SPLIT.values())})
    con.register("m", m)
    con.execute(f"""
        CREATE TEMP TABLE sp AS
        SELECT c.stay_id, c.subject_id, c.anchor_year_group, m.split,
               CAST(SUBSTR(c.anchor_year_group, 1, 4) AS INTEGER) + 1
                 + (EXTRACT(year FROM c.intime) - c.anchor_year)::INT AS est_year
        FROM '{(dd / 'cohort.parquet').as_posix()}' c LEFT JOIN m USING (anchor_year_group)""")
    con.execute(f"""CREATE TEMP TABLE sp2 AS SELECT *,
                    (split = 'test' OR est_year <= {TRAIN_VALID_MAX_YEAR})::INT AS use_primary FROM sp""")
    con.execute("DROP TABLE sp"); con.execute("ALTER TABLE sp2 RENAME TO sp")
    unk = con.execute("SELECT COUNT(*) FROM sp WHERE split IS NULL").fetchone()[0]
    if unk:
        fail(f"{unk} stays have an unknown anchor_year_group")
    con.execute(f"COPY sp TO '{(dd / 'split.parquet').as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)")

    df = con.execute(f"""
        SELECT s.split, s.use_primary,
               COUNT(*) AS n_stays, COUNT(DISTINCT s.subject_id) AS n_patients,
               ROUND(100*AVG((o.esi_nurse = 1)::INT), 1) AS pct_esi1,
               ROUND(100*AVG((o.esi_nurse = 2)::INT), 1) AS pct_esi2,
               ROUND(100*AVG((o.esi_nurse = 3)::INT), 1) AS pct_esi3,
               ROUND(100*AVG((o.esi_nurse = 4)::INT), 1) AS pct_esi4,
               ROUND(100*AVG((o.esi_nurse = 5)::INT), 1) AS pct_esi5,
               SUM((o.esi_nurse >= 3)::INT) AS n_esi3to5,
               SUM((o.esi_nurse >= 3 AND o.res_class_primary = 2)::INT) AS n_esi3to5_res2plus,
               SUM((o.esi_nurse >= 4 AND o.res_class_primary = 2)::INT) AS n_res_undertriage_esi4to5,
               SUM((o.esi_nurse >= 3 AND k.crit_24h = 1)::INT) AS n_crit24h_esi3to5
        FROM sp s
        JOIN '{(dd / 'outcome.parquet').as_posix()}' o USING (stay_id)
        JOIN '{(dd / 'critical.parquet').as_posix()}' k USING (stay_id)
        GROUP BY 1, 2 ORDER BY CASE s.split WHEN 'train' THEN 1 WHEN 'valid' THEN 2 ELSE 3 END, 2 DESC""").df()
    df.to_csv(out / "s06_split_summary.csv", index=False)
    log("\n" + df.to_string(index=False))
    con.execute("""COPY (SELECT anchor_year_group, MIN(est_year) AS est_year_min,
                           QUANTILE_CONT(est_year, 0.05) AS p05, MEDIAN(est_year) AS median,
                           QUANTILE_CONT(est_year, 0.95) AS p95, MAX(est_year) AS est_year_max
                    FROM sp GROUP BY 1 ORDER BY 1)
                    TO '%s' (FORMAT CSV, HEADER)""" % (out / "s06_est_year_by_group.csv").as_posix())
    con.execute("""COPY (SELECT anchor_year_group, est_year, COUNT(*) AS n_stays FROM sp
                    GROUP BY 1, 2 HAVING COUNT(*) >= 11 ORDER BY 1, 2)
                    TO '%s' (FORMAT CSV, HEADER)""" % (out / "s06_est_year_counts.csv").as_posix())
    log("Written: s06_split_summary.csv, s06_est_year_by_group.csv, s06_est_year_counts.csv")


if __name__ == "__main__":
    main()

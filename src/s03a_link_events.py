"""Step 03a — Link laboratory, imaging and ED-medication events to each ED stay, then profile them.

Why a separate profiling step: the ESI resource definition depends on WHAT was ordered
(which imaging modality, whether a medication was IV/IM/nebulized). Pyxis has no route field
and radiology has no modality field, so classification rules must be built from the actual
exam names and drug names in this dataset. This step writes aggregate frequency tables
(small cells < 11 suppressed) so the rules can be written without looking at row-level data.

Row-level outputs (never share), in data_dir/derived/:
    ed_labs.parquet      stay_id, itemid, charttime           (lab collected during the ED stay)
    ed_imaging.parquet   stay_id, note_id, charttime, exam_name, cpt_code
    ed_pyxis.parquet     stay_id, charttime, name, gsn        (medication dispensed in the ED)

Aggregate outputs (safe to share), in outputs/:
    s03a_coverage.csv        % of stays with any lab / imaging note / pyxis record, by stratum
    s03a_lab_items.csv       lab items by number of stays
    s03a_exam_names.csv      radiology exam names (and CPT) by number of stays
    s03a_pyxis_names.csv     dispensed medication names by number of stays
    s03a_summary.json
"""
from __future__ import annotations

import pandas as pd

from common import connect, load_config, log, pq, write_json

MIN_CELL = 11  # suppress any count below this in shared outputs


def suppress(df: pd.DataFrame, count_cols: list[str]) -> pd.DataFrame:
    keep = (df[count_cols] >= MIN_CELL).all(axis=1)
    return df[keep].reset_index(drop=True)


def main() -> None:
    cfg = load_config()
    res = cfg.get("resources", {}) or {}
    after_out = int(res.get("imaging_after_out_min", 0))
    out = cfg["output_dir"]
    con = connect(cfg)

    cohort = (cfg["derived_dir"] / "cohort.parquet").as_posix()
    if not (cfg["derived_dir"] / "cohort.parquet").exists():
        raise SystemExit("cohort.parquet not found. Run step 02 first.")
    con.execute(f"""CREATE TEMP TABLE cohort AS
                    SELECT stay_id, subject_id, intime, outtime, esi_nurse, admitted,
                           anchor_year_group FROM '{cohort}'""")
    n_cohort = con.execute("SELECT COUNT(*) FROM cohort").fetchone()[0]
    log(f"Cohort stays: {n_cohort:,}")

    # ---- Labs collected during the ED stay -------------------------------------------------
    log("Linking laboratory events (largest table; a few minutes) ...")
    dst = (cfg["derived_dir"] / "ed_labs.parquet").as_posix()
    con.execute(f"""
        COPY (
            SELECT c.stay_id, l.itemid, l.charttime
            FROM cohort c
            JOIN (SELECT subject_id, itemid, TRY_CAST(charttime AS TIMESTAMP) AS charttime
                  FROM {pq(cfg, 'labevents')}) l
              ON l.subject_id = c.subject_id
             AND l.charttime BETWEEN c.intime AND c.outtime
        ) TO '{dst}' (FORMAT PARQUET, COMPRESSION ZSTD)""")
    con.execute(f"CREATE TEMP VIEW ed_labs AS SELECT * FROM '{dst}'")
    log(f"  lab rows linked: {con.execute('SELECT COUNT(*) FROM ed_labs').fetchone()[0]:,}")

    # ---- Radiology exams during the ED stay ------------------------------------------------
    log("Linking radiology exams ...")
    dst = (cfg["derived_dir"] / "ed_imaging.parquet").as_posix()
    con.execute(f"""
        CREATE TEMP TABLE rad_detail AS
        SELECT note_id, field_ordinal,
               MAX(CASE WHEN field_name = 'exam_name' THEN field_value END) AS exam_name,
               MAX(CASE WHEN field_name = 'cpt_code'  THEN field_value END) AS cpt_code
        FROM {pq(cfg, 'radiology_detail')}
        WHERE field_name IN ('exam_name', 'cpt_code')
        GROUP BY note_id, field_ordinal""")
    con.execute(f"""
        COPY (
            SELECT c.stay_id, r.note_id, r.charttime, d.exam_name, d.cpt_code
            FROM cohort c
            JOIN (SELECT note_id, subject_id, TRY_CAST(charttime AS TIMESTAMP) AS charttime
                  FROM {pq(cfg, 'radiology')}) r
              ON r.subject_id = c.subject_id
             AND r.charttime BETWEEN c.intime AND c.outtime + INTERVAL {after_out} MINUTE
            LEFT JOIN rad_detail d ON d.note_id = r.note_id
        ) TO '{dst}' (FORMAT PARQUET, COMPRESSION ZSTD)""")
    con.execute(f"CREATE TEMP VIEW ed_imaging AS SELECT * FROM '{dst}'")
    log(f"  imaging rows linked: {con.execute('SELECT COUNT(*) FROM ed_imaging').fetchone()[0]:,}")

    # ---- Pyxis (ED medication dispensing) --------------------------------------------------
    log("Linking pyxis ...")
    dst = (cfg["derived_dir"] / "ed_pyxis.parquet").as_posix()
    con.execute(f"""
        COPY (
            SELECT p.stay_id, TRY_CAST(p.charttime AS TIMESTAMP) AS charttime, p.name, p.gsn
            FROM {pq(cfg, 'pyxis')} p
            JOIN cohort c USING (stay_id)
        ) TO '{dst}' (FORMAT PARQUET, COMPRESSION ZSTD)""")
    con.execute(f"CREATE TEMP VIEW ed_pyxis AS SELECT * FROM '{dst}'")
    log(f"  pyxis rows linked: {con.execute('SELECT COUNT(*) FROM ed_pyxis').fetchone()[0]:,}")

    # ---- Coverage by stratum (aggregate) ---------------------------------------------------
    con.execute("""
        CREATE TEMP TABLE flags AS
        SELECT c.*,
               EXISTS (SELECT 1 FROM ed_labs    x WHERE x.stay_id = c.stay_id) AS any_lab,
               EXISTS (SELECT 1 FROM ed_imaging x WHERE x.stay_id = c.stay_id) AS any_imaging,
               EXISTS (SELECT 1 FROM ed_pyxis   x WHERE x.stay_id = c.stay_id) AS any_pyxis
        FROM cohort c""")
    parts = []
    for label, col in [("overall", "'all'"), ("esi_nurse", "CAST(esi_nurse AS VARCHAR)"),
                       ("anchor_year_group", "anchor_year_group"),
                       ("admitted", "CAST(admitted AS VARCHAR)")]:
        parts.append(con.execute(f"""
            SELECT '{label}' AS stratum, {col} AS level, COUNT(*) AS n_stays,
                   ROUND(100*AVG(any_lab::INT), 1)     AS pct_any_lab,
                   ROUND(100*AVG(any_imaging::INT), 1) AS pct_any_imaging_note,
                   ROUND(100*AVG(any_pyxis::INT), 1)   AS pct_any_pyxis
            FROM flags GROUP BY 2 ORDER BY 2""").df())
    cov = suppress(pd.concat(parts, ignore_index=True), ["n_stays"])
    cov.to_csv(out / "s03a_coverage.csv", index=False)

    # ---- Frequency tables (aggregate, suppressed) -----------------------------------------
    labs = con.execute(f"""
        SELECT x.itemid, d.label, d.fluid, d.category, COUNT(DISTINCT x.stay_id) AS n_stays
        FROM ed_labs x LEFT JOIN {pq(cfg, 'd_labitems')} d USING (itemid)
        GROUP BY ALL ORDER BY n_stays DESC LIMIT 600""").df()
    suppress(labs, ["n_stays"]).to_csv(out / "s03a_lab_items.csv", index=False)

    exams = con.execute("""
        SELECT exam_name, cpt_code, COUNT(DISTINCT stay_id) AS n_stays, COUNT(*) AS n_exams
        FROM ed_imaging WHERE exam_name IS NOT NULL
        GROUP BY ALL ORDER BY n_stays DESC LIMIT 800""").df()
    suppress(exams, ["n_stays"]).to_csv(out / "s03a_exam_names.csv", index=False)

    meds = con.execute("""
        SELECT name, COUNT(DISTINCT stay_id) AS n_stays, COUNT(*) AS n_dispenses
        FROM ed_pyxis WHERE name IS NOT NULL
        GROUP BY ALL ORDER BY n_stays DESC LIMIT 800""").df()
    suppress(meds, ["n_stays"]).to_csv(out / "s03a_pyxis_names.csv", index=False)

    summary = {
        "cohort_stays": int(n_cohort),
        "imaging_after_out_min": after_out,
        "stays_with_any_lab": int(con.execute("SELECT SUM(any_lab::INT) FROM flags").fetchone()[0]),
        "stays_with_any_imaging_note": int(con.execute("SELECT SUM(any_imaging::INT) FROM flags").fetchone()[0]),
        "stays_with_any_pyxis": int(con.execute("SELECT SUM(any_pyxis::INT) FROM flags").fetchone()[0]),
        "distinct_lab_items": int(con.execute("SELECT COUNT(DISTINCT itemid) FROM ed_labs").fetchone()[0]),
        "distinct_exam_names": int(con.execute(
            "SELECT COUNT(DISTINCT exam_name) FROM ed_imaging").fetchone()[0]),
        "distinct_pyxis_names": int(con.execute(
            "SELECT COUNT(DISTINCT name) FROM ed_pyxis").fetchone()[0]),
        "min_cell_suppression": MIN_CELL,
    }
    write_json(out / "s03a_summary.json", summary)
    log("Aggregate outputs written: s03a_coverage.csv, s03a_lab_items.csv, s03a_exam_names.csv, "
        "s03a_pyxis_names.csv, s03a_summary.json")


if __name__ == "__main__":
    main()

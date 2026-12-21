"""Step 03c — Resource-independent critical outcomes (ICU admission and death after ED arrival).

Why: ESI resource counts miss ECG, consultations, procedures and IV fluids, which biases
overtriage upward and undertriage downward. Critical outcomes do not depend on observing those
resources, so they give a robust second definition of undertriage in ESI 3-5.

Definitions (time zero = ED arrival, `intime`):
    ed_death        disposition = EXPIRED
    icu_24h         first ICU stay of the linked admission starts within 24 h of ED arrival
    icu_48h         same, within 48 h
    death_24h       ED death, or in-hospital death (admissions.deathtime) within 24 h
    death_48h       same, within 48 h
    crit_24h        icu_24h OR death_24h          (main critical-outcome composite)
    crit_48h        icu_48h OR death_48h
    hosp_death      hospital_expire_flag = 1 (descriptive; any time during the admission)
Linkage is by ED stay's hadm_id (present only for stays that became admissions).

Row-level output (never share): data_dir/derived/critical.parquet
Aggregate outputs (safe to share), outputs/:
    s03c_critical_by_esi.csv     counts and % of each outcome by nurse ESI
    s03c_critical_vs_resource.csv  critical-outcome rate by nurse ESI x resource class (primary)
    s03c_summary.json
"""
from __future__ import annotations

import pandas as pd

from common import connect, fail, load_config, log, pq, table_file, write_json

MIN_CELL = 11


def main() -> None:
    cfg = load_config()
    out, dd = cfg["output_dir"], cfg["derived_dir"]
    for f in ("cohort", "outcome"):
        if not (dd / f"{f}.parquet").exists():
            fail(f"{f}.parquet not found. Run steps 02 and 03b first.")
    con = connect(cfg)

    # icustays: small table, converted here so step 01 need not change
    icu_dir = cfg["mimic"]["hosp_dir"].parent / "icu"
    icu_pq = cfg["parquet_dir"] / "icustays.parquet"
    if not icu_pq.exists():
        src = table_file(icu_dir, "icustays")
        if src is None:
            fail(f"icustays.csv.gz not found in {icu_dir}")
        con.execute(f"""COPY (SELECT * FROM read_csv('{src.as_posix()}', header=true, sample_size=-1))
                        TO '{icu_pq.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)""")
        log(f"icustays converted from {src}")

    coh = (dd / "cohort.parquet").as_posix()
    con.execute(f"""
        CREATE TEMP TABLE first_icu AS
        SELECT hadm_id, MIN(TRY_CAST(intime AS TIMESTAMP)) AS icu_in
        FROM {pq(cfg, 'icustays')} GROUP BY hadm_id""")
    con.execute(f"""
        CREATE TEMP TABLE adm AS
        SELECT hadm_id, TRY_CAST(deathtime AS TIMESTAMP) AS deathtime,
               hospital_expire_flag
        FROM {pq(cfg, 'admissions')}""")
    con.execute(f"""
        CREATE TEMP TABLE crit0 AS
        SELECT c.stay_id, c.esi_nurse, c.anchor_year_group,
               (UPPER(c.disposition) = 'EXPIRED')::INT AS ed_death,
               COALESCE((f.icu_in BETWEEN c.intime AND c.intime + INTERVAL 24 HOUR)::INT, 0) AS icu_24h,
               COALESCE((f.icu_in BETWEEN c.intime AND c.intime + INTERVAL 48 HOUR)::INT, 0) AS icu_48h,
               COALESCE((a.deathtime <= c.intime + INTERVAL 24 HOUR)::INT, 0) AS hdeath_24h,
               COALESCE((a.deathtime <= c.intime + INTERVAL 48 HOUR)::INT, 0) AS hdeath_48h,
               COALESCE(a.hospital_expire_flag, 0)::INT AS hosp_death
        FROM '{coh}' c
        LEFT JOIN first_icu f ON f.hadm_id = c.hadm_id
        LEFT JOIN adm a ON a.hadm_id = c.hadm_id""")
    con.execute("""
        CREATE TEMP TABLE critical AS
        SELECT *,
               GREATEST(ed_death, hdeath_24h) AS death_24h,
               GREATEST(ed_death, hdeath_48h) AS death_48h,
               GREATEST(icu_24h, ed_death, hdeath_24h) AS crit_24h,
               GREATEST(icu_48h, ed_death, hdeath_48h) AS crit_48h
        FROM crit0""")
    dst = (dd / "critical.parquet").as_posix()
    con.execute(f"COPY critical TO '{dst}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    log(f"Row-level critical outcomes written (do not share): {dst}")

    by_esi = con.execute("""
        SELECT esi_nurse, COUNT(*) AS n_stays,
               SUM(icu_24h) AS icu_24h, SUM(death_24h) AS death_24h, SUM(crit_24h) AS crit_24h,
               SUM(crit_48h) AS crit_48h, SUM(ed_death) AS ed_death, SUM(hosp_death) AS hosp_death,
               ROUND(100*AVG(icu_24h), 2) AS pct_icu_24h,
               ROUND(100*AVG(death_24h), 2) AS pct_death_24h,
               ROUND(100*AVG(crit_24h), 2) AS pct_crit_24h,
               ROUND(100*AVG(crit_48h), 2) AS pct_crit_48h,
               ROUND(100*AVG(hosp_death), 2) AS pct_hosp_death
        FROM critical GROUP BY 1 ORDER BY 1""").df()
    by_esi.to_csv(out / "s03c_critical_by_esi.csv", index=False)

    vs = con.execute(f"""
        SELECT k.esi_nurse, o.res_class_primary AS resource_class, COUNT(*) AS n_stays,
               SUM(k.crit_24h) AS crit_24h, ROUND(100*AVG(k.crit_24h), 2) AS pct_crit_24h
        FROM critical k JOIN '{(dd / 'outcome.parquet').as_posix()}' o USING (stay_id)
        GROUP BY 1, 2 ORDER BY 1, 2""").df()
    vs = vs[vs["n_stays"] >= MIN_CELL]
    vs.to_csv(out / "s03c_critical_vs_resource.csv", index=False)

    write_json(out / "s03c_summary.json", {
        "n_stays": int(by_esi["n_stays"].sum()),
        "crit_24h_total": int(by_esi["crit_24h"].sum()),
        "crit_24h_esi_3_to_5": int(by_esi[by_esi["esi_nurse"] >= 3]["crit_24h"].sum()),
        "stays_esi_3_to_5": int(by_esi[by_esi["esi_nurse"] >= 3]["n_stays"].sum()),
        "linkage": "ED stay hadm_id -> icustays / admissions (admitted stays only)",
    })
    log("Aggregate outputs written: s03c_critical_by_esi.csv, s03c_critical_vs_resource.csv, s03c_summary.json")


if __name__ == "__main__":
    main()

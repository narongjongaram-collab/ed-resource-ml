"""Step 02 — Build the analytic cohort and the TRIPOD+AI participant flowchart.

Inclusion : adult (>= 18 y at visit) ED stays with a triage record and an ESI level.
Exclusion : ED length of stay < 10 min or > 72 h (or missing/negative),
            left without being seen, expired (proxy for death before evaluation).

Row-level output (never share): data/derived/cohort.parquet
Aggregate outputs (safe to share):
    outputs/s02_flowchart.csv / .md   — counts at each step (stays and patients)
    outputs/s02_cohort_summary.json   — ESI, disposition, anchor_year_group, arrival distributions
"""
from __future__ import annotations

import pandas as pd

from common import connect, load_config, log, pq, write_json


def counts(con, table: str) -> tuple[int, int]:
    n, p = con.execute(f"SELECT COUNT(*), COUNT(DISTINCT subject_id) FROM {table}").fetchone()
    return int(n), int(p)


def main() -> None:
    cfg = load_config()
    c = cfg["cohort"]
    con = connect(cfg)
    steps: list[dict] = []

    def record(label: str, table: str) -> None:
        n, p = counts(con, table)
        prev = steps[-1]["stays"] if steps else None
        steps.append({"step": label, "stays": n, "patients": p,
                      "excluded_stays": (prev - n) if prev is not None else None})
        log(f"{label:<55} stays={n:>8,}  patients={p:>7,}")

    # 0. All ED stays, with patient anchors for age and the temporal split
    con.execute(f"""
        CREATE TEMP TABLE s0 AS
        SELECT e.subject_id, e.hadm_id, e.stay_id, e.intime, e.outtime,
               e.gender, e.race, e.arrival_transport, e.disposition,
               p.anchor_age, p.anchor_year, p.anchor_year_group,
               p.anchor_age + (EXTRACT(year FROM e.intime) - p.anchor_year) AS age_at_visit,
               DATE_DIFF('second', e.intime, e.outtime) / 60.0               AS ed_los_min
        FROM {pq(cfg, 'edstays')} e
        LEFT JOIN {pq(cfg, 'patients')} p USING (subject_id)
    """)
    record("All ED stays (MIMIC-IV-ED 2.2)", "s0")

    # 1. Has a triage record
    con.execute(f"""
        CREATE TEMP TABLE s1 AS
        SELECT s0.*, CAST(t.acuity AS INTEGER) AS esi_nurse
        FROM s0 JOIN {pq(cfg, 'triage')} t USING (subject_id, stay_id)
    """)
    record("With a triage record", "s1")

    # 2. ESI recorded
    con.execute("CREATE TEMP TABLE s2 AS SELECT * FROM s1 WHERE esi_nurse IS NOT NULL")
    record("With nurse-assigned ESI level", "s2")

    # 3. Adults (age linkable and >= threshold)
    con.execute(f"CREATE TEMP TABLE s3 AS SELECT * FROM s2 "
                f"WHERE age_at_visit IS NOT NULL AND age_at_visit >= {int(c['min_age'])}")
    record(f"Age >= {c['min_age']} years at visit", "s3")

    # 4. Plausible ED length of stay
    con.execute(f"""
        CREATE TEMP TABLE s4 AS SELECT * FROM s3
        WHERE ed_los_min IS NOT NULL
          AND ed_los_min >= {float(c['min_los_minutes'])}
          AND ed_los_min <= {float(c['max_los_hours']) * 60}
    """)
    record(f"ED LOS {c['min_los_minutes']} min to {c['max_los_hours']} h", "s4")

    # 5. Disposition-based exclusions
    excl = [d.upper() for d in c["exclude_dispositions"]]
    excl_sql = ", ".join(f"'{d}'" for d in excl)
    con.execute(f"CREATE TEMP TABLE s5 AS SELECT * FROM s4 "
                f"WHERE disposition IS NULL OR UPPER(disposition) NOT IN ({excl_sql})")
    record("Excluding " + " / ".join(d.lower() for d in excl), "s5")

    final = "s5"
    if c.get("exclude_expired", False):
        con.execute("CREATE TEMP TABLE s6 AS SELECT * FROM s5 "
                    "WHERE disposition IS NULL OR UPPER(disposition) <> 'EXPIRED'")
        record("Excluding expired in ED (proxy: death before evaluation)", "s6")
        final = "s6"

    # Visit order within patient (used later for prior-visit features)
    con.execute(f"""
        CREATE TEMP TABLE cohort AS
        SELECT *,
               ROW_NUMBER() OVER (PARTITION BY subject_id ORDER BY intime, stay_id) AS visit_seq,
               (UPPER(disposition) = 'ADMITTED')::INT                              AS admitted
        FROM {final}
    """)
    dst = cfg["derived_dir"] / "cohort.parquet"
    con.execute(f"COPY cohort TO '{dst.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    log(f"Cohort written (row-level, do not share): {dst}")

    # ---------- Aggregate outputs ----------
    fc = pd.DataFrame(steps)
    fc.to_csv(cfg["output_dir"] / "s02_flowchart.csv", index=False)
    md = ["| Step | ED stays | Patients | Excluded stays |", "|---|---:|---:|---:|"]
    for r in steps:
        ex = "" if r["excluded_stays"] is None else f"{r['excluded_stays']:,}"
        md.append(f"| {r['step']} | {r['stays']:,} | {r['patients']:,} | {ex} |")
    (cfg["output_dir"] / "s02_flowchart.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    def dist(col: str) -> dict:
        rows = con.execute(f"SELECT {col} AS k, COUNT(*) n FROM cohort GROUP BY 1 ORDER BY 1").fetchall()
        return {str(k): int(n) for k, n in rows}

    age = con.execute("""SELECT MEDIAN(age_at_visit), QUANTILE_CONT(age_at_visit, 0.25),
                                QUANTILE_CONT(age_at_visit, 0.75) FROM cohort""").fetchone()
    los = con.execute("""SELECT MEDIAN(ed_los_min), QUANTILE_CONT(ed_los_min, 0.25),
                                QUANTILE_CONT(ed_los_min, 0.75) FROM cohort""").fetchone()
    summary = {
        "n_stays": steps[-1]["stays"], "n_patients": steps[-1]["patients"],
        "age_median_iqr": [round(float(x), 1) for x in age],
        "ed_los_min_median_iqr": [round(float(x), 1) for x in los],
        "esi_nurse": dist("esi_nurse"),
        "disposition": dist("disposition"),
        "anchor_year_group_stays": dist("anchor_year_group"),
        "anchor_year_group_patients": {
            str(k): int(n) for k, n in con.execute(
                "SELECT anchor_year_group, COUNT(DISTINCT subject_id) FROM cohort GROUP BY 1 ORDER BY 1"
            ).fetchall()},
        "arrival_transport": dist("arrival_transport"),
        "gender": dist("gender"),
        "admitted_pct": round(100 * con.execute("SELECT AVG(admitted) FROM cohort").fetchone()[0], 1),
        "stays_per_patient_median": float(con.execute(
            "SELECT MEDIAN(n) FROM (SELECT COUNT(*) n FROM cohort GROUP BY subject_id)").fetchone()[0]),
    }
    write_json(cfg["output_dir"] / "s02_cohort_summary.json", summary)
    log("Aggregate outputs written: s02_flowchart.csv/.md, s02_cohort_summary.json")


if __name__ == "__main__":
    main()

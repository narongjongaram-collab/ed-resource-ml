"""Step 9c — Table III: cohort characteristics by split (train / valid / test, retained stays only).

Aggregate output only; every cell based on fewer than 11 stays is replaced by '<11'.

    s09c_table3_by_split.csv   one row per variable level, one column per split

Run:  python src/s09c_table3.py      (after run_models.sh has finished; ~1 minute)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import load_config, log

MIN_CELL = 11
SPLITS = ["train", "valid", "test"]


def pct_cell(num: int, den: int) -> str:
    """Percentage with small-cell suppression (numerator or denominator below 11)."""
    if den < MIN_CELL or 0 < num < MIN_CELL:
        return "<11"
    return f"{100 * num / den:.1f}"


def main() -> None:
    cfg = load_config()
    dd, out = cfg["derived_dir"], cfg["output_dir"]
    m = pd.read_parquet(dd / "matrix.parquet", columns=[
        "stay_id", "subject_id", "split", "use_primary", "est_year", "esi_nurse", "res_class_primary",
        "crit_24h", "age", "gender_male", "race_group", "arrival_ambulance", "arrival_walk_in",
        "pain_num_missing", "heartrate_missing", "prior_ed_visits_365d", "in_esi3to5"])
    o = pd.read_parquet(dd / "outcome.parquet", columns=["stay_id", "admitted"])
    d = m.merge(o, on="stay_id", how="left")
    # same population as the paper: train/valid retained by the safeguard, test as is
    d = d[(d["use_primary"] == 1) | (d["split"] == "test")]

    rows = []

    def add(var, level, fn):
        r = {"variable": var, "level": level}
        for sp in SPLITS:
            s = d[d["split"] == sp]
            r[sp] = fn(s)
        rows.append(r)

    add("Stays", "n", lambda s: len(s))
    add("Patients", "n", lambda s: s["subject_id"].nunique())
    add("Age, years", "median [Q1–Q3]",
        lambda s: f"{s['age'].median():.0f} [{s['age'].quantile(.25):.0f}–{s['age'].quantile(.75):.0f}]")
    add("Male sex", "%", lambda s: pct_cell(int(s["gender_male"].sum()), len(s)))
    for lev in sorted(d["race_group"].dropna().unique()):
        add("Race group", str(lev), lambda s, lev=lev: pct_cell(int((s["race_group"] == lev).sum()), len(s)))
    add("Arrival", "ambulance %", lambda s: pct_cell(int(s["arrival_ambulance"].sum()), len(s)))
    add("Arrival", "walk-in %", lambda s: pct_cell(int(s["arrival_walk_in"].sum()), len(s)))
    for k in (1, 2, 3, 4, 5):
        add("Nurse-assigned ESI", f"ESI {k} %", lambda s, k=k: pct_cell(int((s["esi_nurse"] == k).sum()), len(s)))
    add("Admitted to hospital", "%", lambda s: pct_cell(int(s["admitted"].fillna(0).sum()), len(s)))
    add("Pain score missing", "%", lambda s: pct_cell(int(s["pain_num_missing"].sum()), len(s)))
    add("Prior ED visits, 365 d", "mean", lambda s: f"{s['prior_ed_visits_365d'].mean():.2f}")
    add("Estimated calendar year", "median", lambda s: f"{s['est_year'].median():.0f}")
    add("ESI 3–5 stays", "n", lambda s: int((s["in_esi3to5"] == 1).sum()))
    for c, lab in ((0, "0 resources"), (1, "1 resource"), (2, "≥2 resources")):
        add("Resource class (ESI 3–5, primary)", f"{lab} %",
            lambda s, c=c: pct_cell(int(((s["in_esi3to5"] == 1) & (s["res_class_primary"] == c)).sum()),
                                    int((s["in_esi3to5"] == 1).sum())))
    add("Critical outcome 24 h (ESI 3–5)", "%",
        lambda s: pct_cell(int(s.loc[s["in_esi3to5"] == 1, "crit_24h"].sum()), int((s["in_esi3to5"] == 1).sum())))

    pd.DataFrame(rows).to_csv(out / "s09c_table3_by_split.csv", index=False)
    log(f"wrote {out / 's09c_table3_by_split.csv'} ({len(rows)} rows)")


if __name__ == "__main__":
    main()

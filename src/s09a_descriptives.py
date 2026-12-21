"""Step 09a — Descriptive tables that answer the reviewer checks (aggregate only, cells < 11 suppressed).

Outputs (outputs/):
    s09a_esi_by_split.csv          nurse ESI distribution per split (primary stays) and per est. year
    s09a_coverage_by_split.csv     observed resource components (lab, imaging, parenteral meds) per split,
                                   all stays and ESI 3-5 -> is under-observation stable over time?
    s09a_safeguard_excluded.csv    stays dropped by the use_primary safeguard vs retained (train/valid)
    s09a_crit_gradient.csv         critical-24h rate by nurse ESI x resource class, Wilson 95% CI
Usage:  python src/s09a_descriptives.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import load_config, log

MIN_CELL = 11


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def pct(s):
    return round(100 * float(np.nanmean(s)), 2)


def main() -> None:
    cfg = load_config()
    dd, out = cfg["derived_dir"], cfg["output_dir"]
    m = pd.read_parquet(dd / "matrix.parquet", columns=[
        "stay_id", "split", "use_primary", "est_year", "esi_nurse", "res_class_primary", "crit_24h",
        "age", "gender_male", "heartrate_missing", "sbp_missing", "pain_num_missing",
        "prior_ed_visits_365d", "in_esi3to5"])
    o = pd.read_parquet(dd / "outcome.parquet", columns=[
        "stay_id", "admitted", "lab", "n_modalities", "iv_primary", "iv_liberal", "n_res_primary"])
    d = m.merge(o, on="stay_id", how="left")
    d["any_img"] = (d["n_modalities"] > 0).astype(int)
    d["grp"] = np.where(d["split"] == "test", "test",
                        d["split"] + np.where(d["use_primary"] == 1, "", "_excluded"))
    order = ["train", "valid", "test", "train_excluded", "valid_excluded"]

    # ---- ESI by split ------------------------------------------------------------------------
    rows = []
    for g in order:
        s = d[d["grp"] == g]
        if len(s) == 0:
            continue
        r = {"group": g, "n_stays": len(s)}
        for e in range(1, 6):
            r[f"esi{e}_pct"] = pct(s["esi_nurse"] == e)
        r["esi3to5_n"] = int(s["in_esi3to5"].sum())
        rows.append(r)
    pd.DataFrame(rows).to_csv(out / "s09a_esi_by_split.csv", index=False)

    # ---- coverage by split ---------------------------------------------------------------------
    rows = []
    for pop, sub in (("all", d), ("esi3to5", d[d["in_esi3to5"] == 1])):
        for g in order:
            s = sub[sub["grp"] == g]
            if len(s) < MIN_CELL:
                continue
            rows.append({"population": pop, "group": g, "n_stays": len(s),
                         "lab_pct": pct(s["lab"]), "any_imaging_pct": pct(s["any_img"]),
                         "iv_med_primary_pct": pct(s["iv_primary"]), "iv_med_liberal_pct": pct(s["iv_liberal"]),
                         "mean_resources_primary": round(float(s["n_res_primary"].mean()), 3),
                         "res0_pct": pct(s["res_class_primary"] == 0), "res1_pct": pct(s["res_class_primary"] == 1),
                         "res2plus_pct": pct(s["res_class_primary"] == 2)})
    # coverage by estimated calendar year (primary stays only)
    for yr, s in d[(d["use_primary"] == 1) | (d["split"] == "test")].groupby("est_year"):
        if len(s) < MIN_CELL:
            continue
        rows.append({"population": "all_by_est_year", "group": str(int(yr)), "n_stays": len(s),
                     "lab_pct": pct(s["lab"]), "any_imaging_pct": pct(s["any_img"]),
                     "iv_med_primary_pct": pct(s["iv_primary"]), "iv_med_liberal_pct": pct(s["iv_liberal"]),
                     "mean_resources_primary": round(float(s["n_res_primary"].mean()), 3),
                     "res0_pct": pct(s["res_class_primary"] == 0), "res1_pct": pct(s["res_class_primary"] == 1),
                     "res2plus_pct": pct(s["res_class_primary"] == 2)})
    pd.DataFrame(rows).to_csv(out / "s09a_coverage_by_split.csv", index=False)

    # ---- safeguard: excluded vs retained (train + valid) ---------------------------------------
    rows = []
    tv = d[d["split"].isin(["train", "valid"])]
    for split in ("train", "valid"):
        for keep, lab in ((1, "retained"), (0, "excluded")):
            s = tv[(tv["split"] == split) & (tv["use_primary"] == keep)]
            if len(s) < MIN_CELL:
                continue
            e = s[s["in_esi3to5"] == 1]
            rows.append({"split": split, "status": lab, "n_stays": len(s),
                         "age_median": float(s["age"].median()), "male_pct": pct(s["gender_male"]),
                         "esi1_2_pct": pct(s["esi_nurse"] <= 2), "esi3_pct": pct(s["esi_nurse"] == 3),
                         "esi4_5_pct": pct(s["esi_nurse"] >= 4), "admitted_pct": pct(s["admitted"]),
                         "crit24h_esi3to5_pct": pct(e["crit_24h"]) if len(e) else np.nan,
                         "res2plus_esi3to5_pct": pct(e["res_class_primary"] == 2) if len(e) else np.nan,
                         "hr_missing_pct": pct(s["heartrate_missing"]), "pain_missing_pct": pct(s["pain_num_missing"]),
                         "prior_ed_365d_mean": round(float(s["prior_ed_visits_365d"].mean()), 3),
                         "est_year_median": float(s["est_year"].median())})
    pd.DataFrame(rows).to_csv(out / "s09a_safeguard_excluded.csv", index=False)

    # ---- critical gradient by ESI x resource class ---------------------------------------------
    rows = []
    for scope, sub in (("all_stays", d), ("primary_only", d[(d["use_primary"] == 1) | (d["split"] == "test")])):
        for (e, r), s in sub.groupby(["esi_nurse", "res_class_primary"]):
            n, k = len(s), int(s["crit_24h"].sum())
            if n < MIN_CELL:
                continue
            lo, hi = wilson(k, n)
            rows.append({"scope": scope, "esi_nurse": int(e), "res_class": int(r), "n_stays": n,
                         "n_events": k if k >= MIN_CELL else "<11",
                         "rate_pct": round(100 * k / n, 3) if k >= MIN_CELL else "suppressed",
                         "ci_low_pct": round(100 * lo, 3) if k >= MIN_CELL else "",
                         "ci_high_pct": round(100 * hi, 3) if k >= MIN_CELL else ""})
    pd.DataFrame(rows).to_csv(out / "s09a_crit_gradient.csv", index=False)
    log("Written: s09a_esi_by_split.csv, s09a_coverage_by_split.csv, s09a_safeguard_excluded.csv, "
        "s09a_crit_gradient.csv")


if __name__ == "__main__":
    main()

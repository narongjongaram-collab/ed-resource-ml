"""Step 13a — Build the MC-MED external validation set (features, outcomes; no model is run).

Pre-specified harmonization with MIMIC-IV-ED
  Cohort     age >= 18, acuity recorded, ED stay 10 min - 72 h, not left without being seen; ESI 3-5 for models.
  Features   only predictors recorded comparably in both databases: age, sex, ambulance arrival, six triage
             vital signs (limits as in step 04; temperature converted to Fahrenheit), three derived values, missing
             flags, chief-complaint text. Pain, visit history, text length, and calendar/clock variables are not used
             (absent, differently captured, or of uncertain time zone).
  Outcome    events in the ED window (arrival to departure).
     primary    laboratory test (1) + imaging modalities (1 each) + parenteral medication (1).
                IV fluid is NOT counted, because MIMIC-IV-ED records almost none.
     plus_fluid, plus_ecg, plus_consult   primary + that resource
     fuller     primary + fluid + ECG + consultation
     no_med     laboratory + imaging only
     lab_order  primary, but laboratory = non-point-of-care laboratory ORDER instead of a laboratory result row
  Medication counts only if first given in the ED window. Vaccines, contrast, insulin, flushes: not resources (step 03b).

Row-level output (never share): data_dir/derived/mcmed/visits.parquet, strings.parquet
Aggregate outputs (safe to share), outputs/:
    s13a_flow.csv, s13a_characteristics.csv, s13a_components_by_esi.csv, s13a_discordance.csv,
    s13a_med_mapping.csv, s13a_dispositions.csv, s13a_summary.json
Usage:  python src/s13a_mcmed_build.py --dir ~/MC-MED
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from common import connect, fail, load_config, log, table_file, write_json
from resource_rules import MODALITIES, classify_drug, classify_exam
from s04_features import VITAL_LIMITS

MIN_CELL = 11
DEFS = ["primary", "plus_fluid", "plus_ecg", "plus_consult", "fuller", "no_med", "lab_order"]

_EXCL = re.compile(r"\bvacc?\b|vaccine|vac,|tetanus|rabies|flush|heparin lock|sterile water|contrast|iohexol|iopamidol|"
                   r"iodixanol|gado|insulin|dialysis|template")
_IVROUTE = re.compile(r"\b(iv|ivpb|ivp|infusion|bolus|drip|pgbk|minibag|mini-bag)\b")
_LOCAL = re.compile(r"^(lidocaine|bupivacaine|ropivacaine|chloroprocaine|let)\b")
_TOPICAL = re.compile(r"\b(tp|top|topical|ophth?|otic|patch|ptmd|pt24|ptwk|pt12|pt3d|td|cream|crea|oint|oipk|gel|lotn|lotion|"
                      r"drops?|nasal|nasl|viscous|supp|pr|rect|rectal|enem|enema|mm|buccal|mouthwash|vaginal|vagl)\b")
_INHALER = re.compile(r"\b(hfaa|dsdv|mist|aepb|inhaler|hfa)\b")
_FLUID = re.compile(r"^(lr|ns|1/2 ns|normosol|plasma-?lyte|lactated ringers?|sodium chloride (0\.9|0\.45|0\.225)|"
                    r"0\.9|d5|d10|dextrose (5|10) ?%|potassium chloride?( in|-).*(nacl|d5|lr|lactated).*meq/l\b)")
_PO = re.compile(r"\b(po|oral|tab|tabs|tablet|tbdl|tbec|tb24|tbtq|chew|cap|caps|capsule|cpdr|cp24|elix|liqd|odt|subl|sl|"
                 r"lozg|troc|pwpk|syrp)\b")
_PAR = re.compile(r"\b(iv|ivpb|ivp|inj|injection|im|sc|intramuscular|intravenous|syrg|syringe|soaj|vial|solr|pgbk|infusion|drip|"
                  r"neb|nebu|nbsp|nebulization|nebulizer|minibag|mini-bag|bolus)\b")


def classify_med(name: str | None) -> str:
    """parenteral, fluid, local_anesthetic, not_resource, or unclassified (Stanford order names)."""
    if name is None or not str(name).strip():
        return "unclassified"
    n = re.sub(r"[^a-z0-9.,%/+-]+", " ", str(name).lower()).strip()
    if _EXCL.search(n):
        return "not_resource"
    if _LOCAL.search(n):
        if _IVROUTE.search(n):
            return "parenteral"
        return "not_resource" if re.search(r"viscous|ptmd|patch|pt12", n) else "local_anesthetic"
    if _TOPICAL.search(n) or _INHALER.search(n):
        return "not_resource"
    if _FLUID.search(n) and _IVROUTE.search(n):
        return "fluid"
    po, par = bool(_PO.search(n)), bool(_PAR.search(n))
    if po:
        return "not_resource"
    if par or re.search(r"\binh soln\b", n):               # nebulizer solution
        return "parenteral"
    return {"parenteral_explicit": "parenteral", "parenteral_nature": "parenteral", "fluid": "fluid",
            "not_resource": "not_resource", "proc_proxy": "local_anesthetic"}.get(classify_drug(n), "unclassified")


def race_group(r):
    r = r.lower() if isinstance(r, str) else ""
    for k, v in (("white", "White"), ("black", "Black"), ("asian", "Asian")):
        if k in r:
            return v
    return "Unknown" if (not r or "unknown" in r or "declin" in r) else "Other"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    args = ap.parse_args()
    cfg = load_config()
    dd, out = cfg["derived_dir"], cfg["output_dir"]
    folder = Path(args.dir).expanduser().resolve()
    if any(k in str(folder) for k in ("CloudStorage", "OneDrive", "Mobile Documents")):
        fail("MC-MED is inside a cloud-synced folder. Move it outside OneDrive/iCloud first.")
    md = dd / "mcmed"
    md.mkdir(exist_ok=True)
    con = connect(cfg)
    for t in ("visits", "orders", "rads", "labs"):
        f = table_file(folder, t)
        if f is None:
            fail(f"{t}.csv not found in {folder}")
        con.execute(f"CREATE VIEW {t}_raw AS SELECT * FROM read_csv_auto('{f.as_posix()}', header=true, "
                    "all_varchar=true, quote='\"', escape='\"')")

    # ---- cohort -----------------------------------------------------------------------------------------
    raw = con.execute("""
        SELECT CSN AS csn, MRN AS mrn, TRY_CAST(REGEXP_EXTRACT(Triage_acuity, '^\\s*([1-5])', 1) AS INTEGER) AS esi_nurse,
               TRY_CAST(Age AS DOUBLE) AS age, UPPER(TRIM(Gender)) AS gender, UPPER(TRIM(Means_of_arrival)) AS arrival,
               Race AS race, Ethnicity AS ethnicity, TRY_CAST(Triage_Temp AS DOUBLE) AS temperature,
               TRY_CAST(Triage_HR AS DOUBLE) AS heartrate, TRY_CAST(Triage_RR AS DOUBLE) AS resprate,
               TRY_CAST(Triage_SpO2 AS DOUBLE) AS o2sat, TRY_CAST(Triage_SBP AS DOUBLE) AS sbp,
               TRY_CAST(Triage_DBP AS DOUBLE) AS dbp, LOWER(TRIM(COALESCE(CC, ''))) AS cc_text,
               TRIM(ED_dispo) AS ed_dispo, TRIM(DC_dispo) AS dc_dispo, TRY_CAST(ED_LOS AS DOUBLE) AS ed_los,
               TRY_CAST(Arrival_time AS TIMESTAMP) AS t_in, TRY_CAST(Departure_time AS TIMESTAMP) AS t_dep
        FROM visits_raw""").df()
    raw["cc_text"] = raw["cc_text"].str.replace(r"\s+", " ", regex=True)
    dur = (raw["t_dep"] - raw["t_in"]).dt.total_seconds() / 3600
    raw["los_h"] = dur.where(dur.notna(), raw["ed_los"])
    raw["t_out"] = raw["t_dep"].where(raw["t_dep"].notna(), raw["t_in"] + (raw["ed_los"] * 3600).round().fillna(0).astype("int64").astype("timedelta64[s]").where(raw["ed_los"].notna()))
    v, flow = raw, [("All visits", len(raw), raw["mrn"].nunique())]
    lwbs = v["ed_dispo"].fillna("").str.contains(r"without being seen|lwbs|prior to (?:being )?(?:seen|triage)", case=False)
    for name, keep in (("Acuity recorded", raw["esi_nurse"].notna()), ("Age >= 18", raw["age"] >= 18),
                       ("ED stay 10 min to 72 h", raw["los_h"].between(10 / 60, 72)), ("Not left without being seen", ~lwbs),
                       ("ESI level 3 to 5", raw["esi_nurse"] >= 3)):
        v = v[keep.reindex(v.index)]
        flow.append((name, len(v), v["mrn"].nunique()))
    pd.DataFrame(flow, columns=["step", "visits", "patients"]).to_csv(out / "s13a_flow.csv", index=False)
    log("\n" + pd.DataFrame(flow, columns=["step", "visits", "patients"]).to_string(index=False))
    v = v.reset_index(drop=True).copy()
    con.register("v", v[["csn", "t_in", "t_out"]])

    # ---- features ----------------------------------------------------------------------------------------
    med_t = v["temperature"].median()
    if med_t < 60:                                            # Celsius -> Fahrenheit, the unit used in MIMIC-IV-ED
        v["temperature"] = v["temperature"] * 9 / 5 + 32
    for c, (lo, hi) in VITAL_LIMITS.items():
        v[c] = v[c].where(v[c].between(lo, hi))
        v[f"{c}_missing"] = v[c].isna().astype(int)
    v["map"] = v["dbp"] + (v["sbp"] - v["dbp"]) / 3
    v["shock_index"], v["pulse_pressure"] = v["heartrate"] / v["sbp"], v["sbp"] - v["dbp"]
    v["gender_male"] = v["gender"].fillna("").str.startswith("M").astype(int)
    v["arrival_ems"] = v["arrival"].fillna("").str.contains("EMS|AMBUL|HELI").astype(int)
    v["race_group"] = v["race"].map(race_group)
    hisp = v["ethnicity"].fillna("").str.lower()
    v.loc[hisp.str.contains("hispanic") & ~hisp.str.contains("non|not"), "race_group"] = "Hispanic/Latino"

    # ---- outcome components -----------------------------------------------------------------------------------
    names = con.execute("SELECT DISTINCT TRIM(Procedure_name) AS name FROM orders_raw WHERE LOWER(Order_type) = 'medications'").df()
    names["med_class"] = names["name"].map(classify_med)
    con.register("nm", names)
    con.execute("""
        CREATE TEMP TABLE o AS SELECT r.CSN AS csn, LOWER(TRIM(r.Order_type)) AS otype, TRIM(r.Procedure_name) AS name,
               TRY_CAST(r.Order_time AS TIMESTAMP) AS t, TRY_CAST(r.First_admin_time AS TIMESTAMP) AS ta, v.t_out
        FROM orders_raw r JOIN v ON v.csn = r.CSN""")
    con.execute("""
        CREATE TEMP TABLE rx AS SELECT csn, nm.med_class, o.name FROM o JOIN nm USING (name)
        WHERE otype = 'medications' AND ta IS NOT NULL AND ta <= t_out""")
    mp = con.execute(f"""SELECT name, med_class, COUNT(DISTINCT csn) AS n_visits FROM rx GROUP BY ALL
                         HAVING COUNT(DISTINCT csn) >= 50 ORDER BY 3 DESC""").df()
    mp.to_csv(out / "s13a_med_mapping.csv", index=False)
    cls = con.execute("SELECT med_class, COUNT(*) AS n FROM rx GROUP BY 1").df().set_index("med_class")["n"]
    ex = con.execute("SELECT DISTINCT TRIM(Study) AS study FROM rads_raw WHERE Study IS NOT NULL").df()
    ex["m"] = [("XR" if re.match(r"(?i)^(xr|x-ray)\b", s) else "FLUORO" if s.upper().startswith("FL ") else
                "PROCEDURE" if re.match(r"(?i)^n?ir\b", s) else classify_exam(s)) for s in ex["study"]]
    con.register("ex", ex)
    mods = ", ".join(f"MAX((ex.m = '{k}')::INT) AS img_{k}" for k in MODALITIES)
    comp = {
        "img": f"""SELECT r.CSN AS csn, {mods} FROM rads_raw r JOIN v ON v.csn = r.CSN JOIN ex ON ex.study = TRIM(r.Study)
                   WHERE TRY_CAST(r.Order_time AS TIMESTAMP) <= v.t_out GROUP BY 1""",
        "lab": """SELECT DISTINCT r.CSN AS csn, 1 AS lab FROM labs_raw r JOIN v ON v.csn = r.CSN
                  WHERE TRY_CAST(r.Order_time AS TIMESTAMP) <= v.t_out""",
        "rxs": """SELECT csn, MAX((med_class = 'parenteral')::INT) AS iv, MAX((med_class = 'fluid')::INT) AS fluid
                  FROM rx GROUP BY 1""",
        "ord": """SELECT csn, MAX((otype IN ('lab', 'lab panel', 'lab only', 'microbiology', 'microbiology culture',
                                             'hiv lab restricted', 'blood bank'))::INT) AS lab_ord,
                         MAX((otype = 'ecg')::INT) AS ecg, MAX((otype = 'consult')::INT) AS consult
                  FROM o WHERE t <= t_out GROUP BY 1"""}
    for q in comp.values():
        v = v.merge(con.execute(q).df(), on="csn", how="left")
    cols = ["lab", "iv", "fluid", "lab_ord", "ecg", "consult"] + [f"img_{k}" for k in MODALITIES]
    v[cols] = v[cols].fillna(0).astype(int)
    v["n_mod"] = v[[f"img_{k}" for k in MODALITIES]].sum(axis=1)
    base = v["lab"] + v["n_mod"] + v["iv"]
    n = {"primary": base, "plus_fluid": base + v["fluid"], "plus_ecg": base + v["ecg"], "plus_consult": base + v["consult"],
         "fuller": base + v["fluid"] + v["ecg"] + v["consult"], "no_med": v["lab"] + v["n_mod"],
         "lab_order": v["lab_ord"] + v["n_mod"] + v["iv"]}
    for d in DEFS:
        v[f"y_{d}"] = n[d].clip(upper=2).astype(int)

    # ---- save row-level data (local only) --------------------------------------------------------------------------
    keep = ["csn", "mrn", "esi_nurse", "age", "gender_male", "arrival_ems", "race_group", *VITAL_LIMITS, "map", "shock_index",
            "pulse_pressure", *[f"{c}_missing" for c in VITAL_LIMITS], "cc_text", *[f"y_{d}" for d in DEFS]]
    v[keep].to_parquet(md / "visits.parquet", index=False)
    s = v.loc[v["cc_text"] != "", "cc_text"].value_counts().rename_axis("cc_text").reset_index(name="n_visits")
    s.to_parquet(md / "strings.parquet", index=False)
    log(f"Row-level files written (do not share): {md}")

    # ---- aggregates ---------------------------------------------------------------------------------------------------
    sup = lambda k: int(k) if k >= MIN_CELL or k == 0 else "<11"  # noqa: E731
    rows = []
    for g, d in [("ESI 3-5", v)] + [(f"ESI {e}", v[v["esi_nurse"] == e]) for e in (3, 4, 5)]:
        for c in ["age", *VITAL_LIMITS]:
            q = d[c].quantile([.25, .5, .75])
            rows.append({"group": g, "n": len(d), "variable": c, "median": round(q[.5], 1), "q1": round(q[.25], 1),
                         "q3": round(q[.75], 1), "pct_missing": round(100 * d[c].isna().mean(), 2)})
        for c in ("gender_male", "arrival_ems"):
            rows.append({"group": g, "n": len(d), "variable": c, "count": sup(d[c].sum()), "pct": round(100 * d[c].mean(), 1)})
        for r, k in d["race_group"].value_counts().items():
            rows.append({"group": g, "n": len(d), "variable": f"race: {r}", "count": sup(k),
                         "pct": round(100 * k / len(d), 1) if k >= MIN_CELL else None})
    pd.DataFrame(rows).to_csv(out / "s13a_characteristics.csv", index=False)
    v["any_imaging"], v["lab_result_without_order"] = (v["n_mod"] > 0).astype(int), ((v["lab"] == 1) & (v["lab_ord"] == 0)).astype(int)
    c = v.groupby("esi_nurse")[["lab", "lab_ord", "lab_result_without_order", "any_imaging",
                                *[f"img_{k}" for k in MODALITIES], "iv", "fluid", "ecg", "consult"]].mean().mul(100).round(1)
    c.insert(0, "n", v.groupby("esi_nurse").size())
    c.to_csv(out / "s13a_components_by_esi.csv")
    log("\n" + c.to_string())
    rows = []
    for d in DEFS:
        esi_res = 5 - v[f"y_{d}"]
        lo = v["esi_nurse"] >= 4
        u = lo & (v[f"y_{d}"] == 2)
        rows.append({"definition": d, "n": len(v), "pct_0": round(100 * (v[f"y_{d}"] == 0).mean(), 2),
                     "pct_1": round(100 * (v[f"y_{d}"] == 1).mean(), 2), "pct_2plus": round(100 * (v[f"y_{d}"] == 2).mean(), 2),
                     "agreement_pct": round(100 * (v["esi_nurse"] == esi_res).mean(), 2),
                     "three_class_undertriage_pct": round(100 * (v["esi_nurse"] > esi_res).mean(), 2),
                     "overtriage_pct": round(100 * (v["esi_nurse"] < esi_res).mean(), 2),
                     "n_resource_undertriage": sup(u.sum()), "resource_undertriage_pct_of_esi3to5": round(100 * u.mean(), 2),
                     "n_esi4to5": int(lo.sum()), "resource_undertriage_pct_of_esi4to5": round(100 * u.sum() / lo.sum(), 2)})
    t = pd.DataFrame(rows)
    t.to_csv(out / "s13a_discordance.csv", index=False)
    log("\n" + t.to_string(index=False))
    rows = []
    for col in ("ed_dispo", "dc_dispo"):
        g = v.groupby(["esi_nurse", col]).size().reset_index(name="n").rename(columns={col: "category"})
        g = g[g["n"] >= MIN_CELL]
        g.insert(0, "field", col)
        rows.append(g)
    pd.concat(rows).to_csv(out / "s13a_dispositions.csv", index=False)
    lab = read_labels(dd, "p2")
    miss = 0 if lab is None else int((~s["cc_text"].isin(lab["cc_text"])).sum())
    write_json(out / "s13a_summary.json", {
        "n_visits": len(v), "n_patients": int(v["mrn"].nunique()), "temperature_unit_converted": bool(med_t < 60),
        "med_doses_by_class": {k: int(x) for k, x in cls.items() if x >= MIN_CELL}, "n_distinct_strings": len(s),
        "n_strings_without_llm_label": miss, "n_visits_without_text": sup(int((v["cc_text"] == "").sum())),
        "lwbs_excluded_label_matches": sup(int(lwbs.sum()))})
    log(f"Distinct complaint strings: {len(s):,}; without an LLM label: {miss:,} (~{miss * 3 / 3600:.1f} h in step 13b)")


def read_labels(dd, version):
    fs = [f for p in (dd / "llm_cc").glob(f"qwen3-14b-{version}") for f in sorted(p.glob("chunk_*.parquet"))]
    if not fs:
        return None
    d = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    return d[d["status"] == "ok"].drop_duplicates("cc_text")


if __name__ == "__main__":
    main()

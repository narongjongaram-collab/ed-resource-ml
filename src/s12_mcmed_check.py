"""Step 12 — MC-MED feasibility check for external validation (no model is run here).

MC-MED (PhysioNet, Stanford adult ED 2020-2022) is credentialed data under its own DUA. Keep the CSV files
outside OneDrive/iCloud. This script reads visits.csv, orders.csv, rads.csv and labs.csv locally and
writes AGGREGATE tables only (counts below 11 suppressed; no chief-complaint text, no impression text).

Questions answered
  1. Are the expected files and columns present?
  2. How many adult ESI 3-5 visits are there, and how complete are the triage predictors?
  3. Can parenteral and oral medication orders be told apart from the order name?   (key go/no-go)
  4. Can imaging studies be assigned to a modality?
  5. What resource classes result, with the same three definitions as in MIMIC-IV-ED?
  6. How much chief-complaint text is shared with MIMIC-IV-ED (exact strings and vocabulary)?

Outputs (safe to share), outputs/:
    s12_mcmed_summary.json, s12_mcmed_missing.csv, s12_mcmed_order_types.csv, s12_mcmed_med_names.csv,
    s12_mcmed_exam_names.csv, s12_mcmed_components.csv, s12_mcmed_resource_by_esi.csv
Usage:  python src/s12_mcmed_check.py --dir ~/data/mc-med
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from common import connect, fail, load_config, log, table_file, write_json
from resource_rules import MODALITIES, classify_drug, classify_exam

MIN_CELL = 11
NAME_MIN_VISITS = 50          # an order or study name is listed only if at least this many visits have it
DEFS = ["strict", "primary", "liberal"]
EXPECT = {
    "visits": ["MRN", "CSN", "Age", "Gender", "Race", "Ethnicity", "Means_of_arrival", "Triage_Temp",
               "Triage_HR", "Triage_RR", "Triage_SpO2", "Triage_SBP", "Triage_DBP", "Triage_acuity", "CC",
               "ED_dispo", "ED_LOS", "Arrival_time", "Departure_time"],
    "orders": ["CSN", "Order_time", "Order_type", "Procedure_name", "First_admin_time"],
    "rads": ["CSN", "Order_time", "Study"],
    "labs": ["CSN", "Order_time"],
}
# Route words used in order names. Checked before the MIMIC drug rules, because the naming differs.
_VACC = re.compile(r"vaccine|tetanus|tdap|rabies|flush|heparin lock|sterile water|contrast|iohexol|iopamidol|"
                   r"iodixanol|gadob|gadot|insulin", re.I)
_NONSYS = re.compile(r"\b(top|ophth|opht|otic|patch|ptmd|pt24|adpt|cream|crea|oint|gel|lotion|drops?|drop|nasal|"
                     r"spray|viscous|supp|rect|rectal|enema|mouthwash)\b", re.I)
_PO = re.compile(r"\b(po|oral|tab|tabs|tablet|tbdl|tbec|tb24|chew|chewable|cap|caps|capsule|cpdr|cp24|susp|syrup|"
                 r"soln? po|elix|liqd|odt|sublingual|subl|sl|lozenge|packet|pack|powd)\b", re.I)
_PAR = re.compile(r"\b(iv|ivpb|ivp|inj|injection|injectable|im|intramuscular|intravenous|syrg|syringe|soaj|"
                  r"vial|solr|premix|pgbk|infusion|drip|neb|nebu|nebulization|nebulizer)\b", re.I)
_FLUID = re.compile(r"sodium chloride|lactated ringer|ringer|plasma-?lyte|normal saline|\bnacl\b|\bns\b|"
                    r"dextrose 5\b|\bd5\b|\blr\b", re.I)
_LOCAL = re.compile(r"^lidocaine|^bupivacaine|^xylocaine|\blet\b", re.I)


def classify_order(name: str | None) -> tuple[str, str]:
    """Return (class, how) with the class names of resource_rules.classify_drug."""
    if name is None or not str(name).strip():
        return "none", "none"
    n = re.sub(r"[^a-z0-9.%/+-]+", " ", str(name).lower()).strip()
    if _VACC.search(n):
        return "not_resource", "excluded"
    if _LOCAL.search(n) and not re.search(r"patch|ptmd|viscous|adpt|pt24", n):
        return "proc_proxy", "local anesthetic"
    if _FLUID.search(n) and "3 %" not in n and "3%" not in n:
        if re.search(r"bolus|infusion|\biv\b|\b(500|1000|250) ml\b", n):
            return "fluid", "route word"
        return "not_resource", "fluid without IV word"
    if _NONSYS.search(n):
        return "not_resource", "route word"
    po, par = bool(_PO.search(n)), bool(_PAR.search(n))
    if par and not po:
        return "parenteral_explicit", "route word"
    if po and not par:
        return "not_resource", "route word"
    if po and par:
        return "ambiguous", "both route words"
    c = classify_drug(n)
    return c, "MIMIC drug rule" if c != "unclassified" else "no rule"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="folder with visits.csv, orders.csv, rads.csv, labs.csv")
    args = ap.parse_args()
    cfg = load_config()
    out = cfg["output_dir"]
    folder = Path(args.dir).expanduser().resolve()
    if any(k in str(folder) for k in ("CloudStorage", "OneDrive", "Mobile Documents")):
        fail("MC-MED is inside a cloud-synced folder. Move it outside OneDrive/iCloud first.")
    con = connect(cfg)

    # ---- 1. files and columns ------------------------------------------------------------------
    info = {}
    for t, cols in EXPECT.items():
        f = table_file(folder, t)
        if f is None:
            fail(f"{t}.csv (or .csv.gz) not found in {folder}")
        con.execute(f"CREATE VIEW {t}_raw AS SELECT * FROM read_csv_auto('{f.as_posix()}', header=true, "
                    f"all_varchar=true, quote='\"', escape='\"')")
        have = [r[0] for r in con.execute(f"DESCRIBE {t}_raw").fetchall()]
        low = {c.lower() for c in have}
        info[t] = {"columns": have, "missing_expected": [c for c in cols if c.lower() not in low],
                   "n_rows": int(con.execute(f"SELECT COUNT(*) FROM {t}_raw").fetchone()[0])}
        log(f"{t}: {info[t]['n_rows']:,} rows, missing columns: {info[t]['missing_expected'] or 'none'}")
    bad = {t: v["missing_expected"] for t, v in info.items() if v["missing_expected"]}
    if bad:
        write_json(out / "s12_mcmed_summary.json", {"files": info, "stopped": "expected columns missing"})
        fail(f"Expected columns are missing: {bad}. Send outputs/s12_mcmed_summary.json back.")

    # ---- 2. visits -------------------------------------------------------------------------------
    num = {"age": "Age", "temp": "Triage_Temp", "hr": "Triage_HR", "rr": "Triage_RR", "spo2": "Triage_SpO2",
           "sbp": "Triage_SBP", "dbp": "Triage_DBP", "ed_los": "ED_LOS"}
    con.execute(f"""
        CREATE TEMP TABLE v0 AS SELECT CSN AS csn, MRN AS mrn,
            TRY_CAST(REGEXP_EXTRACT(Triage_acuity, '^\\s*([1-5])', 1) AS INTEGER) AS esi,
            {', '.join(f'TRY_CAST({c} AS DOUBLE) AS {k}' for k, c in num.items())},
            NULLIF(TRIM(Gender), '') AS gender, NULLIF(TRIM(Means_of_arrival), '') AS arrival,
            NULLIF(TRIM(Race), '') AS race, NULLIF(LOWER(TRIM(CC)), '') AS cc,
            TRY_CAST(Arrival_time AS TIMESTAMPTZ) AS t_in, TRY_CAST(Departure_time AS TIMESTAMPTZ) AS t_dep
        FROM visits_raw""")
    con.execute("""CREATE TEMP TABLE v AS SELECT *,
                   COALESCE(t_dep, t_in + ed_los * INTERVAL 1 HOUR) AS t_out FROM v0""")
    n_all, n_csn, n_mrn = con.execute("SELECT COUNT(*), COUNT(DISTINCT csn), COUNT(DISTINCT mrn) FROM v").fetchone()
    esi = con.execute("SELECT esi, COUNT(*) n FROM v GROUP BY 1 ORDER BY 1").fetchall()
    miss = []
    for pop, where in (("all", "TRUE"), ("ESI 3-5", "esi >= 3")):
        for c in ["age", "gender", "arrival", "temp", "hr", "rr", "spo2", "sbp", "dbp", "cc", "race", "t_in",
                  "t_out", "ed_los"]:
            r = con.execute(f"SELECT COUNT(*), ROUND(100*AVG(({c} IS NULL)::INT), 2) FROM v WHERE {where}").fetchone()
            d = {"population": pop, "field": c, "n": r[0], "pct_missing": r[1]}
            if c in num:
                q = con.execute(f"SELECT QUANTILE_CONT({c}, [0.05, 0.5, 0.95]) FROM v WHERE {where}").fetchone()[0]
                d.update(dict(zip(("p05", "median", "p95"), [None if x is None else round(x, 2) for x in q or [None]*3])))
            miss.append(d)
    pd.DataFrame(miss).to_csv(out / "s12_mcmed_missing.csv", index=False)
    arrival = con.execute(f"SELECT arrival, COUNT(*) n FROM v WHERE esi >= 3 GROUP BY 1 HAVING COUNT(*) >= {MIN_CELL} "
                          "ORDER BY 2 DESC LIMIT 20").fetchall()

    # ---- 3. orders placed during the ED stay -------------------------------------------------------
    con.execute("""
        CREATE TEMP TABLE o AS
        SELECT r.CSN AS csn, TRIM(r.Order_type) AS otype, TRIM(r.Procedure_name) AS name,
               NULLIF(TRIM(r.First_admin_time), '') IS NOT NULL AS given,
               TRY_CAST(r.Order_time AS TIMESTAMPTZ) AS t, v.esi, v.t_in, v.t_out
        FROM orders_raw r JOIN v ON v.csn = r.CSN""")
    window = "(t IS NULL OR t_out IS NULL OR t <= t_out)"
    ot = con.execute(f"""
        SELECT otype, COUNT(*) AS n_orders, COUNT(DISTINCT csn) AS n_visits,
               ROUND(100*AVG(given::INT), 1) AS pct_with_first_admin_time,
               ROUND(100*AVG((t < t_in)::INT), 1) AS pct_before_arrival,
               ROUND(100*AVG((t > t_out)::INT), 1) AS pct_after_departure
        FROM o GROUP BY 1 HAVING COUNT(DISTINCT csn) >= {MIN_CELL} ORDER BY 2 DESC""").df()
    ot.to_csv(out / "s12_mcmed_order_types.csv", index=False)
    log("\n" + ot.to_string(index=False))
    med = "LOWER(otype) LIKE '%med%'"
    names = con.execute(f"SELECT DISTINCT name FROM o WHERE {med} AND name IS NOT NULL").df()
    cl = names["name"].map(classify_order)
    names["drug_class"], names["how"] = [c[0] for c in cl], [c[1] for c in cl]
    con.register("nm", names)
    mt = con.execute(f"""
        SELECT o.name, nm.drug_class, nm.how, COUNT(DISTINCT csn) AS n_visits, ROUND(100*AVG(given::INT), 1) AS pct_given
        FROM o JOIN nm USING (name) WHERE {med} AND {window} GROUP BY ALL
        HAVING COUNT(DISTINCT csn) >= {NAME_MIN_VISITS} ORDER BY n_visits DESC""").df()
    mt.to_csv(out / "s12_mcmed_med_names.csv", index=False)
    how = con.execute(f"""
        SELECT nm.how, nm.drug_class, COUNT(*) AS n FROM o JOIN nm USING (name)
        WHERE {med} AND {window} AND given GROUP BY ALL HAVING COUNT(*) >= {MIN_CELL} ORDER BY n DESC""").df()
    tot = max(1, int(how["n"].sum()))
    pct_route = round(100 * float(how.loc[~how["how"].isin(["no rule", "both route words"]), "n"].sum()) / tot, 1)
    pct_word = round(100 * float(how.loc[how["how"] == "route word", "n"].sum()) / tot, 1)
    log(f"Given medication orders in the ED: {tot:,}; route word in name {pct_word}%; classified {pct_route}%")

    # ---- 4. imaging ------------------------------------------------------------------------------------
    con.execute("""
        CREATE TEMP TABLE ra AS SELECT r.CSN AS csn, TRIM(r.Study) AS study
        FROM rads_raw r JOIN v ON v.csn = r.CSN
        WHERE TRY_CAST(r.Order_time AS TIMESTAMPTZ) IS NULL OR v.t_out IS NULL
              OR TRY_CAST(r.Order_time AS TIMESTAMPTZ) <= v.t_out""")
    ex = con.execute("SELECT DISTINCT study FROM ra WHERE study IS NOT NULL").df()
    pre = re.compile(r"^(xr|x-ray|xray)\b", re.I)
    ex["exam_class"] = [("XR" if pre.search(s) else classify_exam(s)) for s in ex["study"]]
    con.register("ex", ex)
    et = con.execute(f"""SELECT study, exam_class, COUNT(DISTINCT csn) AS n_visits FROM ra JOIN ex USING (study)
                         GROUP BY ALL HAVING COUNT(DISTINCT csn) >= {NAME_MIN_VISITS} ORDER BY 3 DESC""").df()
    et.to_csv(out / "s12_mcmed_exam_names.csv", index=False)
    pct_img = con.execute("SELECT ROUND(100*AVG((exam_class <> 'OTHER')::INT), 1) FROM ra JOIN ex USING (study)"
                          ).fetchone()[0]

    # ---- 5. preliminary resource classes, same definitions as step 03b ---------------------------------
    mods = ", ".join(f"MAX((exam_class = '{k}')::INT) AS img_{k}" for k in MODALITIES)
    con.execute(f"CREATE TEMP TABLE im AS SELECT csn, {mods}, MAX((exam_class='PROCEDURE')::INT) AS img_proc "
                "FROM ra JOIN ex USING (study) GROUP BY 1")
    con.execute(f"""
        CREATE TEMP TABLE rx AS SELECT csn, MAX((drug_class='parenteral_explicit')::INT) AS e,
               MAX((drug_class='parenteral_nature')::INT) AS na, MAX((drug_class IN ('mixed','ambiguous'))::INT) AS mi,
               MAX((drug_class='fluid')::INT) AS fl, MAX((drug_class='proc_proxy')::INT) AS pr
        FROM o JOIN nm USING (name) WHERE {med} AND {window} AND given GROUP BY 1""")
    con.execute("""
        CREATE TEMP TABLE lb AS SELECT DISTINCT r.CSN AS csn, 1 AS lab FROM labs_raw r JOIN v ON v.csn = r.CSN
        WHERE TRY_CAST(r.Order_time AS TIMESTAMPTZ) IS NULL OR v.t_out IS NULL
              OR TRY_CAST(r.Order_time AS TIMESTAMPTZ) <= v.t_out""")
    con.execute(f"CREATE TEMP TABLE co AS SELECT DISTINCT csn, 1 AS consult FROM o WHERE LOWER(otype) LIKE '%consult%' AND {window}")
    nm_sum = " + ".join(f"COALESCE(im.img_{k}, 0)" for k in MODALITIES)
    con.execute(f"""
        CREATE TEMP TABLE r AS SELECT v.csn, v.esi, COALESCE(lb.lab, 0) AS lab, {nm_sum} AS n_mod,
               COALESCE(rx.e, 0) AS iv_strict, GREATEST(COALESCE(rx.e,0), COALESCE(rx.na,0)) AS iv_primary,
               GREATEST(COALESCE(rx.e,0), COALESCE(rx.na,0), COALESCE(rx.mi,0)) AS iv_liberal,
               COALESCE(rx.fl, 0) AS fluid, GREATEST(COALESCE(rx.pr,0), COALESCE(im.img_proc,0)) AS proc,
               COALESCE(co.consult, 0) AS consult
        FROM v LEFT JOIN lb USING (csn) LEFT JOIN im USING (csn) LEFT JOIN rx USING (csn) LEFT JOIN co USING (csn)
        WHERE v.esi IS NOT NULL AND (v.age >= 18 OR v.age IS NULL)""")
    comp = con.execute(f"""
        SELECT esi, COUNT(*) AS n_visits, ROUND(100*AVG(lab),1) AS pct_lab, ROUND(100*AVG((n_mod>0)::INT),1) AS pct_imaging,
               ROUND(100*AVG(iv_strict),1) AS pct_iv_strict, ROUND(100*AVG(iv_primary),1) AS pct_iv_primary,
               ROUND(100*AVG(iv_liberal),1) AS pct_iv_liberal, ROUND(100*AVG(fluid),1) AS pct_fluid,
               ROUND(100*AVG(proc),1) AS pct_proc_proxy, ROUND(100*AVG(consult),1) AS pct_consult
        FROM r GROUP BY 1 HAVING COUNT(*) >= {MIN_CELL} ORDER BY 1""").df()
    comp.to_csv(out / "s12_mcmed_components.csv", index=False)
    log("\n" + comp.to_string(index=False))
    rows = []
    for d in DEFS + ["no_medication"]:
        s = "lab + n_mod" if d == "no_medication" else f"lab + n_mod + iv_{d} + fluid" + (" + proc" if d == "liberal" else "")
        rows.append(con.execute(f"SELECT '{d}' AS definition, esi, LEAST({s}, 2) AS resource_class, COUNT(*) AS n "
                                "FROM r GROUP BY ALL ORDER BY 2, 3").df())
    rc = pd.concat(rows)
    rc["pct_within_esi"] = (100 * rc["n"] / rc.groupby(["definition", "esi"])["n"].transform("sum")).round(1)
    rc = rc.reset_index(drop=True)
    small = rc["n"] < MIN_CELL
    for _, g in rc.groupby(["definition", "esi"]):          # hide a second cell, so the first cannot be derived
        if small[g.index].sum() == 1 and len(g) > 1:
            small[g["n"][~small[g.index]].idxmin()] = True
    rc = rc.astype({"n": object, "pct_within_esi": object})
    rc.loc[small, ["n", "pct_within_esi"]] = ["suppressed", None]
    rc.to_csv(out / "s12_mcmed_resource_by_esi.csv", index=False)

    # ---- 6. chief-complaint text: overlap with MIMIC-IV-ED (counts only) ---------------------------------
    cc = {}
    r = con.execute("""SELECT COUNT(cc), COUNT(DISTINCT cc), MEDIAN(LENGTH(cc)),
                       MEDIAN(ARRAY_LENGTH(STRING_SPLIT(cc, ' '))) FROM v WHERE esi >= 3""").fetchone()
    cc.update(visits_with_text=r[0], distinct_strings=r[1], median_chars=r[2], median_words=r[3])
    uq = cfg["derived_dir"] / "cc_unique.parquet"
    if uq.exists():
        u = uq.as_posix()
        for k, w in (("any_mimic_string", "TRUE"), ("mimic_top30000", "rank <= 30000")):
            cc[f"pct_visits_exact_match_{k}"] = con.execute(
                f"SELECT ROUND(100*AVG((cc IN (SELECT cc_text FROM '{u}' WHERE {w}))::INT), 1) "
                "FROM v WHERE esi >= 3 AND cc IS NOT NULL").fetchone()[0]
        con.execute(f"""CREATE TEMP TABLE voc AS SELECT DISTINCT UNNEST(REGEXP_EXTRACT_ALL(cc_text, '[a-z][a-z/]+')) w
                        FROM '{u}' WHERE rank <= 30000""")
        cc["pct_words_known_in_mimic"] = con.execute("""
            SELECT ROUND(100*AVG((w IN (SELECT w FROM voc))::INT), 1)
            FROM (SELECT UNNEST(REGEXP_EXTRACT_ALL(cc, '[a-z][a-z/]+')) w FROM v WHERE esi >= 3)""").fetchone()[0]

    ut = {}
    for d in DEFS:
        k, n = con.execute(f"SELECT SUM((lab + n_mod + iv_{d} + fluid{' + proc' if d == 'liberal' else ''} >= 2)::INT), "
                           "COUNT(*) FROM r WHERE esi IN (4, 5)").fetchone()
        ut[d] = {"n_esi4to5": n, "n_2plus": k if (k or 0) >= MIN_CELL else "<11"}
    write_json(out / "s12_mcmed_summary.json", {
        "files": info, "n_visits": n_all, "n_distinct_csn": n_csn, "n_patients": n_mrn,
        "acuity": {str(a): (n if n >= MIN_CELL else "<11") for a, n in esi},
        "arrival_modes_esi3to5": [{"mode": a, "n": n} for a, n in arrival],
        "medication_orders_given_in_ed": tot, "pct_given_med_orders_with_route_word": pct_word,
        "pct_given_med_orders_classified": pct_route, "med_class_by_method": how.to_dict("records"),
        "pct_imaging_rows_with_modality": pct_img, "chief_complaint": cc,
        "resource_undertriage_esi4to5": ut, "min_cell": MIN_CELL})
    log("Done. Written: outputs/s12_mcmed_*.csv and .json (aggregate only)")


if __name__ == "__main__":
    main()

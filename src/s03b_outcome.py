"""Step 03b — Resource-based outcome per ED stay (ESI resource definition).

Inputs  : derived/cohort.parquet, ed_labs.parquet, ed_imaging.parquet, ed_pyxis.parquet (from 03a)
Rules   : src/resource_rules.py
Output (row-level, never share): data_dir/derived/outcome.parquet
    stay_id, lab, img_XR/CT/MRI/US/NUC/FLUORO, n_modalities, iv_strict, iv_primary, iv_liberal,
    iv_fluid, proc_proxy, n_res_strict/primary/liberal, res_class_* (0, 1, 2 = two or more),
    esi_resource_* (5, 4, 3 implied by resource count)
Aggregate outputs (safe to share), in outputs/:
    s03b_resource_by_esi.csv       resource class by nurse ESI, for each definition
    s03b_mistriage_preview.csv     nurse ESI 3-5 vs resource-implied ESI (counts)
    s03b_component_by_esi.csv      % of stays with each resource component, by nurse ESI
    s03b_pyxis_mapping.csv         drug name -> class (names with >= 11 stays)
    s03b_exam_mapping.csv          exam name -> class (names with >= 11 stays)
    s03b_summary.json
"""
from __future__ import annotations

import pandas as pd

from common import connect, load_config, log, write_json
from resource_rules import MODALITIES, classify_drug, classify_exam

MIN_CELL = 11
DEFS = ["strict", "primary", "liberal"]


def main() -> None:
    cfg = load_config()
    out, dd = cfg["output_dir"], cfg["derived_dir"]
    for f in ("cohort", "ed_labs", "ed_imaging", "ed_pyxis"):
        if not (dd / f"{f}.parquet").exists():
            raise SystemExit(f"{f}.parquet not found. Run steps 02 and 03a first.")
    con = connect(cfg)
    q = lambda f: f"'{(dd / f'{f}.parquet').as_posix()}'"  # noqa: E731

    # ---- classify the distinct names (small tables) ---------------------------------------
    ex = con.execute(f"SELECT DISTINCT exam_name FROM {q('ed_imaging')} WHERE exam_name IS NOT NULL").df()
    ex["exam_class"] = ex["exam_name"].map(classify_exam)
    dr = con.execute(f"SELECT DISTINCT name FROM {q('ed_pyxis')} WHERE name IS NOT NULL").df()
    dr["drug_class"] = dr["name"].map(classify_drug)
    con.register("ex_map", ex)
    con.register("dr_map", dr)
    log(f"Classified {len(ex):,} exam names and {len(dr):,} drug names")

    # ---- per-stay flags --------------------------------------------------------------------
    mod_cols = ",\n".join(
        f"COALESCE(MAX((m.exam_class = '{k}')::INT), 0) AS img_{k}" for k in MODALITIES)
    con.execute(f"""
        CREATE TEMP TABLE img AS
        SELECT i.stay_id, {mod_cols},
               COALESCE(MAX((m.exam_class = 'PROCEDURE')::INT), 0) AS img_proc
        FROM {q('ed_imaging')} i LEFT JOIN ex_map m USING (exam_name)
        GROUP BY i.stay_id""")
    con.execute(f"""
        CREATE TEMP TABLE rx AS
        SELECT p.stay_id,
               MAX((d.drug_class = 'parenteral_explicit')::INT)                                  AS rx_explicit,
               MAX((d.drug_class = 'parenteral_nature')::INT)                                    AS rx_nature,
               MAX((d.drug_class = 'mixed')::INT)                                                AS rx_mixed,
               MAX((d.drug_class = 'fluid')::INT)                                                AS rx_fluid,
               MAX((d.drug_class = 'proc_proxy')::INT)                                           AS rx_proc
        FROM {q('ed_pyxis')} p LEFT JOIN dr_map d ON d.name = p.name
        GROUP BY p.stay_id""")
    con.execute(f"CREATE TEMP TABLE lab AS SELECT DISTINCT stay_id, 1 AS lab FROM {q('ed_labs')}")

    mod_sum = " + ".join(f"COALESCE(i.img_{k}, 0)" for k in MODALITIES)
    img_sel = ",\n".join(f"COALESCE(i.img_{k}, 0) AS img_{k}" for k in MODALITIES)
    con.execute(f"""
        CREATE TEMP TABLE base AS
        SELECT c.stay_id, c.subject_id, c.esi_nurse, c.anchor_year_group, c.admitted,
               COALESCE(l.lab, 0) AS lab,
               {img_sel},
               ({mod_sum}) AS n_modalities,
               COALESCE(r.rx_explicit, 0)                                               AS iv_strict,
               GREATEST(COALESCE(r.rx_explicit, 0), COALESCE(r.rx_nature, 0))           AS iv_primary,
               GREATEST(COALESCE(r.rx_explicit, 0), COALESCE(r.rx_nature, 0),
                        COALESCE(r.rx_mixed, 0))                                        AS iv_liberal,
               COALESCE(r.rx_fluid, 0)                                                  AS iv_fluid,
               GREATEST(COALESCE(r.rx_proc, 0), COALESCE(i.img_proc, 0))                AS proc_proxy
        FROM {q('cohort')} c
        LEFT JOIN lab l USING (stay_id)
        LEFT JOIN img i USING (stay_id)
        LEFT JOIN rx  r USING (stay_id)""")

    sel = []
    for d in DEFS:
        extra = " + proc_proxy" if d == "liberal" else ""
        sel.append(f"(lab + n_modalities + iv_{d} + iv_fluid{extra}) AS n_res_{d}")
    con.execute(f"CREATE TEMP TABLE o1 AS SELECT *, {', '.join(sel)} FROM base")
    sel = []
    for d in DEFS:
        sel.append(f"LEAST(n_res_{d}, 2) AS res_class_{d}")
        sel.append(f"CASE WHEN n_res_{d} >= 2 THEN 3 WHEN n_res_{d} = 1 THEN 4 ELSE 5 END "
                   f"AS esi_resource_{d}")
    con.execute(f"CREATE TEMP TABLE outcome AS SELECT *, {', '.join(sel)} FROM o1")
    dst = (dd / "outcome.parquet").as_posix()
    con.execute(f"COPY outcome TO '{dst}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    log(f"Row-level outcome written (do not share): {dst}")

    # ---- aggregate outputs ------------------------------------------------------------------
    rows = []
    for d in DEFS:
        df = con.execute(f"""
            SELECT '{d}' AS definition, esi_nurse, res_class_{d} AS resource_class, COUNT(*) AS n
            FROM outcome GROUP BY ALL ORDER BY 2, 3""").df()
        df["pct_within_esi"] = (100 * df["n"] / df.groupby("esi_nurse")["n"].transform("sum")).round(1)
        rows.append(df)
    by_esi = pd.concat(rows)
    by_esi[by_esi["n"] >= MIN_CELL].to_csv(out / "s03b_resource_by_esi.csv", index=False)

    rows = []
    for d in DEFS:
        rows.append(con.execute(f"""
            SELECT '{d}' AS definition, esi_nurse, esi_resource_{d} AS esi_resource_implied, COUNT(*) AS n
            FROM outcome WHERE esi_nurse BETWEEN 3 AND 5 GROUP BY ALL ORDER BY 2, 3""").df())
    mp = pd.concat(rows)
    mp[mp["n"] >= MIN_CELL].to_csv(out / "s03b_mistriage_preview.csv", index=False)

    comp = con.execute("""
        SELECT esi_nurse, COUNT(*) AS n_stays,
               ROUND(100*AVG(lab), 1) AS pct_lab,
               ROUND(100*AVG(img_XR), 1) AS pct_xr, ROUND(100*AVG(img_CT), 1) AS pct_ct,
               ROUND(100*AVG(img_MRI), 1) AS pct_mri, ROUND(100*AVG(img_US), 1) AS pct_us,
               ROUND(100*AVG(img_NUC), 1) AS pct_nuc, ROUND(100*AVG(img_FLUORO), 1) AS pct_fluoro,
               ROUND(100*AVG(iv_strict), 1) AS pct_iv_strict, ROUND(100*AVG(iv_primary), 1) AS pct_iv_primary,
               ROUND(100*AVG(iv_liberal), 1) AS pct_iv_liberal, ROUND(100*AVG(iv_fluid), 1) AS pct_iv_fluid,
               ROUND(100*AVG(proc_proxy), 1) AS pct_proc_proxy
        FROM outcome GROUP BY 1 ORDER BY 1""").df()
    comp.to_csv(out / "s03b_component_by_esi.csv", index=False)

    px = con.execute(f"""
        SELECT p.name, d.drug_class, COUNT(DISTINCT p.stay_id) AS n_stays
        FROM {q('ed_pyxis')} p LEFT JOIN dr_map d ON d.name = p.name
        GROUP BY ALL HAVING COUNT(DISTINCT p.stay_id) >= {MIN_CELL} ORDER BY n_stays DESC""").df()
    px.to_csv(out / "s03b_pyxis_mapping.csv", index=False)
    em = con.execute(f"""
        SELECT i.exam_name, m.exam_class, COUNT(DISTINCT i.stay_id) AS n_stays
        FROM {q('ed_imaging')} i LEFT JOIN ex_map m USING (exam_name)
        WHERE i.exam_name IS NOT NULL
        GROUP BY ALL HAVING COUNT(DISTINCT i.stay_id) >= {MIN_CELL} ORDER BY n_stays DESC""").df()
    em.to_csv(out / "s03b_exam_mapping.csv", index=False)

    dist = {}
    for d in DEFS:
        dist[d] = {str(k): int(v) for k, v in con.execute(
            f"SELECT res_class_{d}, COUNT(*) FROM outcome GROUP BY 1 ORDER BY 1").fetchall()}
    write_json(out / "s03b_summary.json", {
        "n_stays": int(con.execute("SELECT COUNT(*) FROM outcome").fetchone()[0]),
        "resource_class_distribution": dist,
        "stays_with_no_observable_resource_primary": int(con.execute(
            "SELECT COUNT(*) FROM outcome WHERE n_res_primary = 0").fetchone()[0]),
        "unobservable_in_data": ["ECG", "specialty consultation", "most procedures",
                                 "IV fluids not dispensed through Pyxis"],
    })
    log("Aggregate outputs written: s03b_resource_by_esi.csv, s03b_mistriage_preview.csv, "
        "s03b_component_by_esi.csv, s03b_pyxis_mapping.csv, s03b_exam_mapping.csv, s03b_summary.json")


if __name__ == "__main__":
    main()

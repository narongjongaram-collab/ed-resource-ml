"""Step 14 — Further checks, added after the main results were known.

Nothing is refitted. The saved LightGBM models and saved predictions of steps 08 and 13c are reused.
  1  later : stays removed by the year restriction (estimated year after 2017) scored with the final model, next to
             the test era; test era by prior ED visit; check of stays dated before the anchor year
  3  labels: resource label without tests that may be point of care, without products usually given subcutaneously,
             and with event times limited to the ED stay, in MIMIC-IV-ED and in MC-MED
  5  thresholds: comparison with nurse triage and screening points from the training-only model throughout
             (thresholds and predictions from the same model), next to the refitted model
  6  levels: calibration and net benefit within nurse-assigned levels in both databases

Aggregate outputs only (counts below 11 suppressed), outputs/s14_*.csv
Usage:  caffeinate -i python src/s14_robustness.py --mcmed-dir ~/MC-MED [--B 1000]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

from common import connect, fail, load_config, log, pq, table_file
from resource_rules import classify_drug
from s09b_evaluate import MIN_CELL, calcurve, calib, cluster_index, fit_ab, logit, net_benefit, recal, score_fns, sup

SC = re.compile(r"\b(sc|sq|subq|subcut\w*)\b|enoxaparin|fondaparinux|dalteparin|sumatriptan|terbutaline|epoetin|filgrastim", re.I)
HEP = re.compile(r"\bheparin\b", re.I)
HEP_IV = re.compile(r"\b(iv|bag|infusion|drip|bolus|premix|ivpb)\b", re.I)


def is_sc(n):
    n = str(n)
    return bool(SC.search(n)) or (bool(HEP.search(n)) and not HEP_IV.search(n))


def ci(x, k=4):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return (round(float(np.quantile(x, .025)), k), round(float(np.quantile(x, .975)), k)) if len(x) else (None, None)


def auc(y, p):
    return roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan


def boot(groups, seed, B):
    return cluster_index(np.asarray(groups), np.random.default_rng(seed), B)


# ------------------------------------------------------------------------------------------------ 1 later stays
def later(cfg, B):
    dd, out, seed = cfg["derived_dir"], cfg["output_dir"], int(cfg["seed"])
    g = json.loads((dd / "feature_groups.json").read_text())
    cols = [c for s in g["feature_sets"]["E_full"] for c in g["feature_groups"][s]]
    df = pd.read_parquet(dd / "matrix.parquet")
    sp = pd.read_parquet(dd / "split.parquet")
    if "anchor_year_group" in sp:
        sp["offset"] = sp["est_year"] - sp["anchor_year_group"].str[:4].astype(int) - 1
        t = sp.groupby("anchor_year_group").agg(n_stays=("stay_id", "size"), min_est_year=("est_year", "min"),
                                                 stays_before_anchor_year=("offset", lambda x: sup(int((x < 0).sum()))),
                                                 pct_in_anchor_year=("offset", lambda x: round(100 * (x == 0).mean(), 1)))
        t.to_csv(out / "s14_anchor_offset.csv")
        log("\n" + t.to_string())
    df = df[df["in_esi3to5"] == 1].reset_index(drop=True)
    X = df[cols].values.astype("float32")
    P = lgb.Booster(model_file=str(dd / "models" / "resource_lgbm_E_full.txt")).predict(X)
    pc = lgb.Booster(model_file=str(dd / "models" / "critical_lgbm_E_full.txt")).predict(X)
    ref = pd.read_parquet(dd / "preds" / "resource_lgbm_E_full.parquet")
    ref = ref[ref["split"] == "test"].set_index("stay_id")[["p0", "p1", "p2"]]
    te = (df["split"] == "test").values
    log(f"check: largest difference from the saved test predictions = "
        f"{np.abs(P[te] - ref.loc[df.loc[te, 'stay_id']].values).max():.2e} (should be ~0)")
    rem = ((df["split"] != "test") & (df["use_primary"] == 0)).values
    dev = set(df.loc[(df["split"] != "test") & (df["use_primary"] == 1), "subject_id"])
    known = df["subject_id"].isin(dev).values
    prior = (df["prior_ed_visits_365d"].fillna(0) > 0).values
    pops = {"Test era": te, "Test era, no ED visit in the preceding year": te & ~prior,
            "Test era, ED visit in the preceding year": te & prior,
            "Removed stays (after 2017, earlier groups)": rem,
            "Removed stays, patient not in the development data": rem & ~known,
            "Removed stays, patient also in the development data": rem & known,
            "All stays after 2017": te | rem}
    y = df["res_class_primary"].astype(int).values
    crit, esi, sub = df["crit_24h"].astype(int).values, df["esi_nurse"].astype(int).values, df["subject_id"].values
    fns, rows = score_fns("resource"), []
    for name, m in pops.items():
        if m.sum() < 200:
            log(f"  skipped (fewer than 200 stays): {name}")
            continue
        yy, pp, cc, low, u = y[m], P[m], crit[m], esi[m] >= 4, (esi[m] >= 4) & (y[m] == 2)
        fs = {**{k: (lambda i, f=f: f(yy[i], pp[i])) for k, f in fns.items()},
              "auc_undertriage_esi4to5": lambda i: auc((yy[i][low[i]] == 2).astype(int), pp[i][low[i], 2]),
              "auc_critical": lambda i: auc(cc[i], pc[m][i])}
        bs = {k: [] for k in fs}
        for i in boot(sub[m], seed, B):
            for k, f in fs.items():
                bs[k].append(f(i))
        a = np.arange(m.sum())
        base = {"population": name, "n": int(m.sum()), "n_patients": int(pd.unique(sub[m]).size), "n_esi4to5": sup(int(low.sum())),
                "age_median": float(np.median(df["age"].values[m])), "resource_undertriage_n": sup(int(u.sum())),
                "resource_undertriage_pct": round(100 * u.mean(), 2) if u.sum() >= MIN_CELL else None,
                "critical_n": sup(int(cc.sum())), **{f"{k}_2plus": v for k, v in calib((yy == 2).astype(int), pp[:, 2]).items()}}
        for k, f in fs.items():
            if k == "auc_undertriage_esi4to5" and u.sum() < 50 or k == "auc_critical" and cc.sum() < 50:
                continue
            lo, hi = ci(bs[k])
            rows.append({**base, "metric": k, "estimate": round(float(f(a)), 4), "ci_low": lo, "ci_high": hi})
        log(f"  {name}: n {m.sum():,}  macro-AUROC {fs['macro_auc_ovr'](a):.4f}")
        pd.DataFrame(rows).to_csv(out / "s14_later_stays.csv", index=False)


# ------------------------------------------------------------------------------------------------ 3 labels
def discordance(y, esi):
    r = 5 - y
    u = (esi >= 4) & (y == 2)
    return {"n": len(y), "pct_2plus": round(100 * (y == 2).mean(), 2), "agreement_pct": round(100 * (esi == r).mean(), 2),
            "resource_undertriage_n": sup(int(u.sum())),
            "resource_undertriage_pct": round(100 * u.mean(), 2) if u.sum() >= MIN_CELL else None,
            "undertriage_pct_of_esi4to5": round(100 * u.sum() / max(1, (esi >= 4).sum()), 2) if u.sum() >= MIN_CELL else None}


def label_rows(db, pop, variants, y0, esi, p, g, seed, B):
    rows = []
    for v, y in variants.items():
        two, low = (y == 2).astype(int), esi >= 4
        r = {"database": db, "population": pop, "definition": v, **discordance(y, esi),
             "pct_class_changed": round(100 * (y != y0).mean(), 2)}
        if p is not None:
            b = [(auc(two[i], p[i]), auc(two[i][low[i]], p[i][low[i]])) for i in boot(g, seed, B)]
            for j, (k, e) in enumerate((("auc_2plus", auc(two, p)), ("auc_undertriage_esi4to5", auc(two[low], p[low])))):
                lo, hi = ci([x[j] for x in b])
                r.update({k: round(float(e), 4), f"{k}_low": lo, f"{k}_high": hi})
        rows.append(r)
    return rows


def labels_mimic(cfg, B):
    dd, out, seed = cfg["derived_dir"], cfg["output_dir"], int(cfg["seed"])
    con = connect(cfg)
    q = lambda f: f"'{(dd / f'{f}.parquet').as_posix()}'"  # noqa: E731
    d = con.execute(f"SELECT DISTINCT itemid, label, fluid, category FROM {pq(cfg, 'd_labitems')}").df()
    lab, cat, fl = (d[c].fillna("").str.lower() for c in ("label", "category", "fluid"))
    d["analyzer"] = cat.str.contains("blood gas")
    d["core"] = ~d["analyzer"] & ~lab.str.contains(r"\bhold\b|uhold") & ~(lab.str.contains("hcg") & fl.str.contains("urine"))
    d["blood"] = d["core"] & ~fl.str.contains("urine")
    con.register("li", d[["itemid", "analyzer", "core", "blood"]])
    dr = con.execute(f"SELECT DISTINCT name FROM {q('ed_pyxis')} WHERE name IS NOT NULL").df()
    dr["cls"], dr["sc"] = dr["name"].map(classify_drug), dr["name"].map(is_sc)
    con.register("dm", dr)
    par = "m.cls IN ('parenteral_explicit', 'parenteral_nature')"
    win = "p.charttime BETWEEN c.intime AND c.outtime"
    t = con.execute(f"""
        WITH l AS (SELECT x.stay_id, 1 AS lab, MAX((NOT COALESCE(li.analyzer, FALSE))::INT) AS lab_noanalyzer,
                          MAX(COALESCE(li.core, TRUE)::INT) AS lab_core, MAX(COALESCE(li.blood, TRUE)::INT) AS lab_blood
                   FROM {q('ed_labs')} x LEFT JOIN li USING (itemid) GROUP BY 1),
             r AS (SELECT p.stay_id, MAX(({par})::INT) AS iv, MAX(({par} AND NOT m.sc)::INT) AS iv_nosc,
                          MAX(({par} AND {win})::INT) AS iv_win, MAX(({par} AND NOT m.sc AND {win})::INT) AS iv_all,
                          MAX((m.cls = 'fluid')::INT) AS fl, MAX((m.cls = 'fluid' AND {win})::INT) AS fl_win
                   FROM {q('ed_pyxis')} p JOIN {q('cohort')} c USING (stay_id) LEFT JOIN dm m ON m.name = p.name GROUP BY 1)
        SELECT o.stay_id, o.n_modalities, o.res_class_primary, l.* EXCLUDE (stay_id), r.* EXCLUDE (stay_id)
        FROM {q('outcome')} o LEFT JOIN l USING (stay_id) LEFT JOIN r USING (stay_id)
        WHERE o.esi_nurse BETWEEN 3 AND 5""").df().fillna(0)
    n = {"Main (primary definition)": t["lab"] + t["iv"] + t["fl"],
         "Laboratory without blood-gas analyzer tests": t["lab_noanalyzer"] + t["iv"] + t["fl"],
         "Also without urine hCG and hold tubes": t["lab_core"] + t["iv"] + t["fl"],
         "Also without any urine test": t["lab_blood"] + t["iv"] + t["fl"],
         "Without products usually given subcutaneously": t["lab"] + t["iv_nosc"] + t["fl"],
         "Dispensing time within the ED stay": t["lab"] + t["iv_win"] + t["fl_win"],
         "All restrictions, urine tests kept": t["lab_core"] + t["iv_all"] + t["fl_win"],
         "All restrictions, no urine test": t["lab_blood"] + t["iv_all"] + t["fl_win"]}
    Y = {k: (v + t["n_modalities"]).clip(upper=2).astype(int) for k, v in n.items()}
    k0 = "Main (primary definition)"
    log(f"check: recomputed main label differs from the stored one in {100 * (Y[k0] != t['res_class_primary']).mean():.3f}% of stays (should be 0)")
    m = pd.read_parquet(dd / "matrix.parquet", columns=["stay_id", "subject_id", "esi_nurse", "split"])
    m = t[["stay_id"]].merge(m, on="stay_id", how="left", validate="one_to_one")
    esi, te = m["esi_nurse"].astype(int).values, (m["split"] == "test").values
    pr = pd.read_parquet(dd / "preds" / "resource_lgbm_E_full.parquet")
    p = pr[pr["split"] == "test"].set_index("stay_id")["p2"].reindex(m.loc[te, "stay_id"]).values
    rows = label_rows("MIMIC-IV-ED", "All eras, levels 3-5", {k: v.values for k, v in Y.items()}, Y[k0].values, esi, None, None, seed, 0)
    rows += label_rows("MIMIC-IV-ED", "Test era, levels 3-5", {k: v.values[te] for k, v in Y.items()}, Y[k0].values[te], esi[te], p,
                       m.loc[te, "subject_id"].values, seed, B)
    pd.DataFrame(rows).to_csv(out / "s14_labels_mimic.csv", index=False)
    log("\n" + pd.DataFrame(rows)[["population", "definition", "pct_2plus", "resource_undertriage_n", "resource_undertriage_pct"]].to_string(index=False))


def labels_mcmed(cfg, folder, B):
    from s13a_mcmed_build import classify_med
    dd, out, seed = cfg["derived_dir"], cfg["output_dir"], int(cfg["seed"])
    md = dd / "mcmed"
    con = connect(cfg)
    for t in ("visits", "orders", "labs", "rads"):
        f = table_file(folder, t)
        if f is None:
            fail(f"{t}.csv not found in {folder}")
        con.execute(f"CREATE VIEW {t}_raw AS SELECT * FROM read_csv_auto('{f.as_posix()}', header=true, all_varchar=true, quote='\"', escape='\"')")
    v = pd.read_parquet(md / "visits.parquet")
    v["csn"] = v["csn"].astype(str)
    w = con.execute("""SELECT CSN AS csn, TRY_CAST(Arrival_time AS TIMESTAMP) AS t_in, TRY_CAST(Departure_time AS TIMESTAMP) AS t_dep,
                              TRY_CAST(ED_LOS AS DOUBLE) AS los FROM visits_raw""").df().drop_duplicates("csn")
    w = v[["csn"]].merge(w, on="csn", how="left", validate="one_to_one")
    w["t_out"] = w["t_dep"].where(w["t_dep"].notna(), w["t_in"] + pd.to_timedelta((w["los"] * 3600).round(), unit="s"))
    con.register("v", w[["csn", "t_in", "t_out"]])
    nm = con.execute("SELECT DISTINCT TRIM(Procedure_name) AS name FROM orders_raw WHERE LOWER(Order_type) = 'medications'").df()
    nm["par"], nm["sc"] = nm["name"].map(classify_med) == "parenteral", nm["name"].map(is_sc)
    con.register("nm", nm)
    a = con.execute("""
        SELECT r.CSN AS csn, MAX((nm.par AND ta <= v.t_out)::INT) AS iv, MAX((nm.par AND ta BETWEEN v.t_in AND v.t_out)::INT) AS iv_win,
               MAX((nm.par AND NOT nm.sc AND ta <= v.t_out)::INT) AS iv_nosc,
               MAX((nm.par AND NOT nm.sc AND ta BETWEEN v.t_in AND v.t_out)::INT) AS iv_all
        FROM (SELECT CSN, TRIM(Procedure_name) AS name, TRY_CAST(First_admin_time AS TIMESTAMP) AS ta FROM orders_raw
              WHERE LOWER(TRIM(Order_type)) = 'medications') r JOIN v ON v.csn = r.CSN JOIN nm ON nm.name = r.name GROUP BY 1""").df()
    lt = "LOWER(TRIM(r.Order_type)) IN ('lab', 'lab panel', 'lab only', 'microbiology', 'microbiology culture', 'hiv lab restricted', 'blood bank')"
    b = con.execute(f"""SELECT r.CSN AS csn, MAX(({lt} AND TRY_CAST(r.Order_time AS TIMESTAMP) <= v.t_out)::INT) AS lab_ord,
                               MAX(({lt} AND TRY_CAST(r.Order_time AS TIMESTAMP) BETWEEN v.t_in AND v.t_out)::INT) AS lab_ord_win
                        FROM orders_raw r JOIN v ON v.csn = r.CSN GROUP BY 1""").df()
    c = con.execute("""SELECT r.CSN AS csn, MAX((TRY_CAST(r.Order_time AS TIMESTAMP) <= v.t_out)::INT) AS lab,
                              MAX((TRY_CAST(r.Order_time AS TIMESTAMP) BETWEEN v.t_in AND v.t_out)::INT) AS lab_win
                       FROM labs_raw r JOIN v ON v.csn = r.CSN GROUP BY 1""").df()
    from resource_rules import MODALITIES, classify_exam
    ex = con.execute("SELECT DISTINCT TRIM(Study) AS study FROM rads_raw WHERE Study IS NOT NULL").df()
    ex["m"] = [("XR" if re.match(r"(?i)^(xr|x-ray)\b", s) else "FLUORO" if s.upper().startswith("FL ") else
                "PROCEDURE" if re.match(r"(?i)^n?ir\b", s) else classify_exam(s)) for s in ex["study"]]
    con.register("ex", ex[ex["m"].isin(MODALITIES)])
    e = con.execute("""SELECT r.CSN AS csn, COUNT(DISTINCT CASE WHEN TRY_CAST(r.Order_time AS TIMESTAMP) <= v.t_out THEN ex.m END) AS n_mod,
                              COUNT(DISTINCT CASE WHEN TRY_CAST(r.Order_time AS TIMESTAMP) BETWEEN v.t_in AND v.t_out THEN ex.m END) AS n_mod_win
                       FROM rads_raw r JOIN v ON v.csn = r.CSN JOIN ex ON ex.study = TRIM(r.Study) GROUP BY 1""").df()
    t = v[["csn"]]
    for x in (a, b, c, e):
        t = t.merge(x, on="csn", how="left")
    t = t.fillna(0)
    n = {"Main (laboratory, imaging, parenteral medication)": t["lab"] + t["n_mod"] + t["iv"],
         "Events limited to arrival-departure": t["lab_win"] + t["n_mod_win"] + t["iv_win"],
         "Without products usually given subcutaneously": t["lab"] + t["n_mod"] + t["iv_nosc"],
         "Laboratory from orders that are not point of care": t["lab_ord"] + t["n_mod"] + t["iv"],
         "All restrictions": t["lab_ord_win"] + t["n_mod_win"] + t["iv_all"]}
    Y = {k: x.clip(upper=2).astype(int).values for k, x in n.items()}
    y0 = v["y_primary"].values
    log(f"check: recomputed MC-MED label differs from the stored one in {100 * (next(iter(Y.values())) != y0).mean():.3f}% of visits (should be 0)")
    p = pd.read_parquet(md / "preds.parquet")
    p["csn"] = p["csn"].astype(str)
    p = p.set_index("csn").loc[v["csn"], "lgbm_E_full_p2"].values
    rows = label_rows("MC-MED", "Levels 3-5", Y, y0, v["esi_nurse"].astype(int).values, p, v["mrn"].values, seed, min(B, 300))
    pd.DataFrame(rows).to_csv(out / "s14_labels_mcmed.csv", index=False)
    log("\n" + pd.DataFrame(rows)[["definition", "pct_2plus", "resource_undertriage_n", "resource_undertriage_pct"]].to_string(index=False))


# ------------------------------------------------------------------------------------------------ 5 thresholds
def thresholds(cfg, B):
    dd, out, seed = cfg["derived_dir"], cfg["output_dir"], int(cfg["seed"])
    meta = pd.read_parquet(dd / "matrix.parquet", columns=["stay_id", "subject_id", "esi_nurse"])
    d = pd.read_parquet(dd / "preds" / "resource_lgbm_E_full.parquet").merge(meta, on="stay_id", how="left")
    dc = pd.read_parquet(dd / "preds" / "critical_lgbm_E_full.parquet").merge(meta, on="stay_id", how="left")
    va, vc = d[d["split"] == "valid"], dc[dc["split"] == "valid"]
    ev, yv = (va["p1"] + 2 * va["p2"]).values, va["y"].astype(int).values
    c0, c1 = np.quantile(ev, np.mean(yv == 0)), np.quantile(ev, np.mean(yv <= 1))
    cmp_, scr = [], []

    def points(task, model, y, p, g, yval, pval):
        a = [auc(y[i], p[i]) for i in boot(g, seed, B)]
        for sp in (.8, .9, .95):
            t = np.quantile(pval[yval == 0], sp)
            f = lambda i: (lambda pos, yy: (pos[yy == 1].mean(), 1 - pos[yy == 0].mean(), yy[pos].mean() if pos.any() else np.nan))(p[i] >= t, y[i])  # noqa: E731
            est, bs = f(np.arange(len(y))), np.array([f(i) for i in boot(g, seed, B)])
            tp = int(((p >= t) & (y == 1)).sum())
            row = {"task": task, "model": model, "n": len(y), "n_events": sup(int(y.sum())), "auc": round(float(auc(y, p)), 4),
                   "auc_low": ci(a)[0], "auc_high": ci(a)[1], "target_specificity": sp, "threshold": round(float(t), 4),
                   "flagged_pct": round(100 * float((p >= t).mean()), 2)}
            for j, k in enumerate(("sensitivity", "specificity", "ppv")):
                lo, hi = ci(bs[:, j])
                row.update({k: round(float(est[j]), 4), f"{k}_low": lo, f"{k}_high": hi} if tp >= MIN_CELL else {k: None})
            scr.append(row)

    for split, name in (("test", "refitted"), ("test_trainonly", "training-only")):
        s = d[d["split"] == split]
        P, y, nurse = s[["p0", "p1", "p2"]].values, s["y"].astype(int).values, s["esi_nurse"].astype(int).values
        r, e = 5 - y, P[:, 1] + 2 * P[:, 2]
        for rule, cls in (("most probable class", P.argmax(1)), ("cut points", np.where(e <= c0, 0, np.where(e <= c1, 1, 2)))):
            m = 5 - cls
            b1, b2 = int(((nurse == r) & (m != r)).sum()), int(((nurse != r) & (m == r)).sum())
            u1, u2 = int(((nurse <= r) & (m > r)).sum()), int(((nurse > r) & (m <= r)).sum())
            cmp_.append({"model": name, "rule": rule, "n": len(y), "nurse_agreement_pct": round(100 * (nurse == r).mean(), 2),
                         "agreement_pct": round(100 * (m == r).mean(), 2), "undertriage_pct": round(100 * (m > r).mean(), 2),
                         "overtriage_pct": round(100 * (m < r).mean(), 2), "only_nurse_agrees": sup(b1), "only_model_agrees": sup(b2),
                         "only_model_undertriages": sup(u1), "only_nurse_undertriages": sup(u2),
                         "p_agreement": binomtest(min(b1, b2), max(1, b1 + b2), .5).pvalue})
        low, lv = nurse >= 4, va["esi_nurse"].values >= 4
        points("resource undertriage, ESI 4-5", name, (y[low] == 2).astype(int), P[low, 2], s["subject_id"].values[low],
               (yv[lv] == 2).astype(int), va["p2"].values[lv])
        k = dc[dc["split"] == split]
        points("critical outcome, ESI 3-5", name, k["y"].astype(int).values, k["p1"].values, k["subject_id"].values,
               vc["y"].astype(int).values, vc["p1"].values)
    pd.DataFrame(cmp_).to_csv(out / "s14_triage_compare.csv", index=False)
    pd.DataFrame(scr).to_csv(out / "s14_screen_points.csv", index=False)
    log("\n" + pd.DataFrame(cmp_).iloc[:, :8].to_string(index=False))
    log("\n" + pd.DataFrame(scr)[["task", "model", "auc", "target_specificity", "sensitivity", "specificity", "ppv", "flagged_pct"]].to_string(index=False))


# ------------------------------------------------------------------------------------------------ 6 calibration by level
def levels(cfg):
    dd, out, seed = cfg["derived_dir"], cfg["output_dir"], int(cfg["seed"])
    meta = pd.read_parquet(dd / "matrix.parquet", columns=["stay_id", "esi_nurse"])
    d = pd.read_parquet(dd / "preds" / "resource_lgbm_E_full.parquet")
    d = d[d["split"] == "test"].merge(meta, on="stay_id", how="left")
    v = pd.read_parquet(dd / "mcmed" / "visits.parquet")
    p = pd.read_parquet(dd / "mcmed" / "preds.parquet").set_index("csn").loc[v["csn"]]
    pats = pd.unique(v["mrn"])                                                      # same 20% as in step 13c
    upd = np.isin(v["mrn"].values, np.random.default_rng(seed).permutation(pats)[: int(.2 * len(pats))])
    rows, cur, dca = [], [], []

    def add(db, stage, cname, y, q, esi):
        ev = {e: int(min(y[esi == e].sum(), (1 - y[esi == e]).sum())) for e in (4, 5)}
        g = {"3": esi == 3, "4 and 5": esi >= 4}
        if min(ev.values()) >= MIN_CELL:                                            # otherwise level 5 could be derived
            g.update({"4": esi == 4, "5": esi == 5})
        for k, m in g.items():
            if min(y[m].sum(), (1 - y[m]).sum()) >= MIN_CELL:
                rows.append({"database": db, "stage": stage, "class": cname, "nurse_esi": k, "n": int(m.sum()), **calib(y[m], q[m])})

    for c, cname in ((2, "2+ resources"), (0, "0 resources")):
        y, q, esi = (d["y"].values == c).astype(int), d[f"p{c}"].values, d["esi_nurse"].astype(int).values
        add("MIMIC-IV-ED test era", "main model", cname, y, q, esi)
        ym, qm, em = (v["y_primary"].values == c).astype(int), p[f"lgbm_E_full_p{c}"].values, v["esi_nurse"].astype(int).values
        add("MC-MED", "as transported", cname, ym, qm, em)
        t = ~upd
        add("MC-MED 80%", "before update", cname, ym[t], qm[t], em[t])
        a, _ = fit_ab(logit(qm[upd]), ym[upd], fix_slope=1.0)
        add("MC-MED 80%", "one intercept", cname, ym[t], recal(qm[t], a, 1.0), em[t])
        z = qm.copy()
        for g in (em == 3, em >= 4):
            a, _ = fit_ab(logit(qm[upd & g]), ym[upd & g], fix_slope=1.0)
            z[g] = recal(qm[g], a, 1.0)
        add("MC-MED 80%", "intercept by level (3; 4 and 5)", cname, ym[t], z[t], em[t])
        if c == 2:
            for db, yy, qq, ee in (("MIMIC-IV-ED test era", y, q, esi), ("MC-MED, as transported", ym, qm, em)):
                m = ee >= 4
                cur += [{"database": db, **x} for x in calcurve(yy[m], qq[m], "levels 4 and 5", 5)]
                dca += [{"database": db, "population": "levels 4 and 5", **x} for x in net_benefit(yy[m], qq[m], [.05, .1, .15, .2, .25, .3, .35, .4, .5])]
    pd.DataFrame(rows).to_csv(out / "s14_calibration_by_level.csv", index=False)
    pd.DataFrame(cur).to_csv(out / "s14_calcurve_esi4to5.csv", index=False)
    pd.DataFrame(dca).to_csv(out / "s14_dca_esi4to5.csv", index=False)
    log("\n" + pd.DataFrame(rows).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mcmed-dir", default="~/MC-MED")
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--parts", default="6,5,3,1", help="which checks to run")
    args = ap.parse_args()
    cfg = load_config()
    dd = cfg["derived_dir"]
    folder = Path(args.mcmed_dir).expanduser().resolve()
    if any(k in str(folder) for k in ("CloudStorage", "OneDrive", "Mobile Documents")):
        fail("MC-MED is inside a cloud-synced folder. Move it outside OneDrive/iCloud first.")
    need = ["matrix", "outcome", "cohort", "split", "ed_labs", "ed_pyxis", "mcmed/visits", "mcmed/preds",
            "preds/resource_lgbm_E_full", "preds/critical_lgbm_E_full"]
    miss = [f for f in need if not (dd / f"{f}.parquet").exists()] + \
           [m for m in ("resource", "critical") if not (dd / "models" / f"{m}_lgbm_E_full.txt").exists()]
    if miss:
        fail("missing files: " + ", ".join(miss))
    parts = args.parts.split(",")
    if "6" in parts:
        log("PART 6  calibration by nurse level")
        levels(cfg)
    if "5" in parts:
        log("PART 5  thresholds from one model")
        thresholds(cfg, args.B)
    if "3" in parts:
        log("PART 3  resource label")
        labels_mimic(cfg, args.B)
        labels_mcmed(cfg, folder, args.B)
    if "1" in parts:
        log("PART 1  removed stays and the test era")
        later(cfg, args.B)
    log("Done. Written: outputs/s14_*.csv (aggregate only)")


if __name__ == "__main__":
    main()

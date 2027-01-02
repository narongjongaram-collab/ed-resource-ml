"""Step 15 — Closest common endpoint in both databases (post hoc, added after the plan of 25 December 2026).

Question: how much of the difference between MIMIC-IV-ED and MC-MED comes from how resources are measured?
The main labels differ in the medication component (dispensing records in MIMIC-IV-ED, administrations in MC-MED) and in
intravenous fluids (counted in MIMIC-IV-ED only). Here the same labels are built in both databases:
    main            primary definition of each database (main analysis)
    lab_img_med     laboratory + imaging + parenteral medication (no fluids in either database)
    lab_img         laboratory + imaging only (no medication in either database): the closest common endpoint

Step 13c did not save the shared-predictor predictions for MIMIC-IV-ED, so the shared-predictor model with all features
(LightGBM, set E) is fitted once more with the same data, seed and tuned parameters. The model is still trained on the
primary definition; nothing is trained on the new labels. The script stops if the repeated fit does not reproduce the saved
MC-MED predictions and the AUROCs of step 13c.

Aggregate outputs only (counts below 11 suppressed), outputs/:
    s15_definitions.csv   resource use, discordance, macro-AUROC and AUROC for 2+ resources, by database and definition
    s15_transport.csv     MC-MED minus MIMIC-IV-ED for each definition
    s15_screen.csv        screen in nurse ESI 4-5, thresholds unchanged (MIMIC-IV-ED validation era, main label)
    s15_calibration.csv   shared-predictor model in the MIMIC-IV-ED test era, main label, by nurse level
    s15_characteristics.csv   patients at nurse ESI 3-5 in both test populations (step 09c covers levels 1-5)
    s15_checks.json       reproduction checks
No row-level file is written.
Usage:  caffeinate -i python src/s15_lab_imaging.py [--B 200] [--B-screen 1000]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import roc_auc_score

from common import connect, fail, load_config, log, write_json
from s05b_llm_cc import PROMPT_VERSION
from s07_matrix import load_chunks
from s08_models import run_model
from s09b_evaluate import MIN_CELL, calib, cluster_index, score_fns, sup
from s13a_mcmed_build import read_labels
from s13c_external_validation import BASE, llm_columns, unit

M, S = "MIMIC-IV-ED test era", "MC-MED"
DEFS = {"main": "Main definition of each database",
        "lab_img_med": "Laboratory, imaging, parenteral medication (no fluids)",
        "lab_img": "Laboratory and imaging only"}


def ci(x):
    x = np.asarray(x, dtype=float)
    return {"ci_low": round(float(np.quantile(x, .025)), 4), "ci_high": round(float(np.quantile(x, .975)), 4)}


def shared_model(cfg):
    """Same steps as s13c_external_validation.main() up to the predictions of LightGBM set E_full."""
    dd, out, md = cfg["derived_dir"], cfg["output_dir"], cfg["derived_dir"] / "mcmed"
    seed, nj = int(cfg["seed"]), int(cfg["duckdb"]["threads"])
    tuned = json.loads((out / "s08_best_params_resource.json").read_text())["best_params"]
    con = connect(cfg)
    mat = pd.read_parquet(dd / "matrix.parquet")
    llm = [c for c in mat.columns if c.startswith("llm_") and c not in ("llm_nn", "llm_sim")]
    f = con.execute(f"SELECT stay_id, arrival_transport, cc_text FROM '{(dd / 'features.parquet').as_posix()}'").df()
    mat = mat.merge(f, on="stay_id", how="left", validate="one_to_one")
    mat["arrival_ems"] = mat["arrival_transport"].fillna("").str.upper().str.contains("AMBUL|HELI").astype("float32")
    mat["cc_text"] = mat["cc_text"].fillna("")
    fit_txt = mat.loc[(mat["split"] == "train") & (mat["use_primary"] == 1), "cc_text"]
    mi = mat[mat["in_esi3to5"] == 1].reset_index(drop=True)
    mc = pd.read_parquet(md / "visits.parquet")
    cv = CountVectorizer(binary=True, max_features=200, min_df=50, token_pattern=r"[a-z][a-z/]+", lowercase=True).fit(fit_txt)
    bow = [f"bow_{w}" for w in cv.get_feature_names_out()]
    e1 = load_chunks(dd / "cc_embed").drop_duplicates("cc_text")
    e1 = unit(e1[e1["cc_text"].isin(set(mat["cc_text"]))])
    e2 = unit(pd.read_parquet(md / "embed.parquet").drop_duplicates("cc_text"))
    pca = PCA(n_components=min(32, e1.shape[1]), random_state=seed).fit(
        e1.loc[pd.Index(fit_txt.unique()).intersection(e1.index)].values)
    emb = [f"emb_{i + 1:02d}" for i in range(pca.n_components_)]
    lab = read_labels(dd, PROMPT_VERSION)
    new = load_chunks(md / "llm")
    if new is not None:
        lab = pd.concat([lab, new[new["status"] == "ok"]]).drop_duplicates("cc_text")

    def assemble(d, e, L):
        b = d[BASE].astype("float32").reset_index(drop=True)
        w = pd.DataFrame(cv.transform(d["cc_text"]).toarray().astype("float32"), columns=bow)
        p = pd.DataFrame(pca.transform(e.values).astype("float32"), index=e.index, columns=emb).reindex(d["cc_text"]).reset_index(drop=True)
        return pd.concat([b, w, L.reset_index(drop=True), p], axis=1)

    c = [*BASE, *bow, *llm, *emb]                                       # order of set E_full in step 13c
    Xm = assemble(mi, e1, mi[llm].astype("float32"))[c]
    Xc = assemble(mc, e2, llm_columns(lab, mc["cc_text"])[llm])[c]
    ym, pr = mi["res_class_primary"].astype(int).values, (mi["use_primary"] == 1).values
    tr, va = (mi["split"] == "train").values & pr, (mi["split"] == "valid").values & pr
    te = (mi["split"] == "test").values
    log(f"fitting LightGBM set E_full once ({len(c)} features; train {tr.sum():,}, validation {va.sum():,})")
    t0, nt = time.time(), int(te.sum())
    pv, pt, pt0, _, _ = run_model("lgbm", "resource", Xm.loc[tr].values, ym[tr], Xm.loc[va].values, ym[va],
                                  np.vstack([Xm.loc[te].values, Xc.values]), tuned, seed, nj)
    log(f"  done in {time.time() - t0:.0f}s")
    return mi, mc, te, va, pv, {M: pt[:nt], S: pt[nt:]}, {M: pt0[:nt], S: pt0[nt:]}


def reproduce(cfg, mc, P, yt):
    """Compare the repeated fit with what step 13c saved. Stops if they differ by more than rounding."""
    saved = pd.read_parquet(cfg["derived_dir"] / "mcmed" / "preds.parquet")
    saved["csn"] = saved["csn"].astype(str)
    saved = saved.set_index("csn").loc[mc["csn"].astype(str), [f"lgbm_E_full_p{j}" for j in range(3)]].values
    chk = {"max_abs_difference_mcmed_predictions": float(np.abs(saved - P[S]).max())}
    d = pd.read_csv(cfg["output_dir"] / "s13c_discrimination.csv")
    d = d[(d["model"] == "lgbm") & (d["feature_set"] == "E_full")]
    fns, worst = score_fns("resource"), 0.0
    for db in (M, S):
        for m in ("macro_auc_ovr", "auc_2plus"):
            old = float(d[(d["database"] == db) & (d["metric"] == m)]["estimate"].iloc[0])
            new = float(fns[m](yt[db], P[db]))
            chk[f"{db}: {m}"] = {"step_13c": old, "repeated_fit": round(new, 4)}
            worst = max(worst, abs(old - new))
    chk["largest_auroc_difference"] = round(worst, 5)
    chk["reproduced"] = bool(worst < 0.0006)
    write_json(cfg["output_dir"] / "s15_checks.json", chk)
    log("reproduction check:\n" + json.dumps(chk, indent=2))
    if not chk["reproduced"]:
        fail("the repeated fit does not reproduce step 13c. Do not use the results; send s15_checks.json for review.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=200, help="bootstrap resamples for the definitions (200, as in step 13c)")
    ap.add_argument("--B-screen", type=int, default=1000, help="bootstrap resamples for the screen (1000, as in step 13c)")
    args = ap.parse_args()
    cfg = load_config()
    dd, out, seed = cfg["derived_dir"], cfg["output_dir"], int(cfg["seed"])
    need = [dd / "matrix.parquet", dd / "features.parquet", dd / "outcome.parquet", dd / "mcmed" / "visits.parquet",
            dd / "mcmed" / "embed.parquet", dd / "mcmed" / "preds.parquet", out / "s08_best_params_resource.json",
            out / "s13c_discrimination.csv"]
    miss = [str(f) for f in need if not f.exists()]
    if miss:
        fail("missing files (run steps 07, 08 and 13a-13c first):\n  " + "\n  ".join(miss))

    mi, mc, te, va, pv, P, P0 = shared_model(cfg)

    # ---- labels ----------------------------------------------------------------------------------------------------
    o = pd.read_parquet(dd / "outcome.parquet", columns=["stay_id", "lab", "n_modalities", "iv_primary", "iv_fluid", "res_class_primary"])
    o = mi.loc[te, ["stay_id"]].merge(o, on="stay_id", how="left", validate="one_to_one")
    if o["lab"].isna().any():
        fail("some test-era stays have no row in outcome.parquet")
    li = o["lab"] + o["n_modalities"]
    cap = lambda x: x.clip(upper=2).astype(int).values  # noqa: E731
    if (cap(li + o["iv_primary"] + o["iv_fluid"]) != o["res_class_primary"].astype(int).values).any():
        fail("the components in outcome.parquet do not add up to the primary definition")
    Y = {M: {"main": o["res_class_primary"].astype(int).values, "lab_img_med": cap(li + o["iv_primary"]), "lab_img": cap(li)},
         S: {"main": mc["y_primary"].astype(int).values, "lab_img_med": mc["y_primary"].astype(int).values,
             "lab_img": mc["y_no_med"].astype(int).values}}
    G = {M: mi.loc[te, "subject_id"].values, S: mc["mrn"].values}
    E = {M: mi.loc[te, "esi_nurse"].astype(int).values, S: mc["esi_nurse"].astype(int).values}
    reproduce(cfg, mc, P, {db: Y[db]["main"] for db in Y})

    # ---- characteristics at levels 3-5 (same variables in both databases) ------------------------------------------------
    rows, rep = [], lambda k: "<11" if 0 < k < MIN_CELL else k
    for db, d in ((M, mi[te]), (S, mc)):
        q = d["age"].quantile([.25, .5, .75])
        rows += [{"database": db, "variable": "stays or visits", "count": len(d)},
                 {"database": db, "variable": "patients", "count": int(pd.unique(G[db]).size)},
                 {"database": db, "variable": "age, median [Q1-Q3]", "value": f"{q[.5]:.0f} [{q[.25]:.0f}-{q[.75]:.0f}]"}]
        for c in ("gender_male", "arrival_ems"):
            k = int(d[c].sum())
            rows.append({"database": db, "variable": c, "count": rep(k), "value": round(100 * k / len(d), 1) if k >= MIN_CELL else None})
        for g, k in d["race_group"].fillna("missing").value_counts().items():
            rows.append({"database": db, "variable": f"race: {g}", "count": rep(int(k)), "value": round(100 * k / len(d), 1) if k >= MIN_CELL else None})
        for e in (3, 4, 5):
            k = int((E[db] == e).sum())
            rows.append({"database": db, "variable": f"ESI {e}", "count": rep(k), "value": round(100 * k / len(d), 1) if k >= MIN_CELL else None})
    pd.DataFrame(rows).to_csv(out / "s15_characteristics.csv", index=False)
    log("\n" + pd.DataFrame(rows).to_string(index=False))

    # ---- resource use, discordance, discrimination -------------------------------------------------------------------
    fns = {k: v for k, v in score_fns("resource").items() if k in ("macro_auc_ovr", "auc_2plus")}
    rows, bs, est = [], {}, {}
    for db in (M, S):
        idx = list(cluster_index(G[db], np.random.default_rng(seed), args.B))
        low = E[db] >= 4
        for d, name in DEFS.items():
            y, r = Y[db][d], 5 - Y[db][d]
            u = low & (y == 2)
            row = {"database": db, "definition": name, "n": len(y), "n_esi4to5": int(low.sum()),
                   **{f"pct_{k}": round(100 * (y == j).mean(), 2) for j, k in enumerate(("0", "1", "2plus"))},
                   "concordant_pct": round(100 * (E[db] == r).mean(), 2), "three_class_undertriage_pct": round(100 * (E[db] > r).mean(), 2),
                   "overtriage_pct": round(100 * (E[db] < r).mean(), 2), "resource_undertriage_n": sup(int(u.sum()))}
            if u.sum() >= MIN_CELL:
                row.update(resource_undertriage_pct_of_esi3to5=round(100 * u.mean(), 2),
                           resource_undertriage_pct_of_esi4to5=round(100 * u.sum() / low.sum(), 2))
            for m, fn in fns.items():
                bs[db, d, m], est[db, d, m] = np.array([fn(y[i], P[db][i]) for i in idx]), fn(y, P[db])
                c = ci(bs[db, d, m])
                row.update({m: round(float(est[db, d, m]), 4), f"{m}_low": c["ci_low"], f"{m}_high": c["ci_high"]})
            rows.append(row)
        log(f"  {db}: definitions done")
    pd.DataFrame(rows).to_csv(out / "s15_definitions.csv", index=False)
    log("\n" + pd.DataFrame(rows).T.to_string(header=False))
    t = [{"definition": name, "metric": m, "mc_med_minus_mimic": round(float(est[S, d, m] - est[M, d, m]), 4),
          **ci(bs[S, d, m] - bs[M, d, m])} for d, name in DEFS.items() for m in fns]
    pd.DataFrame(t).to_csv(out / "s15_transport.csv", index=False)
    log("\n" + pd.DataFrame(t).to_string(index=False))

    # ---- screen in nurse ESI 4-5: training-only model and thresholds of step 13c, unchanged ------------------------------
    yv, v45, rows = mi.loc[va, "res_class_primary"].astype(int).values, mi.loc[va, "esi_nurse"].values >= 4, []
    for db in (M, S):
        low = E[db] >= 4
        p, g = P0[db][low, 2], G[db][low]
        for d, name in DEFS.items():
            y = (Y[db][d][low] == 2).astype(int)
            a = [roc_auc_score(y[i], p[i]) for i in cluster_index(g, np.random.default_rng(seed), args.B_screen)]
            for sp in (.8, .9, .95):
                pos = p >= np.quantile(pv[v45, 2][yv[v45] < 2], sp)
                tp, fp = int((pos & (y == 1)).sum()), int((pos & (y == 0)).sum())
                rows.append({"database": db, "definition": name, "n_esi4to5": len(y), "n_events": sup(int(y.sum())),
                             "auc": round(roc_auc_score(y, p), 4), **ci(a), "target_specificity": sp,
                             "sensitivity": round(tp / max(1, y.sum()), 4), "specificity": round(1 - fp / max(1, (y == 0).sum()), 4),
                             "ppv": round(tp / max(1, pos.sum()), 4), "flagged_pct": round(100 * pos.mean(), 2), "true_positives": sup(tp)})
    pd.DataFrame(rows).to_csv(out / "s15_screen.csv", index=False)
    log("\n" + pd.DataFrame(rows).drop(columns="n_events").to_string(index=False))

    # ---- calibration of the shared-predictor model by nurse level, MIMIC-IV-ED test era, main label ----------------------
    rows = []
    for c, cname in ((2, "2+ resources"), (0, "0 resources")):
        y, q = (Y[M]["main"] == c).astype(int), P[M][:, c]
        for k, m in (("3-5", E[M] >= 3), ("3", E[M] == 3), ("4 and 5", E[M] >= 4)):
            if min(y[m].sum(), (1 - y[m]).sum()) >= MIN_CELL:
                rows.append({"model": "shared-predictor, set E", "database": M, "class": cname, "nurse_esi": k, "n": int(m.sum()), **calib(y[m], q[m])})
    pd.DataFrame(rows).to_csv(out / "s15_calibration.csv", index=False)
    log("\n" + pd.DataFrame(rows).to_string(index=False))
    log("Done. Written: outputs/s15_*.csv and s15_checks.json (aggregate only)")


if __name__ == "__main__":
    main()

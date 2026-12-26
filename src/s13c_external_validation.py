"""Step 13c — External validation on MC-MED of models developed on MIMIC-IV-ED only.

Common-feature models are refitted on MIMIC-IV-ED with the protocol and tuned LightGBM parameters of step 08
(train era, early stopping on the validation era, refit on both). Nothing is fitted on MC-MED before the main
results. The same models are scored on the MIMIC-IV-ED test era, so the change on transport is like for like.

Sets: A base, B +bag of words, C +LLM labels, D +embeddings, E all, F all without the LLM labels.
Main metric: macro-AUROC, primary definition. Key contrasts: E-F (added value of the LLM labels) and C-B
(LLM labels against words), in each database, and the difference between databases (transportability).
Secondary: calibration as transported; after updating on a random 20% of MC-MED patients, tested on the other 80%;
undertriage screen in ESI 4-5 with the threshold fixed on the MIMIC validation era; other definitions; subgroups.

Row-level output (never share): data_dir/derived/mcmed/preds.parquet
Aggregate outputs (safe to share), outputs/s13c_*.csv
Usage:  caffeinate -i python src/s13c_external_validation.py [--B 1000]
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

from common import connect, fail, load_config, log
from s04_features import VITAL_LIMITS
from s05b_llm_cc import BODY, PROMPT_VERSION
from s07_matrix import load_chunks
from s08_models import run_model
from s09b_evaluate import MIN_CELL, calcurve, calib, cluster_index, fit_ab, logit, net_benefit, recal, score_fns, sup
from s13a_mcmed_build import DEFS, read_labels

VIT = list(VITAL_LIMITS)
BASE = ["age", *VIT, "map", "shock_index", "pulse_pressure", *[f"{c}_missing" for c in VIT], "gender_male", "arrival_ems"]
SETS = {"A_base": ["base"], "B_bow": ["base", "bow"], "C_llm": ["base", "llm"], "D_emb": ["base", "emb"],
        "E_full": ["base", "bow", "llm", "emb"], "F_no_llm": ["base", "bow", "emb"]}
PAIRS = [("E_full", "F_no_llm"), ("C_llm", "B_bow"), ("C_llm", "A_base"), ("B_bow", "A_base"), ("D_emb", "A_base"),
         ("C_llm", "D_emb"), ("E_full", "A_base")]


def llm_columns(lab, text):
    m = lab.set_index("cc_text").reindex(text).reset_index(drop=True)
    X = {f"llm_body_{b}": (m["body_system"] == b).astype("float32") for b in BODY}
    X["llm_time_critical"] = m["time_critical"].map({True: 1.0, False: 0.0}).astype("float32")
    X["llm_trauma"] = m["trauma"].map({True: 1.0, False: 0.0}).astype("float32")
    X["llm_likely_resources"] = m["likely_resources"].map({"0": 0.0, "1": 1.0, "2+": 2.0}).astype("float32")
    X["llm_esi_guess"] = pd.to_numeric(m["esi_guess"], errors="coerce").astype("float32")
    return pd.DataFrame(X)


def unit(e):
    M = np.vstack(e["emb"].values).astype("float32")
    return pd.DataFrame(M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9), index=e["cc_text"].values)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=1000)
    args = ap.parse_args()
    cfg = load_config()
    dd, out, md = cfg["derived_dir"], cfg["output_dir"], cfg["derived_dir"] / "mcmed"
    seed, nj = int(cfg["seed"]), int(cfg["duckdb"]["threads"])
    for f in (md / "visits.parquet", md / "embed.parquet", dd / "matrix.parquet", out / "s08_best_params_resource.json"):
        if not f.exists():
            fail(f"{f.name} not found. Run steps 13a and 13b (and 07-08) first.")
    tuned = json.loads((out / "s08_best_params_resource.json").read_text())["best_params"]

    # ---- MIMIC-IV-ED: common features ----------------------------------------------------------------------
    con = connect(cfg)
    mat = pd.read_parquet(dd / "matrix.parquet")
    llm = [c for c in mat.columns if c.startswith("llm_") and c not in ("llm_nn", "llm_sim")]
    f = con.execute(f"SELECT stay_id, arrival_transport, cc_text FROM '{(dd / 'features.parquet').as_posix()}'").df()
    mat = mat.merge(f, on="stay_id", how="left", validate="one_to_one")
    mat["arrival_ems"] = mat["arrival_transport"].fillna("").str.upper().str.contains("AMBUL|HELI").astype("float32")
    mat["cc_text"] = mat["cc_text"].fillna("")
    fit_txt = mat.loc[(mat["split"] == "train") & (mat["use_primary"] == 1), "cc_text"]        # as in step 07
    mi = mat[mat["in_esi3to5"] == 1].reset_index(drop=True)
    mc = pd.read_parquet(md / "visits.parquet")

    # text representations: fitted on the MIMIC training era, applied unchanged to MC-MED
    cv = CountVectorizer(binary=True, max_features=200, min_df=50, token_pattern=r"[a-z][a-z/]+", lowercase=True).fit(fit_txt)
    bow = [f"bow_{w}" for w in cv.get_feature_names_out()]
    e1 = load_chunks(dd / "cc_embed").drop_duplicates("cc_text")
    e1 = unit(e1[e1["cc_text"].isin(set(mat["cc_text"]))])
    e2 = unit(pd.read_parquet(md / "embed.parquet").drop_duplicates("cc_text"))
    pca = PCA(n_components=min(32, e1.shape[1]), random_state=seed).fit(e1.loc[pd.Index(fit_txt.unique()).intersection(e1.index)].values)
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

    Xm = assemble(mi, e1, mi[llm].astype("float32"))
    Xc = assemble(mc, e2, llm_columns(lab, mc["cc_text"])[llm])
    log(f"MIMIC-IV-ED {len(Xm):,} stays; MC-MED {len(Xc):,} visits; MC-MED visits without an LLM label: "
        f"{100 * Xc['llm_esi_guess'].isna().mean():.2f}%")
    G = {"base": BASE, "bow": bow, "llm": llm, "emb": emb}
    ym, yc = mi["res_class_primary"].astype(int).values, mc["y_primary"].values
    pr = (mi["use_primary"] == 1).values
    tr, va, te = ((mi["split"] == "train").values & pr, (mi["split"] == "valid").values & pr, (mi["split"] == "test").values)

    # ---- fit on MIMIC-IV-ED, score both test sets --------------------------------------------------------------
    P = {"MIMIC-IV-ED test era": {}, "MC-MED": {}}
    PV, P0 = {}, {}
    nt = int(te.sum())
    for model, sets in (("lgbm", list(SETS)), ("lr", ["A_base", "E_full"])):
        for s in sets:
            c, t0 = [x for g in SETS[s] for x in G[g]], time.time()
            Xt = np.vstack([Xm.loc[te, c].values, Xc[c].values])
            pv, pt, pt0, info, _ = run_model(model, "resource", Xm.loc[tr, c].values, ym[tr], Xm.loc[va, c].values, ym[va], Xt, tuned, seed, nj)
            P["MIMIC-IV-ED test era"][(model, s)], P["MC-MED"][(model, s)] = pt[:nt], pt[nt:]
            PV[(model, s)], P0[(model, s)] = pv, {"MIMIC-IV-ED test era": pt0[:nt], "MC-MED": pt0[nt:]}
            log(f"  {model:5s}{s:9s} {len(c):3d} features  ({time.time() - t0:.0f}s)")
    o = pd.DataFrame({"csn": mc["csn"]})
    for (m, s), p in P["MC-MED"].items():
        o[[f"{m}_{s}_p{j}" for j in range(3)]] = p
    o.to_parquet(md / "preds.parquet", index=False)

    # ---- discrimination, contrasts, transport ----------------------------------------------------------------------
    D = {"MIMIC-IV-ED test era": (ym[te], mi.loc[te, "subject_id"].values, mi.loc[te, "esi_nurse"].values),
         "MC-MED": (yc, mc["mrn"].values, mc["esi_nurse"].values)}
    fns = score_fns("resource")
    pt_, bs = {}, {}
    for db, (y, g, _) in D.items():
        for k, p in P[db].items():
            pt_[db, k] = {m: fn(y, p) for m, fn in fns.items()}
            bs[db, k] = {m: np.empty(args.B) for m in fns}
        t0 = time.time()
        for b, i in enumerate(cluster_index(g, np.random.default_rng(seed), args.B)):
            for k, p in P[db].items():
                for m, fn in fns.items():
                    bs[db, k][m][b] = fn(y[i], p[i])
            if b == 9:
                log(f"  bootstrap {db}: about {(time.time() - t0) / 10 * args.B / 60:.0f} min")
    ci = lambda x: {"ci_low": round(float(np.quantile(x, .025)), 4), "ci_high": round(float(np.quantile(x, .975)), 4)}  # noqa: E731
    r = [{"database": db, "model": k[0], "feature_set": k[1], "metric": m, "n": len(D[db][0]),
          "estimate": round(pt_[db, k][m], 4), **ci(bs[db, k][m])} for db in D for k in P[db] for m in fns]
    disc = pd.DataFrame(r)
    disc.to_csv(out / "s13c_discrimination.csv", index=False)
    log("\n" + disc[disc["metric"] == "macro_auc_ovr"].to_string(index=False))
    r, (d0, d1) = [], tuple(D)
    for a, b in PAIRS:
        a, b = ("lgbm", a), ("lgbm", b)
        for m in fns:
            e_ = {db: pt_[db, a][m] - pt_[db, b][m] for db in D}
            x_ = {db: bs[db, a][m] - bs[db, b][m] for db in D}
            r += [{"contrast": f"{a[1]} - {b[1]}", "metric": m, "where": db, "difference": round(e_[db], 4), **ci(x_[db])} for db in D]
            r.append({"contrast": f"{a[1]} - {b[1]}", "metric": m, "where": "MC-MED minus MIMIC-IV-ED",
                      "difference": round(e_[d1] - e_[d0], 4), **ci(x_[d1] - x_[d0])})
    pd.DataFrame(r).to_csv(out / "s13c_contrasts.csv", index=False)
    log("\n" + pd.DataFrame(r).query("metric == 'macro_auc_ovr'").to_string(index=False))
    r = [{"feature_set": s, "metric": m, "change_on_transport": round(pt_[d1, ("lgbm", s)][m] - pt_[d0, ("lgbm", s)][m], 4),
          **ci(bs[d1, ("lgbm", s)][m] - bs[d0, ("lgbm", s)][m])} for s in SETS for m in fns]
    pd.DataFrame(r).to_csv(out / "s13c_transport.csv", index=False)

    # ---- calibration: as transported, then after a local update -------------------------------------------------------
    pats = pd.unique(mc["mrn"])
    upd = np.isin(mc["mrn"].values, np.random.default_rng(seed).permutation(pats)[: int(.2 * len(pats))])
    r, cur, dca = [], [], []
    for s in ("A_base", "B_bow", "C_llm", "D_emb", "E_full", "F_no_llm"):
        p_ = P["MC-MED"][("lgbm", s)]
        for c, nm in ((2, "2+ resources"), (0, "0 resources")):
            r.append({"feature_set": s, "class": nm, "stage": "MIMIC-IV-ED test era", "n": nt,
                      **calib((ym[te] == c).astype(int), P[d0][("lgbm", s)][:, c])})
            y, p = (yc == c).astype(int), p_[:, c]
            r.append({"feature_set": s, "class": nm, "stage": "MC-MED, as transported", "n": len(y), **calib(y, p)})
            r.append({"feature_set": s, "class": nm, "stage": "MC-MED 80%, before update", "n": int((~upd).sum()), **calib(y[~upd], p[~upd])})
            a1, _ = fit_ab(logit(p[upd]), y[upd], fix_slope=1.0)
            a2, b2 = fit_ab(logit(p[upd]), y[upd])
            for st, (a, b) in (("intercept updated", (a1, 1.0)), ("intercept and slope updated", (a2, b2))):
                q = recal(p[~upd], a, b)
                r.append({"feature_set": s, "class": nm, "stage": f"MC-MED 80%, {st}", "n": int((~upd).sum()),
                          "update_a": round(a, 4), "update_b": round(b, 4), **calib(y[~upd], q)})
                if s == "E_full":
                    cur += [{"class": nm, **z} for z in calcurve(y[~upd], q, st)]
            if s == "E_full":
                cur += [{"class": nm, **z} for z in calcurve(y, p, "as transported")]
                if c == 2:
                    dca += net_benefit(y, p, [.1, .2, .3, .4, .5, .6, .7, .8, .9])
    pd.DataFrame(r).to_csv(out / "s13c_calibration.csv", index=False)
    pd.DataFrame(cur).to_csv(out / "s13c_calcurve.csv", index=False)
    pd.DataFrame(dca).to_csv(out / "s13c_dca_2plus.csv", index=False)

    # ---- undertriage screen in nurse ESI 4-5 (threshold from the MIMIC validation era, train-only model throughout) ------
    r = []
    v45 = mi.loc[va, "esi_nurse"].values >= 4
    for s in ("A_base", "B_bow", "C_llm", "E_full", "F_no_llm"):
        k = ("lgbm", s)
        for db, (y, g, esi) in D.items():
            m45 = esi >= 4
            yu, p = (y[m45] == 2).astype(int), P0[k][db][m45, 2]
            a = [roc_auc_score(yu[i], p[i]) for i in cluster_index(g[m45], np.random.default_rng(seed), args.B)]
            for sp in (.8, .9, .95):
                t = np.quantile(PV[k][v45, 2][ym[va][v45] < 2], sp)
                pos = p >= t
                tp, fp = int((pos & (yu == 1)).sum()), int((pos & (yu == 0)).sum())
                r.append({"feature_set": s, "database": db, "n_esi4to5": len(yu), "n_events": int(yu.sum()),
                          "auc": round(roc_auc_score(yu, p), 4), **ci(a), "target_specificity": sp,
                          "sensitivity": round(tp / max(1, yu.sum()), 4), "specificity": round(1 - fp / max(1, (yu == 0).sum()), 4),
                          "ppv": round(tp / max(1, pos.sum()), 4), "flagged_pct": round(100 * pos.mean(), 2), "true_positives": sup(tp)})
    pd.DataFrame(r).to_csv(out / "s13c_undertriage_screen.csv", index=False)

    # ---- other resource definitions, and subgroups (E_full) --------------------------------------------------------------
    p = P["MC-MED"][("lgbm", "E_full")]
    idx = list(cluster_index(mc["mrn"].values, np.random.default_rng(seed), min(200, args.B)))
    r = []
    for d in DEFS:
        y = mc[f"y_{d}"].values
        for m in ("macro_auc_ovr", "auc_2plus"):
            r.append({"definition": d, "metric": m, "estimate": round(fns[m](y, p), 4), **ci([fns[m](y[i], p[i]) for i in idx]),
                      "obs_2plus_pct": round(100 * (y == 2).mean(), 2), "mean_pred_2plus_pct": round(100 * p[:, 2].mean(), 2)})
    pd.DataFrame(r).to_csv(out / "s13c_definitions.csv", index=False)
    age = pd.cut(mc["age"], [17, 39, 64, 79, 200], labels=["18-39", "40-64", "65-79", "80+"]).astype(str)
    r = []
    for nm, col in (("sex", mc["gender_male"].map({1: "Male", 0: "Female or other"})), ("age", age), ("race_ethnicity", mc["race_group"]),
                    ("arrival", mc["arrival_ems"].map({1: "Ambulance", 0: "Other"})), ("nurse_esi", mc["esi_nurse"].astype(int).astype(str))):
        for g in sorted(col.unique()):
            m = (col == g).values
            y, q = (yc[m] == 2).astype(int), p[m, 2]
            low, u = mc["esi_nurse"].values[m] >= 4, (mc["esi_nurse"].values[m] >= 4) & (yc[m] == 2)
            row = {"variable": nm, "group": g, "n": sup(int(m.sum())), "resource_undertriage_n": sup(int(u.sum()))}
            if u.sum() >= MIN_CELL:
                row.update(undertriage_pct_of_group=round(100 * u.mean(), 2), undertriage_pct_of_esi4to5=round(100 * u.sum() / low.sum(), 2))
            if min(y.sum(), len(y) - y.sum()) >= 50:
                b = [roc_auc_score(y[i], q[i]) for i in cluster_index(mc["mrn"].values[m], np.random.default_rng(seed), min(200, args.B))]
                row.update(auc_2plus=round(roc_auc_score(y, q), 4), **ci(b), **{k: x for k, x in calib(y, q).items() if k in ("citl", "slope")})
            r.append(row)
    pd.DataFrame(r).to_csv(out / "s13c_subgroups.csv", index=False)
    log("Done. Written: outputs/s13c_*.csv (aggregate only)")


if __name__ == "__main__":
    main()

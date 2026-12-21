"""Step 10 — SHAP explanations and subgroup (fairness) tables. Aggregate outputs only.

SHAP (LightGBM TreeSHAP via pred_contrib) on a random sample of test stays:
    s10_shap_importance_<task>.csv   mean |SHAP| per feature (per class for the resource task)
    s10_shap_groups_<task>.csv       mean |SHAP| summed by feature group (base / bow / llm / emb)
    s10_shap_dependence_<task>.csv   binned dependence (feature bin -> mean SHAP), bins with n < 11 dropped
    figures/s10_shap_bar_<task>.png  top-20 bar chart
Subgroups (resource task, main model, test set):
    s10_subgroups_resource.csv       by sex, race group and age band: AUC(2+) with patient-clustered CI,
                                     observed/expected ratio, Brier; in nurse ESI 4-5: nurse undertriage
                                     rate and model sensitivity at the validation 90%-specificity threshold
Usage:  python src/s10_shap_subgroups.py [--task resource] [--n-shap 20000]
"""
from __future__ import annotations

import argparse
import json

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from common import fail, load_config, log

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MIN_CELL = 11


def cluster_boot_auc(y, p, groups, rng, B):
    codes, uniq = pd.factorize(groups)
    order = np.argsort(codes, kind="stable")
    bounds = np.r_[0, np.cumsum(np.bincount(codes))]
    out = []
    for _ in range(B):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([order[bounds[c]:bounds[c + 1]] for c in pick])
        if 0 < y[idx].sum() < len(idx):
            out.append(roc_auc_score(y[idx], p[idx]))
    return (np.percentile(out, 2.5), np.percentile(out, 97.5)) if out else (np.nan, np.nan)


def shap_part(task, dd, out, mtx, groups, fset, n_shap, rng):
    mfile = dd / "models" / f"{task}_lgbm_{fset}.txt"
    if not mfile.exists():
        log(f"  no model file {mfile.name}; skipping SHAP for {task}")
        return
    booster = lgb.Booster(model_file=str(mfile))
    cols = [c for g in groups["feature_sets"][fset] for c in groups["feature_groups"][g]]
    if booster.feature_name() and len(booster.feature_name()) != len(cols):
        fail("Model features do not match feature_groups.json; rerun step 08.")
    te = mtx[(mtx["split"] == "test") & (mtx["in_esi3to5"] == 1)]
    te = te.sample(min(n_shap, len(te)), random_state=int(rng.integers(1e9)))
    X = te[cols].to_numpy(dtype="float32")
    contrib = booster.predict(X, pred_contrib=True)
    k = len(cols) + 1
    n_cls = contrib.shape[1] // k
    labels = ["class0", "class1", "class2plus"] if n_cls == 3 else ["critical"]
    S = {lab: contrib[:, i * k:(i + 1) * k - 1] for i, lab in enumerate(labels)}
    imp = pd.DataFrame({"feature": cols})
    fg = {c: g for g, cs in groups["feature_groups"].items() for c in cs}
    imp["group"] = imp["feature"].map(fg)
    for lab, s in S.items():
        imp[f"mean_abs_shap_{lab}"] = np.abs(s).mean(0)
    key = "mean_abs_shap_class2plus" if n_cls == 3 else "mean_abs_shap_critical"
    imp = imp.sort_values(key, ascending=False)
    imp.to_csv(out / f"s10_shap_importance_{task}.csv", index=False)
    grp = imp.groupby("group")[[c for c in imp.columns if c.startswith("mean_abs")]].sum().reset_index()
    for c in grp.columns[1:]:
        grp[c.replace("mean_abs_shap", "share_pct")] = (100 * grp[c] / grp[c].sum()).round(2)
    grp.to_csv(out / f"s10_shap_groups_{task}.csv", index=False)
    # binned dependence for the top 10 features
    rows = []
    s_main = S["class2plus" if n_cls == 3 else "critical"]
    for f in imp["feature"].head(10):
        j = cols.index(f)
        x = X[:, j]
        ok = ~np.isnan(x)
        if ok.sum() < MIN_CELL:
            continue
        u = np.unique(x[ok])
        bins = pd.Series(x).where(ok) if len(u) <= 10 else pd.qcut(pd.Series(x).where(ok), 10, duplicates="drop")
        df = pd.DataFrame({"bin": bins.astype(str), "x": x, "shap": s_main[:, j]})
        df.loc[~ok, "bin"] = "missing"
        for b, d in df.groupby("bin"):
            if len(d) >= MIN_CELL:
                rows.append({"feature": f, "bin": b, "n": len(d), "x_mean": float(np.nanmean(d["x"]))
                             if d["x"].notna().any() else np.nan, "mean_shap": float(d["shap"].mean())})
    pd.DataFrame(rows).to_csv(out / f"s10_shap_dependence_{task}.csv", index=False)
    top = imp.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(top["feature"], top[key], color="#4C72B0")
    ax.set_xlabel("Mean |SHAP| (" + ("2+ resources" if n_cls == 3 else "critical outcome") + ")")
    ax.set_title(f"LightGBM {fset}: top 20 features")
    fig.tight_layout()
    (out / "figures").mkdir(exist_ok=True)
    fig.savefig(out / "figures" / f"s10_shap_bar_{task}.png", dpi=200)
    plt.close(fig)
    log(f"  SHAP {task}: {len(te):,} test stays; top feature {imp['feature'].iloc[0]}")


def subgroup_part(dd, out, mtx, fset, rng, B):
    pf = dd / "preds" / f"resource_lgbm_{fset}.parquet"
    if not pf.exists():
        log("  no resource predictions; skipping subgroups")
        return
    pr = pd.read_parquet(pf)
    va = pr[pr["split"] == "valid"].merge(mtx[["stay_id", "esi_nurse"]], on="stay_id")
    m45 = va["esi_nurse"] >= 4
    thr = np.quantile(va.loc[m45 & (va["y"] != 2), "p2"], 0.90)
    te = pr[pr["split"] == "test"].merge(
        mtx[["stay_id", "subject_id", "esi_nurse", "gender_male", "race_group", "age"]], on="stay_id")
    te["age_band"] = pd.cut(te["age"], [17, 44, 64, 79, 200], labels=["18-44", "45-64", "65-79", "80+"]).astype(str)
    te["sex"] = np.where(te["gender_male"] == 1, "male", np.where(te["gender_male"] == 0, "female", "unknown"))
    esi_res = np.array([5, 4, 3])[te["y"].astype(int)]
    te["nurse_under"] = (te["esi_nurse"].to_numpy() > esi_res).astype(int)
    te["nurse_agree"] = (te["esi_nurse"].to_numpy() == esi_res).astype(int)
    rows = []
    for var in ("sex", "race_group", "age_band"):
        for lev, s in te.groupby(var):
            y2, p2 = (s["y"] == 2).astype(int).to_numpy(), s["p2"].to_numpy()
            r = {"variable": var, "level": lev, "n_stays": len(s) if len(s) >= MIN_CELL else "<11"}
            if len(s) < MIN_CELL:
                rows.append(r)
                continue
            ev, ne = int(y2.sum()), int(len(y2) - y2.sum())
            r.update({"prev_2plus_pct": round(100 * y2.mean(), 2),
                      "nurse_agreement_pct": round(100 * s["nurse_agree"].mean(), 2),
                      "nurse_undertriage_pct": round(100 * s["nurse_under"].mean(), 2)})
            if ev >= MIN_CELL and ne >= MIN_CELL:
                lo, hi = cluster_boot_auc(y2, p2, s["subject_id"].to_numpy(), rng, B)
                r.update({"auc_2plus": round(roc_auc_score(y2, p2), 4), "auc_ci_low": round(lo, 4),
                          "auc_ci_high": round(hi, 4), "obs_exp_ratio": round(y2.mean() / p2.mean(), 3),
                          "brier_2plus": round(brier_score_loss(y2, p2), 4)})
            s45 = s[s["esi_nurse"] >= 4]
            u = (s45["y"] == 2).astype(int).to_numpy()
            r["esi45_n"] = len(s45) if len(s45) >= MIN_CELL else "<11"
            if u.sum() >= MIN_CELL:
                tp = int(((s45["p2"].to_numpy() >= thr) & (u == 1)).sum())
                r.update({"esi45_undertriage_events": int(u.sum()),
                          "model_sensitivity_at_spec90": round(tp / u.sum(), 3)})
            else:
                r["esi45_undertriage_events"] = "<11"
            r["underpowered_flag"] = int(ev < 100)
            rows.append(r)
    pd.DataFrame(rows).to_csv(out / "s10_subgroups_resource.csv", index=False)
    log(f"  subgroups written (threshold for 90% specificity on validation: {thr:.4f})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="both", choices=["resource", "critical", "both"])
    ap.add_argument("--fset", default="E_full")
    ap.add_argument("--n-shap", type=int, default=20000)
    ap.add_argument("--B", type=int, default=200)
    args = ap.parse_args()
    cfg = load_config()
    dd, out = cfg["derived_dir"], cfg["output_dir"]
    rng = np.random.default_rng(int(cfg["seed"]))
    groups = json.loads((dd / "feature_groups.json").read_text())
    mtx = pd.read_parquet(dd / "matrix.parquet")
    for t in (["resource", "critical"] if args.task == "both" else [args.task]):
        shap_part(t, dd, out, mtx, groups, args.fset, args.n_shap, rng)
    if args.task in ("resource", "both"):
        subgroup_part(dd, out, mtx, args.fset, rng, args.B)
    log("Written: s10_shap_*.csv, figures/s10_shap_bar_*.png, s10_subgroups_resource.csv")


if __name__ == "__main__":
    main()

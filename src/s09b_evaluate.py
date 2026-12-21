"""Step 09b — Evaluate test predictions (aggregate only, counts < 11 suppressed).

For every prediction file of one task (and optional suffix) written by step 08:
  * discrimination with patient-clustered bootstrap 95% CI (test refit, and test from the train-only model)
  * paired bootstrap differences between feature sets / models
  * calibration (calibration-in-the-large, slope) before and after logistic recalibration
    (intercept + slope fitted on validation predictions of the train-only model)
  * calibration curve bins and decision curve (net benefit) for the main model
Resource task only:
  * model-implied ESI (2+ -> 3, 1 -> 4, 0 -> 5; argmax and distribution-matched cut points)
    vs nurse ESI, both judged against the resource-implied ESI; exact McNemar test
  * detection of resource undertriage (nurse ESI 4-5 with 2+ resources) at fixed specificity
  * does the predicted 2+ probability also rank the critical outcome? (external meaning of the label)
Usage:  python src/s09b_evaluate.py --task resource [--suffix allstays] [--B 200]
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from common import fail, load_config, log

MIN_CELL = 11
EPS = 1e-6


# ------------------------------------------------------------------ helpers
def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def fit_ab(x, y, fix_slope=None):
    """Logistic fit y ~ a + b*x. With fix_slope, only the intercept is fitted (offset model)."""
    if fix_slope is None:
        from sklearn.linear_model import LogisticRegression
        m = LogisticRegression(C=1e6, max_iter=1000).fit(x.reshape(-1, 1), y)
        return float(m.intercept_[0]), float(m.coef_[0, 0])
    a = 0.0
    for _ in range(100):
        p = 1 / (1 + np.exp(-np.clip(a + fix_slope * x, -35, 35)))
        step = float(np.clip(np.sum(y - p) / (np.sum(p * (1 - p)) + 1e-12), -2, 2))
        a += step
        if abs(step) < 1e-9:
            break
    return float(a), float(fix_slope)


def calib(y, p):
    x = logit(p)
    citl, _ = fit_ab(x, y, fix_slope=1.0)
    _, slope = fit_ab(x, y)
    return {"citl": round(citl, 4), "slope": round(slope, 4), "mean_pred": round(float(p.mean()), 4),
            "obs_rate": round(float(y.mean()), 4), "brier": round(brier_score_loss(y, p), 5)}


def sup(k):
    return k if k >= MIN_CELL or k == 0 else "<11"


def recal(p, a, b):
    return 1 / (1 + np.exp(-np.clip(a + b * logit(p), -35, 35)))


def cluster_index(groups: np.ndarray, rng, B):
    """Yield index arrays of patient-clustered bootstrap samples."""
    codes, uniq = pd.factorize(groups)
    order = np.argsort(codes, kind="stable")
    bounds = np.r_[0, np.cumsum(np.bincount(codes))]
    for _ in range(B):
        pick = rng.integers(0, len(uniq), len(uniq))
        yield np.concatenate([order[bounds[c]:bounds[c + 1]] for c in pick])


def score_fns(task):
    if task == "resource":
        return {"macro_auc_ovr": lambda y, P: roc_auc_score(y, P, multi_class="ovr", average="macro",
                                                              labels=[0, 1, 2]),
                "auc_2plus": lambda y, P: roc_auc_score((y == 2).astype(int), P[:, 2]),
                "auc_0": lambda y, P: roc_auc_score((y == 0).astype(int), P[:, 0]),
                "logloss": lambda y, P: log_loss(y, P, labels=[0, 1, 2])}
    return {"auc": lambda y, p: roc_auc_score(y, p), "auprc": lambda y, p: average_precision_score(y, p),
            "brier": lambda y, p: brier_score_loss(y, p), "logloss": lambda y, p: log_loss(y, p)}


def get_p(df, task):
    if task == "resource":
        return df[["p0", "p1", "p2"]].to_numpy()
    return df["p1"].to_numpy()


def net_benefit(y, p, thresholds):
    n, rows = len(y), []
    prev = y.mean()
    for t in thresholds:
        pos = p >= t
        tp, fp = np.sum(pos & (y == 1)), np.sum(pos & (y == 0))
        w = t / (1 - t)
        rows.append({"threshold": t, "nb_model": tp / n - fp / n * w, "nb_treat_all": prev - (1 - prev) * w,
                     "nb_treat_none": 0.0, "flagged_pct": 100 * pos.mean()})
    return rows


def calcurve(y, p, label, nbins=10):
    q = pd.qcut(p, nbins, labels=False, duplicates="drop")
    rows = []
    for b in np.unique(q):
        m = q == b
        if m.sum() < MIN_CELL:
            continue
        rows.append({"curve": label, "bin": int(b), "n": int(m.sum()), "mean_pred": float(p[m].mean()),
                     "obs_rate": float(y[m].mean()) if y[m].sum() >= MIN_CELL or y[m].sum() == 0 else np.nan})
    return rows


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["resource", "critical"], required=True)
    ap.add_argument("--suffix", default="")
    ap.add_argument("--B", type=int, default=200)
    ap.add_argument("--main-model", default="lgbm")
    ap.add_argument("--main-set", default="E_full")
    args = ap.parse_args()
    cfg = load_config()
    dd, out = cfg["derived_dir"], cfg["output_dir"]
    rng = np.random.default_rng(int(cfg["seed"]))
    sfx = f"_{args.suffix}" if args.suffix else ""
    sets = json.loads((dd / "feature_groups.json").read_text())["feature_sets"].keys()
    files = []
    for f in sorted(glob.glob(str(dd / "preds" / f"{args.task}_*.parquet"))):
        stem = os.path.basename(f)[: -len(".parquet")]
        if sfx and not stem.endswith(sfx):
            continue
        core = stem[: -len(sfx)] if sfx else stem
        parts = core.split("_", 2)
        if len(parts) == 3 and parts[2] in sets:
            files.append(f)
    if not files:
        fail("No prediction files found. Run step 08 first.")
    meta = pd.read_parquet(dd / "matrix.parquet", columns=["stay_id", "subject_id", "esi_nurse", "crit_24h",
                                                             "res_class_primary"])
    preds = {}
    for f in files:
        name = os.path.basename(f).replace(".parquet", "")
        if sfx:
            name = name[: -len(sfx)]
        _, model, fset = name.split("_", 2)
        preds[(model, fset)] = pd.read_parquet(f).merge(meta, on="stay_id", how="left")
    log(f"{len(preds)} prediction files: " + ", ".join(f"{m}/{s}" for m, s in preds))
    fns = score_fns(args.task)

    # ---- bootstrap: same resamples for all models -> paired differences ----------------------
    any_df = next(iter(preds.values()))
    test_ids = any_df.loc[any_df["split"] == "test", ["stay_id", "subject_id"]].reset_index(drop=True)
    boot_idx = list(cluster_index(test_ids["subject_id"].to_numpy(), rng, args.B))
    rows, boot_store, est_store = [], {}, {}
    for (model, fset), df in preds.items():
        for split in ("test", "test_trainonly"):
            s = df[df["split"] == split].set_index("stay_id").loc[test_ids["stay_id"]]
            y, P = s["y"].to_numpy().astype(int), get_p(s, args.task)
            for k, f in fns.items():
                est = f(y, P)
                bs = []
                for idx in boot_idx:
                    try:
                        bs.append(f(y[idx], P[idx]))
                    except ValueError:
                        pass
                bs = np.array(bs)
                boot_store[(model, fset, split, k)] = bs
                est_store[(model, fset, split, k)] = est
                rows.append({"model": model, "feature_set": fset, "split": split, "metric": k,
                             "estimate": round(est, 4), "ci_low": round(np.percentile(bs, 2.5), 4),
                             "ci_high": round(np.percentile(bs, 97.5), 4), "n": len(y),
                             "n_events": int((y == (2 if args.task == "resource" else 1)).sum())})
    pd.DataFrame(rows).to_csv(out / f"s09b_metrics_ci_{args.task}{sfx}.csv", index=False)

    # ---- paired differences -------------------------------------------------------------------
    key = "auc_2plus" if args.task == "resource" else "auc"
    comps = []
    for (model, fset) in preds:
        if fset != "A_structured" and (model, "A_structured") in preds:
            comps.append(((model, fset), (model, "A_structured")))
    for a, b in [(("lgbm", "C_plus_llm"), ("lgbm", "B_plus_bow")), (("lgbm", "E_full"), ("lgbm", "D_plus_embedding")),
                 (("lgbm", "E_full"), ("lr", "E_full")), (("lgbm", "E_full"), ("xgb", "E_full"))]:
        if a in preds and b in preds:
            comps.append((a, b))
    rows = []
    for a, b in comps:
        for k in (key, "logloss"):
            d = boot_store[(*a, "test", k)] - boot_store[(*b, "test", k)]
            est = est_store[(*a, "test", k)] - est_store[(*b, "test", k)]
            rows.append({"a": "/".join(a), "b": "/".join(b), "metric": k, "difference": round(est, 4),
                         "ci_low": round(np.percentile(d, 2.5), 4), "ci_high": round(np.percentile(d, 97.5), 4),
                         "p_two_sided": round(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())), 4)})
    pd.DataFrame(rows).to_csv(out / f"s09b_delta_{args.task}{sfx}.csv", index=False)

    # ---- calibration and recalibration --------------------------------------------------------
    rows, curves, dca = [], [], []
    classes = [0, 1, 2] if args.task == "resource" else [1]
    for (model, fset), df in preds.items():
        va, te, te0 = (df[df["split"] == s] for s in ("valid", "test", "test_trainonly"))
        for c in classes:
            col = f"p{c}"
            yv, yt = (va["y"] == c).astype(int).to_numpy(), (te["y"] == c).astype(int).to_numpy()
            a, b = fit_ab(logit(va[col].to_numpy()), yv)
            for split, s in (("test", te), ("test_trainonly", te0)):
                p = s[col].to_numpy()
                rows.append({"model": model, "feature_set": fset, "split": split, "class": c, "stage": "original",
                             **calib(yt, p)})
                rows.append({"model": model, "feature_set": fset, "split": split, "class": c,
                             "stage": "recalibrated_on_valid", "recal_a": round(a, 4), "recal_b": round(b, 4),
                             **calib(yt, recal(p, a, b))})
            if (model, fset) == (args.main_model, args.main_set):
                p = te[col].to_numpy()
                curves += calcurve(yt, p, f"class{c}_original")
                curves += calcurve(yt, recal(p, a, b), f"class{c}_recalibrated")
    pd.DataFrame(rows).to_csv(out / f"s09b_calibration_{args.task}{sfx}.csv", index=False)
    pd.DataFrame(curves).to_csv(out / f"s09b_calcurve_{args.task}{sfx}.csv", index=False)

    main = preds.get((args.main_model, args.main_set))
    if main is None:
        log(f"Main model {args.main_model}/{args.main_set} not found; skipping DCA and triage analyses.")
        return
    te, va = main[main["split"] == "test"], main[main["split"] == "valid"]
    thr = [0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]

    if args.task == "critical":
        y, p = te["y"].to_numpy(), te["p1"].to_numpy()
        dca += [{"population": "esi3to5", "outcome": "crit_24h", **r} for r in net_benefit(y, p, thr)]
        rows = []
        yv, pv = va["y"].to_numpy(), va["p1"].to_numpy()
        for spec in (0.80, 0.90, 0.95):
            t = np.quantile(pv[yv == 0], spec)
            pos = p >= t
            tp, fp = int((pos & (y == 1)).sum()), int((pos & (y == 0)).sum())
            rows.append({"target_specificity_on_valid": spec, "threshold": round(float(t), 5),
                         "test_sensitivity": round(tp / max(1, y.sum()), 4),
                         "test_specificity": round(1 - fp / max(1, (y == 0).sum()), 4),
                         "test_ppv": round(tp / max(1, pos.sum()), 4), "flagged_pct": round(100 * pos.mean(), 2)})
        pd.DataFrame(rows).to_csv(out / f"s09b_operating_points_critical{sfx}.csv", index=False)
        pd.DataFrame(dca).to_csv(out / f"s09b_dca_{args.task}{sfx}.csv", index=False)
        log(f"Written: s09b_*_{args.task}{sfx}.csv")
        return

    # ---------------- resource task: triage comparison -------------------------------------------
    P = te[["p0", "p1", "p2"]].to_numpy()
    y = te["y"].to_numpy().astype(int)
    esi_res = np.array([5, 4, 3])[y]
    nurse = te["esi_nurse"].to_numpy().astype(int)
    # distribution-matched cut points on expected resources (fitted on validation)
    ev_v = va["p1"].to_numpy() + 2 * va["p2"].to_numpy()
    yv = va["y"].to_numpy().astype(int)
    q0, q1 = np.mean(yv == 0), np.mean(yv <= 1)
    c0, c1 = np.quantile(ev_v, q0), np.quantile(ev_v, q1)
    ev = P[:, 1] + 2 * P[:, 2]
    cls_matched = np.where(ev <= c0, 0, np.where(ev <= c1, 1, 2))
    rows, xt = [], []
    for name, cls in (("argmax", P.argmax(1)), ("matched_cutpoints", cls_matched)):
        mesi = np.array([5, 4, 3])[cls]
        for who, e in (("nurse", nurse), ("model_" + name, mesi)):
            rows.append({"rater": who, "agreement_pct": round(100 * np.mean(e == esi_res), 2),
                         "undertriage_pct": round(100 * np.mean(e > esi_res), 2),
                         "overtriage_pct_upper_bound": round(100 * np.mean(e < esi_res), 2),
                         "n": len(e)})
        nc, mc = nurse == esi_res, mesi == esi_res
        b, c = int((nc & ~mc).sum()), int((~nc & mc).sum())
        rows.append({"rater": f"mcnemar_nurse_vs_model_{name}", "discordant_nurse_right": sup(b),
                     "discordant_model_right": sup(c), "p_exact": binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0})
        nu, mu = nurse > esi_res, mesi > esi_res
        b, c = int((~nu & mu).sum()), int((nu & ~mu).sum())
        rows.append({"rater": f"mcnemar_undertriage_nurse_vs_model_{name}", "only_model_undertriages": sup(b),
                     "only_nurse_undertriages": sup(c),
                     "p_exact": binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0})
        ct = pd.crosstab(nurse, mesi).stack().reset_index()
        ct.columns = ["nurse_esi", "model_esi", "n"]
        ct["n"] = ct["n"].where(ct["n"] >= MIN_CELL, np.nan)
        ct["rule"] = name
        xt.append(ct)
    pd.DataFrame(rows).to_csv(out / f"s09b_triage_compare{sfx}.csv", index=False)
    pd.concat(xt).to_csv(out / f"s09b_nurse_vs_model_esi{sfx}.csv", index=False)

    # ---------------- resource undertriage detection among nurse ESI 4-5 ------------------------
    rows = []
    m45t, m45v = nurse >= 4, va["esi_nurse"].to_numpy() >= 4
    yu, pu = (y[m45t] == 2).astype(int), P[m45t, 2]
    yuv, puv = (yv[m45v] == 2).astype(int), va["p2"].to_numpy()[m45v]
    sub = te.loc[m45t, ["subject_id"]].to_numpy().ravel()
    aucs = [roc_auc_score(yu[i], pu[i]) for i in cluster_index(sub, rng, args.B)]
    rows.append({"metric": "auc_undertriage_in_nurse_esi4to5", "estimate": round(roc_auc_score(yu, pu), 4),
                 "ci_low": round(np.percentile(aucs, 2.5), 4), "ci_high": round(np.percentile(aucs, 97.5), 4),
                 "n": int(len(yu)), "n_events": int(yu.sum())})
    rows.append({"metric": "auprc_undertriage_in_nurse_esi4to5",
                 "estimate": round(average_precision_score(yu, pu), 4), "n": int(len(yu)),
                 "n_events": int(yu.sum()), "prevalence": round(float(yu.mean()), 4)})
    for spec in (0.80, 0.90, 0.95):
        t = np.quantile(puv[yuv == 0], spec)
        pos = pu >= t
        tp, fp = int((pos & (yu == 1)).sum()), int((pos & (yu == 0)).sum())
        rows.append({"metric": f"operating_point_spec{int(spec * 100)}_on_valid", "threshold": round(float(t), 4),
                     "sensitivity": round(tp / max(1, yu.sum()), 4),
                     "specificity": round(1 - fp / max(1, (yu == 0).sum()), 4),
                     "ppv": round(tp / max(1, pos.sum()), 4), "flagged_pct": round(100 * pos.mean(), 2),
                     "true_positives": tp if tp >= MIN_CELL else "<11"})
    dca += [{"population": "nurse_esi4to5", "outcome": "resource_undertriage", **r} for r in net_benefit(yu, pu, thr)]
    # external meaning: does p(2+) rank the critical outcome among ESI 3-5?
    crit = te["crit_24h"].to_numpy().astype(int)
    if 0 < crit.sum() < len(crit):
        rows.append({"metric": "auc_p2plus_for_crit24h_in_esi3to5", "estimate": round(roc_auc_score(crit, P[:, 2]), 4),
                     "n": len(crit), "n_events": int(crit.sum())})
        rows.append({"metric": "auc_nurse_esi_reversed_for_crit24h_in_esi3to5",
                     "estimate": round(roc_auc_score(crit, -nurse), 4), "n": len(crit), "n_events": int(crit.sum())})
    pd.DataFrame(rows).to_csv(out / f"s09b_undertriage_detect{sfx}.csv", index=False)
    pd.DataFrame(dca).to_csv(out / f"s09b_dca_{args.task}{sfx}.csv", index=False)
    log(f"Written: s09b_*_{args.task}{sfx}.csv")


if __name__ == "__main__":
    main()

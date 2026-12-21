"""Step 08 — Train and compare models with temporal validation.

Tasks
    resource : multiclass resource class (0 / 1 / 2+) among ESI 3-5 stays   (main)
    critical : binary critical outcome within 24 h (ICU or death) among ESI 3-5 stays
Models     : lr (logistic regression baseline), lgbm (LightGBM, main), xgb (XGBoost, supplement)
Feature sets (ablation, see s07): A_structured, B_plus_bow, C_plus_llm, D_plus_embedding, E_full
The nurse ESI is never an input.

Protocol
    train       = split 'train' (primary stays only)   -> fit, tune
    validation  = split 'valid' (primary stays only)   -> early stopping, hyper-parameters (Optuna)
    final model = refit on train + validation with the tuned settings (iterations x 1.15)
    test        = split 'test', predicted once; the validation predictions come from the train-only model.
Hyper-parameters are tuned once (feature set E_full, or --tune-set) and reused for other sets.

Row-level output (never share): data_dir/derived/preds/<task>_<model>_<set>.parquet
Aggregate outputs (safe to share), outputs/:
    s08_metrics_<task>.csv, s08_best_params_<task>.json, s08_importance_<task>.csv
Usage:  python src/s08_models.py --task resource --trials 25
        python src/s08_models.py --task critical --trials 25
"""
from __future__ import annotations

import argparse
import json
import time

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from common import fail, load_config, log, write_json

optuna.logging.set_verbosity(optuna.logging.WARNING)


def metrics(task: str, y: np.ndarray, p: np.ndarray) -> dict:
    if task == "resource":
        out = {"logloss": log_loss(y, p, labels=[0, 1, 2]),
               "macro_auc_ovr": roc_auc_score(y, p, multi_class="ovr", average="macro", labels=[0, 1, 2]),
               "auc_2plus": roc_auc_score((y == 2).astype(int), p[:, 2]),
               "accuracy_argmax": float((p.argmax(1) == y).mean())}
    else:
        out = {"logloss": log_loss(y, p), "auc": roc_auc_score(y, p),
               "auprc": average_precision_score(y, p), "brier": brier_score_loss(y, p),
               "prevalence": float(y.mean())}
    return {k: round(float(v), 4) for k, v in out.items()}


# ---------------------------------------------------------------- model wrappers
def lgb_params(task, seed, n_jobs, tuned=None):
    p = {"objective": "multiclass" if task == "resource" else "binary",
         "metric": "multi_logloss" if task == "resource" else "binary_logloss",
         "verbosity": -1, "seed": seed, "n_jobs": n_jobs, "learning_rate": 0.05, "num_leaves": 63,
         "min_child_samples": 50, "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
         "lambda_l2": 1.0}
    if task == "resource":
        p["num_class"] = 3
    p.update(tuned or {})
    return p


def fit_lgb(task, Xtr, ytr, Xva, yva, params):
    dtr = lgb.Dataset(Xtr, ytr, free_raw_data=False)
    dva = lgb.Dataset(Xva, yva, reference=dtr)
    return lgb.train(params, dtr, num_boost_round=3000, valid_sets=[dva],
                     callbacks=[lgb.early_stopping(50, verbose=False)])


def tune_lgb(task, Xtr, ytr, Xva, yva, seed, n_jobs, trials):
    def obj(trial):
        t = {"num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
             "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
             "min_child_samples": trial.suggest_int("min_child_samples", 20, 300, log=True),
             "feature_fraction": trial.suggest_float("feature_fraction", 0.4, 1.0),
             "bagging_fraction": trial.suggest_float("bagging_fraction", 0.6, 1.0),
             "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 30.0, log=True)}
        m = fit_lgb(task, Xtr, ytr, Xva, yva, lgb_params(task, seed, n_jobs, t))
        return m.best_score["valid_0"][("multi_logloss" if task == "resource" else "binary_logloss")]
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    st.optimize(obj, n_trials=trials)
    return st.best_params, float(st.best_value)


def xgb_params(task, seed, n_jobs, tuned):
    p = {"objective": "multi:softprob" if task == "resource" else "binary:logistic",
         "eval_metric": "mlogloss" if task == "resource" else "logloss", "tree_method": "hist",
         "eta": 0.05, "max_depth": 6, "subsample": 0.8, "colsample_bytree": 0.8,
         "min_child_weight": 5, "lambda": 1.0, "seed": seed, "nthread": n_jobs}
    if task == "resource":
        p["num_class"] = 3
    if tuned:   # borrow the tree size from the LightGBM tuning
        p["max_depth"] = int(min(10, max(3, round(np.log2(tuned.get("num_leaves", 63))))))
        p["min_child_weight"] = max(1, int(tuned.get("min_child_samples", 50) / 10))
    return p


def run_model(model, task, Xtr, ytr, Xva, yva, Xte, tuned, seed, n_jobs, lr_c=None):
    """Return (valid pred and test pred from the train-only model, test pred from the train+valid refit, info, model)."""
    Xfull, yfull = np.vstack([Xtr, Xva]), np.concatenate([ytr, yva])
    if model == "lgbm":
        prm = lgb_params(task, seed, n_jobs, tuned)
        m = fit_lgb(task, Xtr, ytr, Xva, yva, prm)
        pv = m.predict(Xva, num_iteration=m.best_iteration)
        pt0 = m.predict(Xte, num_iteration=m.best_iteration)
        n_it = max(20, int(m.best_iteration * 1.15))
        mf = lgb.train(prm, lgb.Dataset(Xfull, yfull), num_boost_round=n_it)
        return pv, mf.predict(Xte), pt0, {"best_iteration": m.best_iteration}, mf
    if model == "xgb":
        prm = xgb_params(task, seed, n_jobs, tuned)
        dtr, dva = xgb.DMatrix(Xtr, ytr), xgb.DMatrix(Xva, yva)
        m = xgb.train(prm, dtr, 3000, evals=[(dva, "valid")], early_stopping_rounds=50, verbose_eval=False)
        pv = m.predict(dva, iteration_range=(0, m.best_iteration + 1))
        pt0 = m.predict(xgb.DMatrix(Xte), iteration_range=(0, m.best_iteration + 1))
        n_it = max(20, int((m.best_iteration + 1) * 1.15))
        mf = xgb.train(prm, xgb.DMatrix(Xfull, yfull), n_it)
        return pv, mf.predict(xgb.DMatrix(Xte)), pt0, {"best_iteration": int(m.best_iteration)}, mf
    # logistic regression: choose C on validation log loss
    def fit_lr(X, y, C):
        imp, sc = SimpleImputer(strategy="median"), StandardScaler()
        clf = LogisticRegression(C=C, max_iter=400).fit(sc.fit_transform(imp.fit_transform(X)), y)
        return lambda Z: _pos(task, clf.predict_proba(sc.transform(imp.transform(Z))))
    best = None
    for C in ([lr_c] if lr_c else [0.01, 0.1, 1.0]):
        f = fit_lr(Xtr, ytr, C)
        pv = f(Xva)
        ll = log_loss(yva, pv, labels=[0, 1, 2] if task == "resource" else None)
        if best is None or ll < best[0]:
            best = (ll, C, pv, f)
    ff = fit_lr(Xfull, yfull, best[1])
    return best[2], ff(Xte), best[3](Xte), {"C": best[1]}, None


def _pos(task, p):
    return p if task == "resource" else p[:, 1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["resource", "critical"], required=True)
    ap.add_argument("--models", default="lr,lgbm,xgb")
    ap.add_argument("--sets", default="A_structured,B_plus_bow,C_plus_llm,D_plus_embedding,E_full")
    ap.add_argument("--tune-set", default="E_full")
    ap.add_argument("--trials", type=int, default=25)
    ap.add_argument("--label-def", default="primary", choices=["strict", "primary", "liberal"])
    ap.add_argument("--all-stays", action="store_true", help="sensitivity: ignore the use_primary cut")
    ap.add_argument("--suffix", default="", help="added to output file names (sensitivity runs)")
    ap.add_argument("--exclude-ed-death", action="store_true", help="sensitivity: drop stays that died in the ED")
    ap.add_argument("--llm-direct-only", action="store_true",
                    help="sensitivity: blank LLM labels that were borrowed from the nearest neighbour")
    args = ap.parse_args()
    cfg = load_config()
    dd, out = cfg["derived_dir"], cfg["output_dir"]
    seed, n_jobs = int(cfg["seed"]), int(cfg["duckdb"]["threads"])
    if not (dd / "matrix.parquet").exists():
        fail("matrix.parquet not found. Run step 07 first.")
    groups = json.loads((dd / "feature_groups.json").read_text())
    df = pd.read_parquet(dd / "matrix.parquet")
    df = df[df["in_esi3to5"] == 1].reset_index(drop=True)
    if args.exclude_ed_death:
        dead = pd.read_parquet(dd / "critical.parquet", columns=["stay_id", "ed_death"])
        dead = set(dead.loc[dead["ed_death"] == 1, "stay_id"])
        df = df[~df["stay_id"].isin(dead)].reset_index(drop=True)
        log("excluded stays that died in the ED")
    ycol = f"res_class_{args.label_def}" if args.task == "resource" else "crit_24h"
    keep = df["use_primary"] == 1 if not args.all_stays else pd.Series(True, index=df.index)
    tr = df[(df["split"] == "train") & keep]
    va = df[(df["split"] == "valid") & keep]
    te = df[df["split"] == "test"]
    if args.llm_direct_only:
        llm_cols = [c for c in groups["feature_groups"]["llm"] if c not in ("llm_nn", "llm_sim")]
        df.loc[df["llm_nn"] == 1, llm_cols] = np.nan
        groups["feature_groups"]["llm"] = llm_cols
        tr, va, te = (d.copy() for d in (tr, va, te))
        for d in (tr, va, te):
            d.loc[d["llm_nn"] == 1, llm_cols] = np.nan
        log(f"LLM direct-only: blanked borrowed labels in {int(df['llm_nn'].sum()):,} ESI 3-5 stays")
    log(f"task={args.task}  train {len(tr):,}  valid {len(va):,}  test {len(te):,}  label={ycol}")
    ytr, yva, yte = (d[ycol].astype(int).values for d in (tr, va, te))
    sfx = f"_{args.suffix}" if args.suffix else ""
    (dd / "preds").mkdir(exist_ok=True)

    def cols(set_name):
        return [c for g in groups["feature_sets"][set_name] for c in groups["feature_groups"][g]]

    # ---- tune LightGBM once
    tuned, tune_info = None, {}
    if args.trials == 0 and ("lgbm" in args.models or "xgb" in args.models):
        bp = out / f"s08_best_params_{args.task}.json"
        if not bp.exists():
            fail(f"--trials 0 needs {bp.name} from the main run")
        tuned = json.loads(bp.read_text())["best_params"]
        log(f"reusing tuned parameters from {bp.name}")
    elif "lgbm" in args.models or "xgb" in args.models:
        c = cols(args.tune_set)
        t0 = time.time()
        tuned, best_ll = tune_lgb(args.task, tr[c].values.astype("float32"), ytr,
                                  va[c].values.astype("float32"), yva, seed, n_jobs, args.trials)
        tune_info = {"tune_set": args.tune_set, "trials": args.trials, "best_valid_logloss": best_ll,
                     "best_params": tuned, "minutes": round((time.time() - t0) / 60, 1)}
        write_json(out / f"s08_best_params_{args.task}{sfx}.json", tune_info)
        log(f"tuned LightGBM on {args.tune_set}: valid logloss {best_ll:.4f}  ({tune_info['minutes']} min)")

    rows, imp = [], []
    for model in args.models.split(","):
        for sname in args.sets.split(","):
            if model == "xgb" and sname not in ("A_structured", "E_full"):
                continue                                         # XGBoost = supplement, two sets only
            c = cols(sname)
            Xtr, Xva, Xte = (d[c].values.astype("float32") for d in (tr, va, te))
            t0 = time.time()
            pv, pt, pt0, info, mf = run_model(model, args.task, Xtr, ytr, Xva, yva, Xte, tuned, seed, n_jobs)
            for split, y, p in (("valid", yva, pv), ("test", yte, pt), ("test_trainonly", yte, pt0)):
                rows.append({"task": args.task, "model": model, "feature_set": sname, "split": split,
                             "n": len(y), "n_features": len(c), **metrics(args.task, y, p), **info})
            def frame(d, y, p, split):
                f = pd.DataFrame({"stay_id": d["stay_id"].values, "split": split, "y": y})
                if p.ndim == 1:
                    f["p1"] = p
                else:
                    for j in range(p.shape[1]):
                        f[f"p{j}"] = p[:, j]
                return f
            pd.concat([frame(va, yva, pv, "valid"), frame(te, yte, pt, "test"),
                       frame(te, yte, pt0, "test_trainonly")]).to_parquet(
                dd / "preds" / f"{args.task}_{model}_{sname}{sfx}.parquet", index=False)
            if model == "lgbm" and mf is not None:            # keep final LightGBM models for SHAP (step 10)
                (dd / "models").mkdir(exist_ok=True)
                mf.save_model(str(dd / "models" / f"{args.task}_lgbm_{sname}{sfx}.txt"))
            if model == "lgbm" and sname == "E_full" and mf is not None:
                g = mf.feature_importance(importance_type="gain")
                imp = pd.DataFrame({"feature": c, "gain": g}).sort_values("gain", ascending=False)
                imp["gain_pct"] = (100 * imp["gain"] / imp["gain"].sum()).round(3)
                imp.to_csv(out / f"s08_importance_{args.task}{sfx}.csv", index=False)
            r = rows[-2]
            log(f"  {model:5s} {sname:17s} test: " + ", ".join(
                f"{k2}={v}" for k2, v in r.items() if k2 in ("logloss", "macro_auc_ovr", "auc_2plus", "auc", "auprc"))
                + f"   ({time.time() - t0:.0f}s)")
            pd.DataFrame(rows).to_csv(out / f"s08_metrics_{args.task}{sfx}.csv", index=False)
    log(f"Written: s08_metrics_{args.task}{sfx}.csv, s08_best_params_{args.task}{sfx}.json, s08_importance_*.csv")


if __name__ == "__main__":
    main()

"""Step 08b — What do the LLM labels add? Extra ablation sets and a training-size curve.

Part 1 (default): fits the missing feature sets with the protocol and tuned parameters of step 08
    F_bow_emb = base + bow + emb        (E_full without the LLM labels)
    G_bow_llm = base + bow + llm        (what the labels add to a bag of words)
    H_llm_emb = base + llm + emb        (what the labels add to embeddings)
  and reports paired, patient-clustered bootstrap differences. The key comparison is E_full - F_bow_emb.
  By default the parameters tuned on E_full are reused. --retune tunes each new set separately.
Part 2 (--curve): trains on random subsets of the training era (500 ... all stays) for sets A-D, to test
  whether LLM labels, which need no training data, help when a site has few labelled visits.
  The bag-of-words vocabulary and the PCA were fitted on the full training era in step 07, which
  favours sets B and D at small sizes; any LLM advantage seen here is therefore conservative.

Row-level output (never share): data_dir/derived/preds_ablation/*.parquet
Aggregate outputs (safe to share), outputs/:
    s08b_metrics_<task>.csv, s08b_differences_<task>.csv, s08b_curve_<task>.csv
Usage:  python src/s08b_ablation.py --task resource
        python src/s08b_ablation.py --task critical
        python src/s08b_ablation.py --task resource --curve
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from common import fail, load_config, log
from s08_models import metrics, run_model, tune_lgb
from s09b_evaluate import cluster_index, score_fns

NEW = {"F_bow_emb": ["base", "bow", "emb"], "G_bow_llm": ["base", "bow", "llm"], "H_llm_emb": ["base", "llm", "emb"]}
PAIRS = [("E_full", "F_bow_emb"), ("G_bow_llm", "B_plus_bow"), ("H_llm_emb", "D_plus_embedding"),
         ("F_bow_emb", "D_plus_embedding")]
CURVE_SETS = ["A_structured", "B_plus_bow", "C_plus_llm", "D_plus_embedding"]
MIN_EVENTS = 11


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["resource", "critical"], required=True)
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--retune", action="store_true", help="tune each new set (25 trials) instead of reusing E_full's")
    ap.add_argument("--curve", action="store_true")
    ap.add_argument("--sizes", default="500,1000,2000,5000,10000,20000,50000")
    ap.add_argument("--reps", type=int, default=10)
    args = ap.parse_args()
    cfg = load_config()
    dd, out = cfg["derived_dir"], cfg["output_dir"]
    seed, n_jobs = int(cfg["seed"]), int(cfg["duckdb"]["threads"])
    bp = out / f"s08_best_params_{args.task}.json"
    if not bp.exists() or not (dd / "matrix.parquet").exists():
        fail("Run steps 07 and 08 first (matrix.parquet and s08_best_params are needed).")
    tuned = json.loads(bp.read_text())["best_params"]
    meta = json.loads((dd / "feature_groups.json").read_text())
    G, S = meta["feature_groups"], {**meta["feature_sets"], **NEW}
    cols = lambda s: [c for g in S[s] for c in G[g]]  # noqa: E731
    df = pd.read_parquet(dd / "matrix.parquet")
    df = df[df["in_esi3to5"] == 1].reset_index(drop=True)
    y = "res_class_primary" if args.task == "resource" else "crit_24h"
    tr = df[(df["split"] == "train") & (df["use_primary"] == 1)]
    va = df[(df["split"] == "valid") & (df["use_primary"] == 1)]
    te = df[df["split"] == "test"]
    ytr, yva, yte = (d[y].astype(int).values for d in (tr, va, te))
    arr = lambda d, c: d[c].values.astype("float32")  # noqa: E731

    if args.curve:
        curve(args, S, cols, arr, tr, va, te, ytr, yva, yte, tuned, seed, n_jobs, out)
        return

    # ---- Part 1: fit the new sets -----------------------------------------------------------------
    (dd / "preds_ablation").mkdir(exist_ok=True)
    pc = ["p0", "p1", "p2"] if args.task == "resource" else ["p1"]
    P, rows = {}, []
    for s in NEW:
        t0, c = time.time(), cols(s)
        prm = tune_lgb(args.task, arr(tr, c), ytr, arr(va, c), yva, seed, n_jobs, 25)[0] if args.retune else tuned
        pv, pt, pt0, info, _ = run_model("lgbm", args.task, arr(tr, c), ytr, arr(va, c), yva, arr(te, c), prm, seed, n_jobs)
        for split, yy, p in (("valid", yva, pv), ("test", yte, pt), ("test_trainonly", yte, pt0)):
            rows.append({"task": args.task, "feature_set": s, "split": split, "n": len(yy), "n_features": len(c),
                         "retuned": args.retune, **metrics(args.task, yy, p), **info})
        f = pd.DataFrame(pt if pt.ndim == 2 else pt.reshape(-1, 1), columns=pc)
        f.insert(0, "stay_id", te["stay_id"].values)
        f.to_parquet(dd / "preds_ablation" / f"{args.task}_{s}{'_retuned' if args.retune else ''}.parquet", index=False)
        P[s] = pt
        log(f"  {s:10s} {rows[-2]}  ({time.time() - t0:.0f}s)")
    sfx = "_retuned" if args.retune else ""
    pd.DataFrame(rows).to_csv(out / f"s08b_metrics_{args.task}{sfx}.csv", index=False)

    # ---- predictions of step 08 for the reference sets
    for s in ("B_plus_bow", "D_plus_embedding", "E_full"):
        f = dd / "preds" / f"{args.task}_lgbm_{s}.parquet"
        if not f.exists():
            fail(f"{f.name} not found. Run step 08 first.")
        q = pd.read_parquet(f)
        q = q[q["split"] == "test"].set_index("stay_id").reindex(te["stay_id"].values)
        if q[pc].isna().any().any() or not np.array_equal(q["y"].astype(int).values, yte):
            fail(f"{f.name} does not match the current matrix. Re-run step 08.")
        P[s] = q[pc].to_numpy() if len(pc) > 1 else q["p1"].to_numpy()

    fns = score_fns(args.task)
    point = {s: {m: fn(yte, p) for m, fn in fns.items()} for s, p in P.items()}
    boot = {s: {m: [] for m in fns} for s in P}
    t0 = time.time()
    for idx in cluster_index(te["subject_id"].values, np.random.default_rng(seed), args.B):
        yy = yte[idx]
        for s, p in P.items():
            for m, fn in fns.items():
                boot[s][m].append(fn(yy, p[idx]))
    res = []
    for a, b in PAIRS:
        for m in fns:
            d = np.array(boot[a][m]) - np.array(boot[b][m])
            res.append({"task": args.task, "comparison": f"{a} - {b}", "metric": m, "value_a": round(point[a][m], 4),
                        "value_b": round(point[b][m], 4), "difference": round(point[a][m] - point[b][m], 4),
                        "ci_low": round(float(np.quantile(d, .025)), 4), "ci_high": round(float(np.quantile(d, .975)), 4),
                        "B": args.B, "retuned": args.retune})
    r = pd.DataFrame(res)
    r.to_csv(out / f"s08b_differences_{args.task}{sfx}.csv", index=False)
    log(f"bootstrap {time.time() - t0:.0f}s\n" + r.to_string(index=False))


def curve(args, S, cols, arr, tr, va, te, ytr, yva, yte, tuned, seed, n_jobs, out):
    sizes = [int(x) for x in args.sizes.split(",") if int(x) < len(tr)] + [len(tr)]
    key = "macro_auc_ovr" if args.task == "resource" else "auc"
    rows = []
    for n in sizes:
        for rep in range(args.reps if n < len(tr) else 1):
            rng = np.random.default_rng(seed + 1000 * rep + n)
            i = np.arange(len(tr)) if n == len(tr) else rng.choice(len(tr), n, replace=False)
            nv = min(len(va), max(200, n // 4))          # a small site also has a small validation set
            j = rng.choice(len(va), nv, replace=False)
            if min(np.bincount(ytr[i], minlength=ytr.max() + 1)) < MIN_EVENTS or len(np.unique(yva[j])) <= yva.max():
                continue
            prm = {**tuned, "min_child_samples": min(tuned.get("min_child_samples", 50), max(5, n // 50))}
            for model in ("lr", "lgbm"):
                if model == "lr" and n > 20000:
                    continue
                for s in CURVE_SETS:
                    c = cols(s)
                    _, _, pt0, _, _ = run_model(model, args.task, arr(tr.iloc[i], c), ytr[i], arr(va.iloc[j], c),
                                                yva[j], arr(te, c), prm, seed, n_jobs)
                    rows.append({"model": model, "feature_set": s, "n_train": n, "rep": rep,
                                 **metrics(args.task, yte, pt0)})
        d = pd.DataFrame(rows)
        if len(d) == 0:
            log(f"n={n:,}: skipped (too few events)")
            continue
        # differences are taken within a repeat, so that every set saw the same visits
        w = d.pivot_table(index=["model", "n_train", "rep"], columns="feature_set", values=key)
        a = w.groupby(level=["model", "n_train"]).agg(["mean", "std"]).round(4)
        a.columns = [f"{s}_{q}" for s, q in a.columns]
        for s in ("B_plus_bow", "D_plus_embedding"):
            z = (w["C_plus_llm"] - w[s]).groupby(level=["model", "n_train"])
            a[f"C_minus_{s[0]}_mean"], a[f"C_minus_{s[0]}_sd"] = z.mean().round(4), z.std().round(4)
        a["n_reps"] = w.groupby(level=["model", "n_train"]).size()
        a.insert(0, "metric", key)
        a.reset_index().to_csv(out / f"s08b_curve_{args.task}.csv", index=False)
        log(f"n={n:,} done")
    log(f"Written: s08b_curve_{args.task}.csv")


if __name__ == "__main__":
    main()

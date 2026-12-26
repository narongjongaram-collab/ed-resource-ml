"""Step 08c — Sensitivity analysis: language-model labels chosen from the TRAINING era only.

In the main analysis the 30,000 strings sent to the language model were ranked over all eras. Here the
label pool is limited to the 30,000 commonest strings of the primary training era. Every other string,
including one that has a label from the main run, borrows the label of its nearest neighbour in that pool.
Only the language-model features change. Splits, outcomes, other features, protocol and tuned parameters
are those of step 08. Results are reported whichever way they fall.

  C_trainera = base + new labels         E_trainera = base + bow + new labels + emb
Self-check: the main label features are first rebuilt from the original pool and must match matrix.parquet.

Needs: steps 07, 08, 08b, and  python src/s05e_prompt_train_check.py --label-missing  (finished).
No language-model call is made. Nothing in the main analysis is overwritten.
Row-level output (never share): data_dir/derived/preds_ablation/<task>_*_trainera.parquet
Aggregate outputs (safe to share), outputs/:
    s08c_pool.json, s08c_metrics_<task>.csv, s08c_differences_<task>.csv
Usage:  python src/s08c_trainera_labels.py               (both tasks)
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import connect, fail, load_config, log, write_json
from s05b_llm_cc import BODY, PROMPT_VERSION
from s07_matrix import load_chunks
from s08_models import metrics, run_model
from s09b_evaluate import cluster_index, score_fns

FIELDS = ["body_system", "time_critical", "trauma", "likely_resources", "esi_guess"]
REF = {"A": "preds/{t}_lgbm_A_structured", "B": "preds/{t}_lgbm_B_plus_bow", "C": "preds/{t}_lgbm_C_plus_llm",
       "D": "preds/{t}_lgbm_D_plus_embedding", "E": "preds/{t}_lgbm_E_full", "F": "preds_ablation/{t}_F_bow_emb"}
PAIRS = [("E_trainera", "E"), ("C_trainera", "C"), ("E_trainera", "F"), ("C_trainera", "B"), ("C_trainera", "A")]


def read_ok(folder) -> pd.DataFrame | None:
    d = load_chunks(folder)
    return None if d is None else d[d["status"] == "ok"].drop_duplicates("cc_text")


def llm_features(cc: pd.Series, lab: pd.DataFrame, emb: pd.DataFrame) -> pd.DataFrame:
    """Same rules as step 07: direct label if the string is in the pool, else nearest neighbour (cosine)."""
    uniq = pd.Index(cc.unique())
    u = lab.set_index("cc_text")[FIELDS].reindex(uniq)
    direct = u["body_system"].notna().values
    u["llm_nn"], u["llm_sim"] = 0, 1.0
    L = [t for t in uniq[direct] if t in emb.index]
    U = [t for t in uniq[~direct] if t in emb.index]
    if U:
        Lm, Um = emb.loc[L].values, emb.loc[U].values
        bi, bs = np.zeros(len(U), int), np.zeros(len(U), "float32")
        for i in range(0, len(U), 2000):
            sims = Um[i:i + 2000] @ Lm.T
            bi[i:i + 2000], bs[i:i + 2000] = sims.argmax(1), sims.max(1)
        src = u.loc[[L[j] for j in bi], FIELDS]
        for c in FIELDS:
            u.loc[U, c] = src[c].values
        u.loc[U, "llm_nn"], u.loc[U, "llm_sim"] = 1, bs
    u.loc[[t for t in uniq[~direct] if t not in emb.index], "llm_sim"] = np.nan
    m = u.reindex(cc).reset_index(drop=True)
    X = pd.DataFrame({f"llm_body_{b}": (m["body_system"] == b).astype("float32") for b in BODY})
    X["llm_time_critical"] = m["time_critical"].map({True: 1.0, False: 0.0})
    X["llm_trauma"] = m["trauma"].map({True: 1.0, False: 0.0})
    X["llm_likely_resources"] = m["likely_resources"].map({"0": 0.0, "1": 1.0, "2+": 2.0})
    X["llm_esi_guess"] = pd.to_numeric(m["esi_guess"], errors="coerce")
    X["llm_nn"] = m["llm_nn"].astype("float32")
    X["llm_sim"] = m["llm_sim"].astype("float32")
    return X.astype("float32")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=30000)
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--tasks", default="resource,critical")
    ap.add_argument("--allow-missing-pct", type=float, default=0.5, help="stop if more of the pool has no label")
    args = ap.parse_args()
    cfg = load_config()
    dd, out = cfg["derived_dir"], cfg["output_dir"]
    seed, n_jobs = int(cfg["seed"]), int(cfg["duckdb"]["threads"])
    base = dd / "llm_cc" / f"qwen3-14b-{PROMPT_VERSION}"
    need = [dd / "matrix.parquet", dd / "feature_groups.json"] + [
        dd / f"{p.format(t=t)}.parquet" for t in args.tasks.split(",") for p in REF.values()] + [
        out / f"s08_best_params_{t}.json" for t in args.tasks.split(",")]
    for f in need:
        if not f.exists():
            fail(f"{f.name} not found. Run steps 07, 08 and 08b first.")

    # ---- label pool: top training-era strings -------------------------------------------------------
    con = connect(cfg)
    con.execute(f"""CREATE TEMP TABLE s AS SELECT f.stay_id, f.cc_text, s.split, s.use_primary
        FROM '{(dd / 'features.parquet').as_posix()}' f JOIN '{(dd / 'split.parquet').as_posix()}' s USING (stay_id)""")
    pool = con.execute(f"""SELECT cc_text FROM (SELECT cc_text, ROW_NUMBER() OVER (ORDER BY COUNT(*) DESC, cc_text) AS rank
        FROM s WHERE split = 'train' AND use_primary = 1 AND cc_text IS NOT NULL AND cc_text <> '' GROUP BY 1)
        WHERE rank <= {args.top}""").df()["cc_text"]
    main_lab, extra = read_ok(base), read_ok(base.with_name(base.name + "-trainera"))
    if main_lab is None:
        fail(f"No labels in {base}")
    if extra is None:
        log("No folder with additional training-era labels was found.")
    both = pd.concat([x for x in (main_lab, extra) if x is not None]).drop_duplicates("cc_text")
    new_lab = both[both["cc_text"].isin(set(pool))]
    miss = 100 * (1 - len(new_lab) / len(pool))
    log(f"training-era pool {len(pool):,} strings; labelled {len(new_lab):,} ({miss:.2f}% without a label)")
    if miss > args.allow_missing_pct:
        fail("The labelling run is not finished. Wait for  s05e_prompt_train_check.py --label-missing  to end.")

    # ---- features -------------------------------------------------------------------------------------
    df = pd.read_parquet(dd / "matrix.parquet")
    cc = con.execute("SELECT stay_id, cc_text FROM s").df().set_index("stay_id")["cc_text"].reindex(df["stay_id"])
    e = load_chunks(dd / "cc_embed").drop_duplicates("cc_text").set_index("cc_text")
    e = e.loc[e.index.intersection(pd.Index(cc.unique()))]
    v = np.vstack(e["emb"].values).astype("float32")
    emb = pd.DataFrame(v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9), index=e.index)
    del e, v
    meta = json.loads((dd / "feature_groups.json").read_text())
    G, S = meta["feature_groups"], meta["feature_sets"]
    old = llm_features(cc, main_lab, emb)
    if list(old.columns) != G["llm"]:
        fail("Label features differ from step 07.")
    same = np.isclose(old.values, df[G["llm"]].values.astype("float32"), atol=1e-4, equal_nan=True).all(axis=1)
    log(f"self-check: {100 * same.mean():.3f}% of stays have the same main label features as matrix.parquet")
    if same.mean() < 0.999:
        fail("Self-check failed: the main label features could not be reproduced. Nothing was fitted.")
    new = llm_features(cc, new_lab, emb)
    changed = ~np.isclose(new[G["llm"][:-2]].values, old[G["llm"][:-2]].values, equal_nan=True).all(axis=1)
    te_all = ((df["split"] == "test") & (df["in_esi3to5"] == 1)).values
    pct = lambda a: round(100 * float(np.mean(a)), 2)  # noqa: E731
    info = {"pool_top_n": args.top, "n_pool": len(pool), "n_pool_labelled": len(new_lab),
            "n_pool_also_in_main_run": int(new_lab["cc_text"].isin(set(main_lab["cc_text"])).sum()),
            "self_check_pct_same": round(100 * float(same.mean()), 3), "n_test_esi3to5": int(te_all.sum())}
    for nm, X in (("main", old), ("trainera", new)):
        info[f"pct_direct_label_all_{nm}"] = pct((X["llm_nn"] == 0) & X["llm_likely_resources"].notna())
        info[f"pct_direct_label_test_{nm}"] = pct(((X["llm_nn"] == 0) & X["llm_likely_resources"].notna())[te_all])
    info["pct_test_stays_with_a_changed_label"] = pct(changed[te_all])
    write_json(out / "s08c_pool.json", info)
    for k, x in info.items():
        log(f"  {k}: {x}")
    df[G["llm"]] = new[G["llm"]].values

    # ---- refit C and E, compare with the main predictions ----------------------------------------------
    df = df[df["in_esi3to5"] == 1].reset_index(drop=True)
    tr = df[(df["split"] == "train") & (df["use_primary"] == 1)]
    va = df[(df["split"] == "valid") & (df["use_primary"] == 1)]
    te = df[df["split"] == "test"]
    low = te["esi_nurse"].isin([4, 5]).values
    arr = lambda d, c: d[c].values.astype("float32")  # noqa: E731
    (dd / "preds_ablation").mkdir(exist_ok=True)
    for task in args.tasks.split(","):
        y = "res_class_primary" if task == "resource" else "crit_24h"
        pc = ["p0", "p1", "p2"] if task == "resource" else ["p1"]
        ytr, yva, yte = (d[y].astype(int).values for d in (tr, va, te))
        tuned = json.loads((out / f"s08_best_params_{task}.json").read_text())["best_params"]
        P, rows = {}, []
        for nm, full in (("C_trainera", "C_plus_llm"), ("E_trainera", "E_full")):
            t0, c = time.time(), [c for g in S[full] for c in G[g]]
            pv, pt, pt0, inf, _ = run_model("lgbm", task, arr(tr, c), ytr, arr(va, c), yva, arr(te, c), tuned, seed, n_jobs)
            for sp, yy, p in (("valid", yva, pv), ("test", yte, pt), ("test_trainonly", yte, pt0)):
                rows.append({"task": task, "feature_set": nm, "split": sp, "n": len(yy), **metrics(task, yy, p), **inf})
            f = pd.DataFrame(pt if pt.ndim == 2 else pt.reshape(-1, 1), columns=pc)
            f.insert(0, "stay_id", te["stay_id"].values)
            f.to_parquet(dd / "preds_ablation" / f"{task}_{nm}.parquet", index=False)
            P[nm] = pt
            log(f"  {task} {nm} fitted ({time.time() - t0:.0f}s)")
        pd.DataFrame(rows).to_csv(out / f"s08c_metrics_{task}.csv", index=False)
        for k, pth in REF.items():
            r = pd.read_parquet(dd / f"{pth.format(t=task)}.parquet")
            r = r[r["split"] == "test"] if "split" in r else r
            r = r.set_index("stay_id").reindex(te["stay_id"].values)
            if r[pc].isna().any().any() or ("y" in r and not np.array_equal(r["y"].astype(int).values, yte)):
                fail(f"{pth.format(t=task)} does not match the current matrix.")
            P[k] = r[pc].to_numpy() if len(pc) > 1 else r["p1"].to_numpy()
        fns = dict(score_fns(task))

        def score(idx):
            yy, lo = yte[idx], low[idx]
            o = {}
            for s, p in P.items():
                q = p[idx]
                o[s] = {m: fn(yy, q) for m, fn in fns.items()}
                if task == "resource":        # screen for resource undertriage, nurse level 4 or 5
                    o[s]["auc_undertriage_esi4to5"] = roc_auc_score(yy[lo] == 2, q[lo, 2])
            return o

        t0, pt_ = time.time(), score(np.arange(len(yte)))
        bt = [score(i) for i in cluster_index(te["subject_id"].values, np.random.default_rng(seed), args.B)]
        res = []
        for a, b in PAIRS:
            for m in pt_[a]:
                d = np.array([x[a][m] - x[b][m] for x in bt])
                res.append({"task": task, "comparison": f"{a} - {b}", "metric": m, "value_a": round(pt_[a][m], 4),
                            "a_ci_low": round(float(np.quantile([x[a][m] for x in bt], .025)), 4),
                            "a_ci_high": round(float(np.quantile([x[a][m] for x in bt], .975)), 4),
                            "value_b": round(pt_[b][m], 4), "difference": round(pt_[a][m] - pt_[b][m], 4),
                            "ci_low": round(float(np.quantile(d, .025)), 4),
                            "ci_high": round(float(np.quantile(d, .975)), 4), "B": args.B})
        r = pd.DataFrame(res)
        r.to_csv(out / f"s08c_differences_{task}.csv", index=False)
        log(f"{task}: bootstrap {time.time() - t0:.0f}s\n" + r.to_string(index=False))
    log("DONE s08c. Written: s08c_pool.json, s08c_metrics_*.csv, s08c_differences_*.csv")


if __name__ == "__main__":
    main()

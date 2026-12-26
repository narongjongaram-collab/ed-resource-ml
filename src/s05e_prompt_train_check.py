"""Step 05e — Would the prompt and string selection stand if only the TRAINING era had been used?

The published pipeline ranked chief-complaint strings, and checked the prompt on the 1,000 commonest
strings, over all eras. This script repeats both decisions with primary training-era stays only.
By default it makes NO language-model calls: it re-reads labels that already exist.

  1. String selection: overlap of the top-N strings ranked in the training era with the all-era top N.
  2. Prompt check: the aggregate acuity check on the top 1,000 training-era strings, for every prompt
     version whose labels are still on disk, next to the same check on all eras.
  3. --label-missing: labels the training-era strings that have no label yet (final prompt, same
     settings, localhost only) into a SEPARATE folder, so the original labels are not changed.

Aggregate outputs (safe to share), outputs/:  s05e_selection.json, s05e_prompt_check.csv
Usage:  python src/s05e_prompt_train_check.py
        caffeinate -i python src/s05e_prompt_train_check.py --label-missing
"""
from __future__ import annotations

import argparse
import re
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pandas as pd

from common import connect, fail, load_config, log, write_json
from s05b_llm_cc import PROMPT_VERSION, label_batch

MIN_CELL = 11
SEC_PER_STRING = 3.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=30000)
    ap.add_argument("--check-top", type=int, default=1000)
    ap.add_argument("--model", default="qwen3:14b")
    ap.add_argument("--label-missing", action="store_true")
    ap.add_argument("--host", default="http://127.0.0.1:11434")
    args = ap.parse_args()
    if not re.match(r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$", args.host):
        fail("Host must be localhost: MIMIC data must not leave this computer (PhysioNet DUA).")
    cfg = load_config()
    dd, out = cfg["derived_dir"], cfg["output_dir"]
    base = re.sub(r"[^A-Za-z0-9.-]+", "-", args.model)
    con = connect(cfg)
    con.execute(f"""
        CREATE TEMP TABLE s AS SELECT f.cc_text, f.esi_nurse, s.split, s.use_primary
        FROM '{(dd / 'features.parquet').as_posix()}' f JOIN '{(dd / 'split.parquet').as_posix()}' s USING (stay_id)
        WHERE f.cc_text IS NOT NULL AND f.cc_text <> ''""")
    for t, w in (("rk_all", "TRUE"), ("rk_train", "split = 'train' AND use_primary = 1")):
        con.execute(f"""CREATE TEMP TABLE {t} AS SELECT cc_text, COUNT(*) AS n,
                        ROW_NUMBER() OVER (ORDER BY COUNT(*) DESC, cc_text) AS rank FROM s WHERE {w} GROUP BY 1""")

    # ---- 1. string selection ------------------------------------------------------------------------
    final = dd / "llm_cc" / f"{base}-{PROMPT_VERSION}"
    if not list(final.glob("chunk_*.parquet")):
        fail(f"No labels in {final}")
    extra = dd / "llm_cc" / f"{base}-{PROMPT_VERSION}-trainera"

    def read(folder):
        fs = sorted(folder.glob("chunk_*.parquet"))
        if not fs:
            return None
        d = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
        return d[d["status"] == "ok"].drop_duplicates("cc_text")

    lab = pd.concat([d for d in (read(final), read(extra)) if d is not None]).drop_duplicates("cc_text")
    con.register("lab", lab[["cc_text"]])
    n_train_str = con.execute("SELECT COUNT(*) FROM rk_train").fetchall()[0][0]
    sel = {"n_distinct_strings_training_era": n_train_str, "top_n": args.top}
    for k in (args.check_top, args.top):
        kk = min(k, n_train_str)
        sel[f"top{k}_overlap_pct"] = con.execute(
            f"SELECT ROUND(100*AVG((cc_text IN (SELECT cc_text FROM rk_all WHERE rank <= {k}))::INT), 2) "
            f"FROM rk_train WHERE rank <= {kk}").fetchall()[0][0]
    miss = con.execute(f"SELECT cc_text FROM rk_train WHERE rank <= {args.top} AND cc_text NOT IN "
                       "(SELECT cc_text FROM lab) ORDER BY rank").df()["cc_text"].tolist()
    sel["training_era_top_strings_without_label"] = len(miss)
    sel["estimated_hours_to_label_them"] = round(len(miss) * SEC_PER_STRING / 3600, 1)
    for sp in ("train", "valid", "test"):
        sel[f"pct_{sp}_stays_covered_by_training_era_top_strings"] = con.execute(
            f"SELECT ROUND(100*AVG((cc_text IN (SELECT cc_text FROM rk_train WHERE rank <= {args.top}))::INT), 2) "
            f"FROM s WHERE split = '{sp}'").fetchall()[0][0]
    write_json(out / "s05e_selection.json", sel)
    for k, v in sel.items():
        log(f"  {k}: {v}")

    # ---- 2. prompt check, training era against all eras -----------------------------------------------
    # Prompt versions were run on different numbers of strings. To compare like with like, the check is
    # also restricted to the strings that every version has labelled ("shared strings").
    labs = {f: read(f) for f in sorted((dd / "llm_cc").glob(f"{base}*")) if f != extra}
    labs = {f: d for f, d in labs.items() if d is not None}
    shared = set.intersection(*[set(d["cc_text"]) for d in labs.values()])
    todo = [(f, d, "all labelled strings") for f, d in labs.items()]
    if len(labs) > 1:
        todo += [(f, d[d["cc_text"].isin(shared)], "shared strings") for f, d in labs.items()]
    rows = []
    for folder, d, scope in todo:
        d = d.assign(esi_guess=d["esi_guess"].astype(int), time_critical=d["time_critical"].astype(bool).astype(int))
        con.register("d", d[["cc_text", "esi_guess", "time_critical", "likely_resources"]])
        for era, rk, w in (("training era", "rk_train", "s.split = 'train' AND s.use_primary = 1"),
                           ("all eras", "rk_all", "TRUE")):
            r = con.execute(f"""
                SELECT COUNT(DISTINCT s.cc_text) AS n_strings, COUNT(*) AS n_stays,
                       ROUND(AVG(d.esi_guess), 3) AS mean_llm_esi, ROUND(AVG(s.esi_nurse), 3) AS mean_nurse_esi,
                       ROUND(100*AVG((d.esi_guess < s.esi_nurse)::INT), 2) AS pct_llm_more_urgent,
                       ROUND(100*AVG((d.esi_guess = s.esi_nurse)::INT), 2) AS pct_same,
                       ROUND(100*AVG((d.esi_guess > s.esi_nurse)::INT), 2) AS pct_llm_less_urgent,
                       ROUND(100*AVG((d.esi_guess = 1)::INT), 2) AS pct_llm_esi1,
                       ROUND(100*AVG(d.time_critical), 2) AS pct_time_critical,
                       ROUND(100*AVG((d.likely_resources = '2+')::INT), 2) AS pct_likely_2plus
                FROM s JOIN {rk} k USING (cc_text) JOIN d USING (cc_text)
                WHERE k.rank <= {args.check_top} AND {w}""").df()
            if int(r["n_stays"].iloc[0]) >= MIN_CELL:
                r.insert(0, "era", era)
                r.insert(0, "strings", scope)
                r.insert(0, "label_folder", folder.name)
                rows.append(r)
        con.unregister("d")
    t = pd.concat(rows, ignore_index=True)
    t.to_csv(out / "s05e_prompt_check.csv", index=False)
    log("\n" + t.to_string(index=False))
    if t["label_folder"].nunique() == 1:
        log("Only the final prompt's labels are on disk, so the first prompt cannot be re-compared without a new run.")

    # ---- 3. optional labelling ---------------------------------------------------------------------------
    if not args.label_missing:
        log("Written: s05e_selection.json, s05e_prompt_check.csv. No language-model call was made.")
        return
    extra.mkdir(parents=True, exist_ok=True)
    a = SimpleNamespace(host=args.host, model=args.model, timeout=300)
    k0, t0, seed = len(list(extra.glob("chunk_*.parquet"))), time.time(), int(cfg["seed"])
    for i in range(0, len(miss), 500):
        part = miss[i:i + 500]
        with ThreadPoolExecutor(max_workers=2) as ex:
            res = [r for b in ex.map(lambda b: label_batch(a, b, seed), [part[j:j + 10] for j in range(0, len(part), 10)])
                   for r in b]
        k0 += 1
        pd.DataFrame(res).to_parquet(extra / f"chunk_{k0:05d}.parquet", index=False)
        n = i + len(part)
        log(f"  {n:,}/{len(miss):,}  ({(time.time() - t0) / n:.2f} s per string, "
            f"{sum(r['status'] != 'ok' for r in res)} failed in this chunk)")
    log("Labelling finished. Run this script again without --label-missing to refresh s05e_selection.json.")


if __name__ == "__main__":
    main()

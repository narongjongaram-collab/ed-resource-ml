"""Step 05d — Does the LLM chief-complaint label carry signal? (aggregate output only)

Joins the LLM labels produced so far (any number of chunks) to the stays, and reports:
  - LLM esi_guess vs the nurse ESI (counts)
  - LLM likely_resources vs observed resource class
  - AUC of the LLM fields for: >= 2 resources, and critical outcome within 24 h (ESI 3-5 only)
  - time_critical rate by nurse ESI and critical-outcome rate by time_critical
Usage: python src/s05d_check_llm.py [--tag qwen3-14b-p2]
No text is written. Small cells (< 11) are suppressed.
"""
from __future__ import annotations

import argparse

import pandas as pd
from sklearn.metrics import roc_auc_score

from common import connect, fail, load_config, log

MIN_CELL = 11


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="qwen3-14b-p2")
    args = ap.parse_args()
    cfg = load_config()
    dd, out = cfg["derived_dir"], cfg["output_dir"]
    files = sorted((dd / "llm_cc" / args.tag).glob("chunk_*.parquet"))
    if not files:
        fail(f"No chunks in {dd / 'llm_cc' / args.tag}")
    lab = pd.concat(pd.read_parquet(f) for f in files)
    lab = lab[lab["status"] == "ok"].drop_duplicates("cc_text")
    lab["esi_guess"] = lab["esi_guess"].astype(int)
    con = connect(cfg)
    con.register("lab", lab)
    df = con.execute(f"""
        SELECT f.esi_nurse, o.res_class_primary, k.crit_24h,
               l.esi_guess, l.likely_resources, l.time_critical, l.trauma, l.body_system
        FROM '{(dd / 'features.parquet').as_posix()}' f
        JOIN lab l USING (cc_text)
        JOIN '{(dd / 'outcome.parquet').as_posix()}' o USING (stay_id)
        JOIN '{(dd / 'critical.parquet').as_posix()}' k USING (stay_id)""").df()
    n_strings, n_stays = len(lab), len(df)
    log(f"{n_strings:,} labelled strings cover {n_stays:,} stays")
    res = {"labelled_strings": n_strings, "stays_covered": n_stays}

    ct = pd.crosstab(df["esi_nurse"], df["esi_guess"])
    pct = (100 * ct.div(ct.sum(axis=1), axis=0)).round(1)
    pct.index = [f"nurse_ESI_{i}" for i in pct.index]
    pct.columns = [f"llm_guess_{c}" for c in pct.columns]
    log("\nRow % : nurse ESI (rows) by LLM esi_guess (columns)\n" + pct.to_string())

    d2 = df.copy()
    d2["res2plus"] = (d2["res_class_primary"] == 2).astype(int)
    d2["lr_num"] = d2["likely_resources"].map({"0": 0, "1": 1, "2+": 2})
    sub = d2[d2["esi_nurse"] >= 3]
    rows = []
    for name, d in [("all_stays", d2), ("esi_3to5", sub)]:
        for field, score in [("llm_esi_guess (reversed)", -d["esi_guess"]),
                             ("llm_likely_resources", d["lr_num"]),
                             ("llm_time_critical", d["time_critical"].astype(int))]:
            r = {"population": name, "field": field, "n": len(d)}
            r["auc_resource_2plus"] = round(roc_auc_score(d["res2plus"], score), 3)
            r["auc_critical_24h"] = (round(roc_auc_score(d["crit_24h"], score), 3)
                                     if d["crit_24h"].nunique() == 2 else None)
            rows.append(r)
    auc = pd.DataFrame(rows)
    log("\nAUC (0.5 = no signal)\n" + auc.to_string(index=False))
    auc.to_csv(out / "s05d_llm_auc.csv", index=False)

    by_esi = d2.groupby("esi_nurse").agg(n=("esi_nurse", "size"),
                                         pct_time_critical=("time_critical", lambda s: round(100 * s.mean(), 1)),
                                         mean_llm_guess=("esi_guess", lambda s: round(s.mean(), 2)))
    log("\nBy nurse ESI\n" + by_esi.to_string())
    by_tc = sub.groupby("time_critical").agg(n=("crit_24h", "size"), pct_crit_24h=("crit_24h", lambda s: round(100 * s.mean(), 2)))
    log("\nCritical-outcome rate in ESI 3-5 by LLM time_critical\n" + by_tc.to_string())
    pd.concat({"crosstab_row_pct": pct}).to_csv(out / "s05d_llm_vs_nurse_esi.csv")
    by_esi.to_csv(out / "s05d_llm_by_nurse_esi.csv")
    by_tc.to_csv(out / "s05d_llm_timecritical_vs_crit.csv")
    log("Written: s05d_*.csv (aggregate only)")


if __name__ == "__main__":
    main()

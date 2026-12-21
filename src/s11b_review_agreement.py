"""Step 11b — Agreement between the author's blinded labels and the local LLM labels (aggregate output only).

Reads data_dir/review/llm_review_filled.csv and llm_review_key.csv (row-level, stay local).
Writes outputs/s11_review_agreement.csv and outputs/s11_review_agreement.json  (aggregates: safe to share;
they contain no complaint text). Single reviewer, so there is no inter-rater estimate; say so in the paper.

Usage:  python src/s11b_review_agreement.py
"""
from __future__ import annotations

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from common import fail, load_config, log, write_json

ORD = {"my_likely_resources": ("llm_likely_resources", {"0": 0, "1": 1, "2+": 2}),
       "my_esi_guess": ("llm_esi_guess", None)}
BIN = {"my_time_critical": "llm_time_critical", "my_trauma": "llm_trauma"}


def b(x):
    s = str(x).strip().lower()
    return {"true": True, "1": True, "yes": True, "false": False, "0": False, "no": False}.get(s)


def metrics(d: pd.DataFrame, tag: str) -> list[dict]:
    rows = []
    n = len(d)
    if n < 5:
        return [{"subset": tag, "variable": "all", "n": n, "note": "too few rows"}]
    x = d["my_body_system"].str.strip().str.lower()
    rows.append({"subset": tag, "variable": "body_system", "n": n, "agreement_pct": round(100 * (x == d["llm_body_system"]).mean(), 1),
                 "kappa": round(cohen_kappa_score(x, d["llm_body_system"]), 3)})
    for mine, theirs in BIN.items():
        a, c = d[mine].map(b), d[theirs].map(b)
        ok = a.notna() & c.notna()
        a, c = a[ok].astype(bool), c[ok].astype(bool)
        r = {"subset": tag, "variable": mine[3:], "n": int(ok.sum()), "agreement_pct": round(100 * (a == c).mean(), 1),
             "n_reviewer_true": int(a.sum()), "n_llm_true": int(c.sum())}
        r["kappa"] = round(cohen_kappa_score(a, c), 3) if a.nunique() > 1 and c.nunique() > 1 else None
        rows.append(r)
    for mine, (theirs, mp) in ORD.items():
        a = d[mine].astype(str).str.strip().map(mp) if mp else pd.to_numeric(d[mine], errors="coerce")
        c = d[theirs].map(mp) if mp else pd.to_numeric(d[theirs], errors="coerce")
        ok = a.notna() & c.notna()
        a, c = a[ok].astype(int), c[ok].astype(int)
        r = {"subset": tag, "variable": mine[3:], "n": int(ok.sum()), "agreement_pct": round(100 * (a == c).mean(), 1),
             "within_1_pct": round(100 * ((a - c).abs() <= 1).mean(), 1),
             "mean_llm_minus_reviewer": round(float((c - a).mean()), 2),
             "llm_higher_pct": round(100 * (c > a).mean(), 1), "llm_lower_pct": round(100 * (c < a).mean(), 1)}
        r["weighted_kappa"] = round(cohen_kappa_score(a, c, weights="quadratic"), 3) if a.nunique() > 1 and c.nunique() > 1 else None
        rows.append(r)
    return rows


def main() -> None:
    cfg = load_config()
    rv = cfg["derived_dir"] / "review"
    ff, kf = rv / "llm_review_filled.csv", rv / "llm_review_key.csv"
    if not ff.exists() or not kf.exists():
        fail(f"Need {ff.name} and {kf.name} in {rv}.")
    f, k = pd.read_csv(ff, dtype=str, encoding="utf-8-sig"), pd.read_csv(kf, dtype=str, encoding="utf-8-sig")
    d = k.merge(f.drop(columns=["cc_text"], errors="ignore"), on="review_id")
    need = ["my_body_system", "my_time_critical", "my_trauma", "my_likely_resources", "my_esi_guess"]
    done = d[need].replace("", pd.NA).notna().all(axis=1)
    log(f"{int(done.sum())} of {len(d)} rows fully labelled")
    d = d[done].copy()
    d["llm_body_system"] = d["llm_body_system"].str.strip().str.lower()
    rows = metrics(d, "all") + metrics(d[d["source"] == "direct"], "direct") + metrics(d[d["source"] == "borrowed"], "borrowed")
    out = cfg["output_dir"]
    pd.DataFrame(rows).to_csv(out / "s11_review_agreement.csv", index=False)
    write_json(out / "s11_review_agreement.json", {"n_reviewed": int(done.sum()), "n_sampled": int(len(k)),
               "reviewers": 1, "blinded_to_llm_labels": True, "note": "aggregate only; no complaint text"})
    log("Written: s11_review_agreement.csv / .json (aggregate, shareable)")


if __name__ == "__main__":
    main()

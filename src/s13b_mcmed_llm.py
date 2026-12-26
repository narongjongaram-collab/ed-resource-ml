"""Step 13b — Label and embed the MC-MED chief-complaint strings (localhost only; resumable).

The prompt, model, seed, and settings are those of step 05b, unchanged. Strings already labelled for MIMIC-IV-ED
reuse that label (same text, same prompt). No MC-MED text was used to develop the prompt.
Row-level output (never share): data_dir/derived/mcmed/llm/chunk_*.parquet, mcmed/embed.parquet
Aggregate output (safe to share): outputs/s13b_summary.json
Usage:  caffeinate -i python src/s13b_mcmed_llm.py
"""
from __future__ import annotations

import argparse
import re
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pandas as pd

from common import fail, load_config, log, write_json
from s05b_llm_cc import PROMPT_VERSION, label_batch
from s05c_embed_cc import embed
from s13a_mcmed_build import read_labels


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="http://127.0.0.1:11434")
    args = ap.parse_args()
    if not re.match(r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$", args.host):
        fail("Host must be localhost: credentialed data must not leave this computer (PhysioNet DUA).")
    cfg = load_config()
    md, seed = cfg["derived_dir"] / "mcmed", int(cfg["seed"])
    if not (md / "strings.parquet").exists():
        fail("Run step 13a first.")
    s = pd.read_parquet(md / "strings.parquet")
    e = np.vstack([np.asarray(embed(args.host, "nomic-embed-text", s["cc_text"].tolist()[i:i + 128]), dtype="float32")
                   for i in range(0, len(s), 128)])
    pd.DataFrame({"cc_text": s["cc_text"], "emb": list(e)}).to_parquet(md / "embed.parquet", index=False)
    log(f"Embedded {len(s):,} strings")
    ld = md / "llm"
    ld.mkdir(exist_ok=True)
    mimic = read_labels(cfg["derived_dir"], PROMPT_VERSION)
    if mimic is None:
        fail("No MIMIC-IV-ED labels found. Run step 05b first.")
    done = set(mimic["cc_text"])
    n_reused = int(s["cc_text"].isin(done).sum())
    for f in ld.glob("chunk_*.parquet"):
        d = pd.read_parquet(f)
        done |= set(d.loc[d["status"] == "ok", "cc_text"])
    todo = [t for t in s["cc_text"] if t not in done]
    log(f"{n_reused:,} strings reuse a label; {len(todo):,} to label")
    a = SimpleNamespace(host=args.host, model="qwen3:14b", timeout=300)
    k, t0 = len(list(ld.glob("chunk_*.parquet"))), time.time()
    for i in range(0, len(todo), 500):
        part = todo[i:i + 500]
        with ThreadPoolExecutor(max_workers=2) as ex:
            r = [x for b in ex.map(lambda b: label_batch(a, b, seed), [part[j:j + 10] for j in range(0, len(part), 10)]) for x in b]
        k += 1
        pd.DataFrame(r).to_parquet(ld / f"chunk_{k:05d}.parquet", index=False)
        n = i + len(part)
        log(f"  {n:,}/{len(todo):,}  (~{(time.time() - t0) / n * (len(todo) - n) / 3600:.1f} h left, "
            f"{sum(x['status'] != 'ok' for x in r)} failed)")
    new = [pd.read_parquet(f) for f in ld.glob("chunk_*.parquet")]
    ok = set(mimic["cc_text"]) | {t for d in new for t in d.loc[d["status"] == "ok", "cc_text"]}
    cov = s["cc_text"].isin(ok)
    write_json(cfg["output_dir"] / "s13b_summary.json", {
        "n_strings": len(s), "n_reused_from_mimic": n_reused, "n_labelled_for_mcmed": int(cov.sum()) - n_reused,
        "n_without_label": int((~cov).sum()), "pct_visits_with_label": round(100 * float(s.loc[cov, "n_visits"].sum() / s["n_visits"].sum()), 2)})
    log("Done. Next: python src/s13c_external_validation.py")


if __name__ == "__main__":
    main()

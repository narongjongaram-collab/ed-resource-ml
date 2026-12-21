"""Step 11a — Draw a random sample of chief-complaint strings for a blinded, local human review of the LLM labels.

Why: TRIPOD-LLM asks for human oversight / agreement for LLM-generated labels. One physician (the author)
labels ~100 strings WITHOUT seeing the LLM labels; step 11b then compares the two.

PhysioNet DUA: chief-complaint text is row-level data. Everything this script writes stays in
data_dir/review/ (outside OneDrive/iCloud) and must NEVER be uploaded, pasted into chat or sent to any AI service.
Only the aggregate file written by s11b (outputs/s11_review_agreement.csv) may be shared.

Usage (from the project folder, venv active):
    python src/s11a_review_sample.py                 # 80 directly labelled + 20 borrowed-label strings, seed 2026
Output (row-level, keep local):
    data_dir/review/llm_review_blank.csv   <- open this, fill the five "my_*" columns, save as llm_review_filled.csv
    data_dir/review/llm_review_key.csv     <- the LLM labels; do not open before you finish
    data_dir/review/INSTRUCTIONS.txt
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from common import connect, fail, load_config, log
from s05b_llm_cc import BODY, PROMPT_VERSION
from s07_matrix import load_chunks

INSTR = """BLINDED REVIEW OF CHIEF-COMPLAINT LABELS  (keep this file on this computer only)

Open llm_review_blank.csv in Numbers or Excel. For every row read cc_text (nurse text, adult emergency
department, abbreviated) and fill the five columns in the SAME way the instructions to the language model were
written. Do not open llm_review_key.csv until you have finished. Save as llm_review_filled.csv (CSV UTF-8).

my_body_system     one of: {body}
my_time_critical   TRUE only if the text suggests an immediate threat to life (arrest, unresponsive, not breathing,
                   severe respiratory distress, active seizure, stroke symptoms, ...); otherwise FALSE
my_trauma          TRUE if the complaint is an injury / trauma mechanism; otherwise FALSE
my_likely_resources how many DIFFERENT kinds of resources you expect the patient to need
                   (labs, imaging, IV/IM medication, ...): 0, 1 or 2+ (type exactly 0, 1 or 2+)
my_esi_guess       your Emergency Severity Index guess from the text alone, 1-5 (use 1 only for a life-saving
                   intervention, 2 for high risk; most adult patients are 2 or 3)
If the text is unclear use body_system = general_nonspecific. Use only the text; do not guess hidden details.
Aim for ~1 minute per row, no looking things up.
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm-tag", default=f"qwen3-14b-{PROMPT_VERSION}")
    ap.add_argument("--n-direct", type=int, default=80)
    ap.add_argument("--n-borrowed", type=int, default=20)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    cfg = load_config()
    dd = cfg["derived_dir"]
    lab = load_chunks(dd / "llm_cc" / args.llm_tag)
    if lab is None:
        fail(f"No LLM labels in {dd / 'llm_cc' / args.llm_tag}. Run step 05b first.")
    lab = lab[lab["status"] == "ok"].drop_duplicates("cc_text").set_index("cc_text")
    con = connect(cfg)
    # one row per stay of the analysis cohort; strings drawn in proportion to how often they occur (representative of stays)
    stays = con.execute(f"""SELECT f.cc_text FROM '{(dd / 'features.parquet').as_posix()}' f
                            WHERE f.cc_text IS NOT NULL AND LENGTH(TRIM(f.cc_text)) > 0""").df()
    rng = np.random.default_rng(args.seed)
    stays = stays.sample(frac=1.0, random_state=int(rng.integers(1 << 31))).reset_index(drop=True)
    stays["direct"] = stays["cc_text"].isin(lab.index)

    def take(sub: pd.DataFrame, n: int) -> list[str]:
        seen, out = set(), []
        for t in sub["cc_text"]:
            if t not in seen:
                seen.add(t)
                out.append(t)
                if len(out) == n:
                    break
        return out

    d = take(stays[stays["direct"]], args.n_direct)
    b = take(stays[~stays["direct"]], args.n_borrowed)
    if len(b) < args.n_borrowed:
        log(f"Only {len(b)} strings without a direct label were available (wanted {args.n_borrowed}).")
    rows = [(t, "direct") for t in d] + [(t, "borrowed") for t in b]
    rng.shuffle(rows)
    key = pd.DataFrame({"review_id": range(1, len(rows) + 1), "cc_text": [r[0] for r in rows],
                        "source": [r[1] for r in rows]})
    cols = ("body_system", "time_critical", "trauma", "likely_resources", "esi_guess")
    for c in cols:
        key[f"llm_{c}"] = key["cc_text"].map(lab[c])
    # borrowed strings: reproduce the step-07 rule (label of the most similar directly labelled string, cosine)
    key["nn_similarity"] = np.nan
    bi = key.index[key["source"] == "borrowed"]
    if len(bi):
        e = load_chunks(dd / "cc_embed")
        if e is None:
            fail("No embeddings found (step 05c); cannot reproduce borrowed labels.")
        e = e.drop_duplicates("cc_text").set_index("cc_text")
        E = pd.DataFrame(np.vstack(e["emb"].values).astype("float32"), index=e.index)
        E = E.div(np.maximum(np.linalg.norm(E.values, axis=1), 1e-9), axis=0)
        pool = [t for t in lab.index if t in E.index]
        q = [t for t in key.loc[bi, "cc_text"] if t in E.index]
        sims = E.loc[q].values @ E.loc[pool].values.T
        j, sv = sims.argmax(1), sims.max(1)
        for t, jj, ss in zip(q, j, sv):
            r = key.index[key["cc_text"] == t][0]
            for c in cols:
                key.at[r, f"llm_{c}"] = lab.at[pool[jj], c]
            key.at[r, "nn_similarity"] = float(ss)
    blank = key[["review_id", "cc_text"]].copy()
    for c in ("my_body_system", "my_time_critical", "my_trauma", "my_likely_resources", "my_esi_guess"):
        blank[c] = ""
    rv = dd / "review"
    rv.mkdir(exist_ok=True)
    blank.to_csv(rv / "llm_review_blank.csv", index=False, encoding="utf-8-sig")
    key.to_csv(rv / "llm_review_key.csv", index=False, encoding="utf-8-sig")
    (rv / "INSTRUCTIONS.txt").write_text(INSTR.format(body=", ".join(BODY)), encoding="utf-8")
    log(f"Wrote {len(blank)} rows ({len(d)} direct, {len(b)} borrowed) to {rv}")
    log("Fill llm_review_blank.csv, save as llm_review_filled.csv, then run: python src/s11b_review_agreement.py")


if __name__ == "__main__":
    main()

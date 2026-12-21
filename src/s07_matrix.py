"""Step 07 — Assemble the modelling matrix (targets, feature groups, splits).

Feature groups (for ablation: does the LLM add value?):
    base   structured triage data (age, sex, arrival mode, vitals, pain, time, prior visits, missing flags)
    bow    bag-of-words flags for the 200 commonest chief-complaint words (fit on TRAIN only)
    llm    local-LLM labels of the chief complaint (body system, time-critical, trauma,
           likely resources, ESI guess). Strings not labelled directly get the label of the nearest
           labelled string in embedding space (cosine); flagged by llm_nn and llm_sim.
    emb    32 principal components of the chief-complaint embedding (PCA fit on TRAIN only)
The nurse ESI is NEVER a feature. Subgroup columns (race_group, gender) are kept for fairness
tables but are not in any feature group.

Row-level output (never share): data_dir/derived/matrix.parquet, feature_groups.json
Aggregate outputs (safe to share), outputs/: s07_summary.json, s07_feature_groups.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import CountVectorizer

from common import connect, fail, load_config, log, write_json
from s05b_llm_cc import BODY, PROMPT_VERSION


def load_chunks(folder, cols=None):
    files = sorted(folder.glob("chunk_*.parquet"))
    return pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True) if files else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm-tag", default=f"qwen3-14b-{PROMPT_VERSION}")
    ap.add_argument("--n-pcs", type=int, default=32)
    ap.add_argument("--n-bow", type=int, default=200)
    ap.add_argument("--no-embed", action="store_true", help="skip embeddings (no PCA, no nearest-neighbour labels)")
    args = ap.parse_args()
    cfg = load_config()
    dd, out = cfg["derived_dir"], cfg["output_dir"]
    for f in ("features", "outcome", "critical", "split"):
        if not (dd / f"{f}.parquet").exists():
            fail(f"{f}.parquet not found.")
    con = connect(cfg)
    P = lambda f: f"'{(dd / f'{f}.parquet').as_posix()}'"  # noqa: E731
    df = con.execute(f"""
        SELECT f.*, o.res_class_primary, o.res_class_strict, o.res_class_liberal, o.n_res_primary,
               k.crit_24h, k.crit_48h, s.split, s.use_primary, s.est_year
        FROM {P('features')} f
        JOIN {P('outcome')} o USING (stay_id)
        JOIN {P('critical')} k USING (stay_id)
        JOIN {P('split')} s USING (stay_id)
        ORDER BY stay_id""").df()
    log(f"{len(df):,} stays loaded")
    is_train = (df["split"] == "train") & (df["use_primary"] == 1)

    # ---------------- LLM labels (direct + nearest neighbour) ---------------------------------
    lab = load_chunks(dd / "llm_cc" / args.llm_tag)
    if lab is None:
        fail(f"No LLM labels in {dd / 'llm_cc' / args.llm_tag}")
    lab = lab[lab["status"] == "ok"].drop_duplicates("cc_text").set_index("cc_text")
    uniq = pd.Index(df["cc_text"].unique())
    emb = None
    if not args.no_embed:
        e = load_chunks(dd / "cc_embed")
        if e is None:
            fail("No embeddings found. Run s05c_embed_cc.py (or use --no-embed).")
        e = e.drop_duplicates("cc_text").set_index("cc_text")
        emb = pd.DataFrame(np.vstack(e["emb"].values).astype("float32"), index=e.index)
        emb = emb.reindex(uniq)
        emb = emb.dropna()
        norm = emb.values / np.maximum(np.linalg.norm(emb.values, axis=1, keepdims=True), 1e-9)
        emb = pd.DataFrame(norm, index=emb.index)
    lab_u = lab.reindex(uniq)
    direct = lab_u["body_system"].notna()
    lab_u["llm_nn"], lab_u["llm_sim"] = 0, 1.0
    if emb is not None and (~direct).any():
        L_idx = [t for t in uniq[direct] if t in emb.index]
        U_idx = [t for t in uniq[~direct] if t in emb.index]
        Lm, Um = emb.loc[L_idx].values, emb.loc[U_idx].values
        best_i, best_s = np.zeros(len(U_idx), int), np.zeros(len(U_idx), "float32")
        for i in range(0, len(U_idx), 2000):
            sims = Um[i:i + 2000] @ Lm.T
            best_i[i:i + 2000], best_s[i:i + 2000] = sims.argmax(1), sims.max(1)
        src = lab.loc[[L_idx[j] for j in best_i]]
        for c in ["body_system", "time_critical", "trauma", "likely_resources", "esi_guess"]:
            lab_u.loc[U_idx, c] = src[c].values
        lab_u.loc[U_idx, "llm_nn"] = 1
        lab_u.loc[U_idx, "llm_sim"] = best_s
        lab_u.loc[[t for t in uniq[~direct] if t not in emb.index], "llm_sim"] = np.nan
    lab_u["llm_nn"] = lab_u["llm_nn"].astype(int)
    m = lab_u.reindex(df["cc_text"]).reset_index(drop=True)
    X = pd.DataFrame(index=df.index)
    for b in BODY:
        X[f"llm_body_{b}"] = (m["body_system"] == b).astype("float32")
    X["llm_time_critical"] = m["time_critical"].map({True: 1.0, False: 0.0})
    X["llm_trauma"] = m["trauma"].map({True: 1.0, False: 0.0})
    X["llm_likely_resources"] = m["likely_resources"].map({"0": 0.0, "1": 1.0, "2+": 2.0})
    X["llm_esi_guess"] = pd.to_numeric(m["esi_guess"], errors="coerce")
    X["llm_nn"] = m["llm_nn"].astype("float32")
    X["llm_sim"] = m["llm_sim"].astype("float32")
    llm_cols = list(X.columns)
    no_label = m["body_system"].isna().mean()

    # ---------------- embeddings -> PCA (train only) ------------------------------------------
    emb_cols, var_expl = [], None
    if emb is not None:
        tr_strings = pd.Index(df.loc[is_train, "cc_text"].unique()).intersection(emb.index)
        pca = PCA(n_components=args.n_pcs, random_state=int(cfg["seed"])).fit(emb.loc[tr_strings].values)
        var_expl = float(pca.explained_variance_ratio_.sum())
        pcs = pd.DataFrame(pca.transform(emb.values).astype("float32"), index=emb.index,
                           columns=[f"emb_pc{i + 1:02d}" for i in range(args.n_pcs)])
        pcs = pcs.reindex(df["cc_text"]).reset_index(drop=True)
        X = pd.concat([X, pcs], axis=1)
        emb_cols = list(pcs.columns)

    # ---------------- bag of words (train only) -------------------------------------------------
    cv = CountVectorizer(binary=True, max_features=args.n_bow, min_df=50,
                         token_pattern=r"[a-z][a-z/]+", lowercase=True)
    cv.fit(df.loc[is_train, "cc_text"])
    bow = pd.DataFrame(cv.transform(df["cc_text"]).toarray().astype("float32"),
                       columns=[f"bow_{w.replace('/', '_')}" for w in cv.get_feature_names_out()])
    X = pd.concat([X, bow], axis=1)
    bow_cols = list(bow.columns)

    # ---------------- base features -------------------------------------------------------------
    base = pd.DataFrame(index=df.index)
    num = ["age", "temperature", "heartrate", "resprate", "o2sat", "sbp", "dbp", "pain_num", "map",
           "shock_index", "pulse_pressure", "arrival_hour", "arrival_dow", "arrival_month",
           "cc_n_chars", "cc_n_words", "prior_ed_visits_365d", "prior_ed_visits_30d",
           "prior_admissions_365d", "days_since_last_ed", "prior_esi_min_365d", "prior_esi_mean_365d",
           "pain_text_flag"] + [c for c in df.columns if c.endswith("_missing")]
    for c in num:
        base[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
    base["gender_male"] = (df["gender"] == "M").astype("float32")
    for lv in sorted(df["arrival_transport"].dropna().unique()):
        base[f"arrival_{lv.lower().replace(' ', '_')}"] = (df["arrival_transport"] == lv).astype("float32")
    base_cols = list(base.columns)
    X = pd.concat([base, X], axis=1)

    groups = {"base": base_cols, "bow": bow_cols, "llm": llm_cols, "emb": emb_cols}
    sets = {"A_structured": ["base"], "B_plus_bow": ["base", "bow"], "C_plus_llm": ["base", "llm"],
            "D_plus_embedding": ["base", "emb"], "E_full": ["base", "bow", "llm", "emb"]}
    meta = {"feature_groups": groups, "feature_sets": sets}
    (dd / "feature_groups.json").write_text(json.dumps(meta, indent=1))
    write_json(out / "s07_feature_groups.json", {"n_per_group": {k: len(v) for k, v in groups.items()},
                                                  "feature_sets": sets, "names": groups})

    ids = df[["stay_id", "subject_id", "split", "use_primary", "est_year", "esi_nurse",
              "res_class_primary", "res_class_strict", "res_class_liberal", "crit_24h", "crit_48h",
              "race_group", "gender"]].copy()
    ids["in_esi3to5"] = (ids["esi_nurse"] >= 3).astype("int8")
    final = pd.concat([ids.reset_index(drop=True), X.reset_index(drop=True)], axis=1)
    dst = (dd / "matrix.parquet").as_posix()
    final.to_parquet(dst, compression="zstd", index=False)
    log(f"Row-level matrix written (do not share): {dst}  {final.shape}")

    write_json(out / "s07_summary.json", {
        "n_stays": int(len(df)), "n_features_total": int(X.shape[1]),
        "n_per_group": {k: len(v) for k, v in groups.items()},
        "llm_tag": args.llm_tag,
        "pct_stays_llm_direct_label": round(100 * float((m["llm_nn"] == 0).mean()), 2),
        "pct_stays_llm_nearest_neighbour": round(100 * float((m["llm_nn"] == 1).mean()), 2),
        "pct_stays_without_llm_label": round(100 * float(no_label), 3),
        "pca_variance_explained": var_expl,
        "n_train_primary": int(is_train.sum()),
    })
    log("Written: s07_summary.json, s07_feature_groups.json")


if __name__ == "__main__":
    main()

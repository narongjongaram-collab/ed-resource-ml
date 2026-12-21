"""Step 05a — Unique chief complaints and how many stays they cover.

The LLM prompts use only the chief-complaint text, so identical strings give identical answers.
Running the LLM once per distinct string (instead of once per stay) makes it feasible.

Row-level output (never share): data_dir/derived/cc_unique.parquet  (cc_text, n_stays, rank)
Aggregate output (safe to share): outputs/s05a_cc_coverage.csv  (no text, counts only)
"""
from __future__ import annotations

import pandas as pd

from common import connect, fail, load_config, log


def main() -> None:
    cfg = load_config()
    dd = cfg["derived_dir"]
    f = dd / "features.parquet"
    if not f.exists():
        fail("features.parquet not found. Run step 04 first.")
    con = connect(cfg)
    con.execute(f"""
        CREATE TEMP TABLE cc AS
        SELECT cc_text, COUNT(*) AS n_stays,
               ROW_NUMBER() OVER (ORDER BY COUNT(*) DESC, cc_text) AS rank
        FROM '{f.as_posix()}' WHERE cc_text IS NOT NULL AND cc_text <> ''
        GROUP BY cc_text""")
    dst = (dd / "cc_unique.parquet").as_posix()
    con.execute(f"COPY cc TO '{dst}' (FORMAT PARQUET, COMPRESSION ZSTD)")
    total_stays = con.execute(f"SELECT COUNT(*) FROM '{f.as_posix()}'").fetchone()[0]
    n_distinct = con.execute("SELECT COUNT(*) FROM cc").fetchone()[0]
    with_cc = con.execute("SELECT SUM(n_stays) FROM cc").fetchone()[0]
    log(f"Distinct chief-complaint strings: {n_distinct:,}  (stays with text: {with_cc:,} of {total_stays:,})")
    rows = []
    for k in [500, 1000, 2000, 5000, 10000, 20000, 30000, 50000, 100000, n_distinct]:
        k = min(k, n_distinct)
        cov = con.execute(f"SELECT SUM(n_stays) FROM cc WHERE rank <= {k}").fetchone()[0]
        rows.append({"top_k_strings": int(k), "stays_covered": int(cov),
                     "pct_of_all_stays": round(100 * cov / total_stays, 2)})
    pd.DataFrame(rows).drop_duplicates("top_k_strings").to_csv(
        cfg["output_dir"] / "s05a_cc_coverage.csv", index=False)
    log("Written: outputs/s05a_cc_coverage.csv")


if __name__ == "__main__":
    main()

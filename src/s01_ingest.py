"""Step 01 — Convert MIMIC .csv.gz files to Parquet with DuckDB.

Row-level output (never share): data/parquet/*.parquet
Aggregate output (safe to share): outputs/s01_ingest_summary.json
Re-running skips tables that already exist; delete a Parquet file to rebuild it.
"""
from __future__ import annotations

import time

from common import connect, fail, load_config, log, table_file, write_json

ED = ["edstays", "triage", "vitalsign", "diagnosis", "medrecon", "pyxis"]
HOSP = ["patients", "admissions", "d_labitems"]
HOSP_LARGE = ["labevents"]
NOTE = ["radiology", "radiology_detail"]

# Free-text note bodies are not needed for this study; drop them to save space.
DROP_COLS = {"radiology": ["text"]}


def convert(con, src, dst, drop=None):
    if dst.exists():
        log(f"  skip (exists): {dst.name}")
        return
    sel = "*" if not drop else f"* EXCLUDE ({', '.join(drop)})"
    t0 = time.time()
    tmp = dst.with_suffix(".parquet.tmp")
    con.execute(
        f"""COPY (SELECT {sel} FROM read_csv('{src.as_posix()}', header=true,
                  sample_size=-1, all_varchar=false))
            TO '{tmp.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 500000)"""
    )
    tmp.rename(dst)
    log(f"  {dst.name}: {time.time() - t0:.1f}s")


def main() -> None:
    cfg = load_config()
    con = connect(cfg)
    m = cfg["mimic"]

    jobs = [(m["ed_dir"], t) for t in ED] + [(m["hosp_dir"], t) for t in HOSP]
    if cfg["ingest"]["include_labevents"]:
        jobs += [(m["hosp_dir"], t) for t in HOSP_LARGE]
    if cfg["ingest"]["include_notes"]:
        jobs += [(m["note_dir"], t) for t in NOTE]

    summary = {}
    for folder, table in jobs:
        log(f"Converting {table} ...")
        dst = cfg["parquet_dir"] / f"{table}.parquet"
        src = table_file(folder, table)
        if src is None and not dst.exists():
            fail(f"{table}.csv(.gz) not found in {folder}. Run s00_check_env.py first.")
        convert(con, src, dst, DROP_COLS.get(table))
        n = con.execute(f"SELECT COUNT(*) FROM '{dst.as_posix()}'").fetchone()[0]
        cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM '{dst.as_posix()}'").fetchall()]
        summary[table] = {"rows": int(n), "columns": cols}

    out = cfg["output_dir"] / "s01_ingest_summary.json"
    write_json(out, summary)
    log(f"Done — row counts and column names written to {out}")


if __name__ == "__main__":
    main()

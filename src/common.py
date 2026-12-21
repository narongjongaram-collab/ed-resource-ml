"""Shared helpers: configuration, paths, DuckDB connection, logging."""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

import duckdb
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _resolve(p: str) -> Path:
    path = Path(p).expanduser()
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def load_config() -> dict:
    with open(PROJECT_ROOT / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for key in ("ed_dir", "hosp_dir", "note_dir"):
        cfg["mimic"][key] = Path(cfg["mimic"][key]).expanduser()
    cfg["data_dir"] = _resolve(cfg["data_dir"])
    cfg["output_dir"] = _resolve(cfg["output_dir"])
    if any(k in str(cfg["data_dir"]) for k in ("CloudStorage", "OneDrive", "Mobile Documents")):
        fail(f"data_dir is inside a cloud-synced folder: {cfg['data_dir']}. Move it outside "
             "OneDrive/iCloud (PhysioNet DUA).")
    cfg["parquet_dir"] = cfg["data_dir"] / "parquet"
    cfg["derived_dir"] = cfg["data_dir"] / "derived"
    for d in (cfg["data_dir"], cfg["output_dir"], cfg["parquet_dir"], cfg["derived_dir"]):
        d.mkdir(parents=True, exist_ok=True)
    return cfg


def connect(cfg: dict) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()  # in-memory; spills to temp dir if needed
    con.execute(f"SET memory_limit='{cfg['duckdb']['memory_limit']}'")
    con.execute(f"SET threads={int(cfg['duckdb']['threads'])}")
    tmp = cfg["data_dir"] / "duckdb_tmp"
    tmp.mkdir(exist_ok=True)
    con.execute(f"SET temp_directory='{tmp.as_posix()}'")
    con.execute("SET preserve_insertion_order=false")
    return con


def table_file(folder: Path, name: str) -> Path | None:
    """Return <folder>/<name>.csv.gz or <folder>/<name>.csv, whichever exists."""
    for ext in (".csv.gz", ".csv"):
        f = Path(folder) / f"{name}{ext}"
        if f.exists():
            return f
    return None


def pq(cfg: dict, name: str) -> str:
    """Path to a Parquet table as a SQL string literal."""
    return f"'{(cfg['parquet_dir'] / f'{name}.parquet').as_posix()}'"


def log(msg: str) -> None:
    ts = dt.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str, ensure_ascii=False), encoding="utf-8")


def fail(msg: str) -> None:
    print(f"\nERROR: {msg}", file=sys.stderr)
    sys.exit(1)

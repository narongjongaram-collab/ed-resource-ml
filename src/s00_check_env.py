"""Step 00 — Check environment, locate MIMIC files automatically, check disk encryption.

If the MIMIC folders in config.yaml do not contain the expected files, this script
searches your home folder for them and writes the folders it finds into config.yaml.
Only file NAMES are inspected; no data are read.

Output (safe to share): outputs/s00_env_report.json
"""
from __future__ import annotations

import importlib
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

from common import PROJECT_ROOT, fail, load_config, log, table_file, write_json

REQUIRED = {
    "ed_dir": ["edstays", "triage", "vitalsign", "diagnosis", "medrecon", "pyxis"],
    "hosp_dir": ["patients", "admissions", "labevents", "d_labitems"],
    "note_dir": ["radiology", "radiology_detail"],
}
# File that identifies each folder during the search, and the preferred dataset version.
MARKER = {"ed_dir": "edstays", "hosp_dir": "patients", "note_dir": "radiology_detail"}
PREFER = {"ed_dir": "2.2", "hosp_dir": "3.1", "note_dir": "2.2"}
CORE_PACKAGES = ["duckdb", "pandas", "pyarrow", "numpy", "yaml"]          # needed for steps 01-07
MODEL_PACKAGES = ["sklearn", "lightgbm", "xgboost", "shap", "optuna",    # needed from step 08
                  "statsmodels", "matplotlib"]
SKIP_DIRS = {"Library", "node_modules", "venvs", ".venv", "site-packages", "Applications",
             ".Trash", "Pictures", "Movies", "Music", ".cache", ".ollama", "open-webui"}


def folder_ok(folder: Path, key: str) -> bool:
    return all(table_file(folder, t) is not None for t in REQUIRED[key])


def search_home(max_depth: int = 7) -> dict[str, list[Path]]:
    """Walk the home folder (skipping system/cloud/app folders) and collect candidate folders."""
    home = Path.home()
    found: dict[str, list[Path]] = {k: [] for k in MARKER}
    targets = {f"{MARKER[k]}{ext}": k for k in MARKER for ext in (".csv.gz", ".csv")}
    for root, dirs, files in os.walk(home):
        depth = len(Path(root).relative_to(home).parts)
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".")
                   and depth < max_depth]
        for f in files:
            if f in targets:
                key = targets[f]
                if folder_ok(Path(root), key):
                    found[key].append(Path(root))
    return found


def pick(cands: list[Path], key: str) -> Path | None:
    if not cands:
        return None
    pref = [c for c in cands if PREFER[key] in str(c)]
    return sorted(pref or cands, key=lambda p: len(str(p)))[0]


def update_config(new_paths: dict[str, Path]) -> None:
    cfg_file = PROJECT_ROOT / "config.yaml"
    text = cfg_file.read_text(encoding="utf-8")
    home = str(Path.home())
    for key, path in new_paths.items():
        shown = str(path).replace(home, "~", 1)
        text = re.sub(rf'^(\s*{key}:\s*)"[^"]*"', lambda m: f'{m.group(1)}"{shown}"',
                      text, count=1, flags=re.M)
    cfg_file.write_text(text, encoding="utf-8")


def filevault_status() -> str:
    if platform.system() != "Darwin":
        return "not macOS"
    try:
        out = subprocess.run(["fdesetup", "status"], capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or out.stderr.strip()
    except Exception as exc:  # noqa: BLE001
        return f"unknown ({exc})"


def main() -> None:
    cfg = load_config()

    # 1. Locate MIMIC folders (search only if the configured ones are incomplete)
    bad = [k for k in REQUIRED if not folder_ok(cfg["mimic"][k], k)]
    if bad:
        log(f"Searching your home folder for MIMIC files ({', '.join(bad)}) — this can take a minute ...")
        found = search_home()
        updates, multiple = {}, {}
        for k in bad:
            choice = pick(found[k], k)
            if choice is None:
                continue
            updates[k] = choice
            if len(found[k]) > 1:
                multiple[k] = [str(p) for p in found[k]]
        if updates:
            update_config(updates)
            for k, p in updates.items():
                log(f"  {k}: {p}")
            for k, lst in multiple.items():
                log(f"  NOTE: several {k} candidates found; using the first. Others: {lst[1:]}")
            log("config.yaml updated.")
            cfg = load_config()

    # 2. Report
    report: dict = {"python": sys.version.split()[0], "platform": platform.platform(),
                    "machine": platform.machine(), "packages": {}, "mimic_dirs": {},
                    "files_mb": {}, "missing": []}
    report["package_errors"] = {}
    for p in CORE_PACKAGES + MODEL_PACKAGES:
        try:
            m = importlib.import_module(p)
            report["packages"][p] = getattr(m, "__version__", "ok")
        except Exception as exc:  # noqa: BLE001
            report["packages"][p] = "MISSING"
            report["package_errors"][p] = f"{type(exc).__name__}: {str(exc)[:300]}"

    home = str(Path.home())
    for key, tables in REQUIRED.items():
        folder = cfg["mimic"][key]
        report["mimic_dirs"][key] = str(folder).replace(home, "~", 1)
        if "CloudStorage" in str(folder) or "Mobile Documents" in str(folder):
            log(f"WARNING: {key} is inside a cloud-synced folder. PhysioNet DUA: move MIMIC data off the cloud.")
        for t in tables:
            f = table_file(folder, t)
            if f:
                report["files_mb"][f"{key}/{f.name}"] = round(f.stat().st_size / 1e6, 1)
            else:
                report["missing"].append(f"{key}/{t}")

    report["filevault"] = filevault_status()
    report["disk_free_gb"] = round(shutil.disk_usage(Path.home()).free / 1e9, 1)
    try:
        report["ram_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
    except (ValueError, OSError, AttributeError):
        report["ram_gb"] = "unknown"

    out = cfg["output_dir"] / "s00_env_report.json"
    write_json(out, report)

    log(f"Python {report['python']} on {report['machine']}, RAM {report['ram_gb']} GB, "
        f"free disk {report['disk_free_gb']} GB")
    log(f"FileVault: {report['filevault']}")
    missing_core = [k for k in CORE_PACKAGES if report["packages"][k] == "MISSING"]
    missing_model = [k for k in MODEL_PACKAGES if report["packages"][k] == "MISSING"]
    if missing_core:
        fail(f"Missing core packages: {missing_core}. Rerun: bash run_all.sh")
    if missing_model:
        log(f"WARNING: modeling packages not loadable yet: {missing_model} "
            "(not needed until step 08; details in outputs/s00_env_report.json)")
    if report["missing"]:
        fail("MIMIC files not found: " + ", ".join(report["missing"])
             + ". Report written to outputs/s00_env_report.json. Check the MIMIC paths in config.yaml and rerun this step.")
    if platform.system() == "Darwin" and "On" not in report["filevault"]:
        log("WARNING: FileVault does not appear to be On. The DUA requires encrypted storage.")
    log(f"OK — report written to {out}")


if __name__ == "__main__":
    main()

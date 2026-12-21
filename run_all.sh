#!/bin/bash
# One command for steps 00-02: set up Python 3.12 venv (outside OneDrive), install packages,
# locate MIMIC files, convert to Parquet, build the cohort.
# Usage:  bash run_all.sh
set -euo pipefail
cd "$(dirname "$0")"
VENV="$HOME/venvs/edml"

say() { printf "\n==> %s\n" "$*"; }

# 1. Find a supported Python (3.11-3.13). Python 3.14+ lacks wheels for some packages.
PY=""
for v in python3.12 python3.13 python3.11; do
  if command -v "$v" >/dev/null 2>&1; then PY="$v"; break; fi
  for p in /opt/homebrew/bin/$v /usr/local/bin/$v; do
    if [ -x "$p" ]; then PY="$p"; break 2; fi
  done
done
if [ -z "$PY" ]; then
  # No Homebrew needed: use uv (by Astral) to install Python 3.12 into your user folder.
  UV="$(command -v uv || true)"
  [ -z "$UV" ] && [ -x "$HOME/.local/bin/uv" ] && UV="$HOME/.local/bin/uv"
  if [ -z "$UV" ]; then
    say "Python 3.12 not found. Installing uv (official installer from astral.sh, no admin password) ..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    UV="$HOME/.local/bin/uv"
  fi
  say "Installing Python 3.12 with uv (one time, ~30 s) ..."
  "$UV" python install 3.12
  PY="$("$UV" python find 3.12)"
fi
say "Using $("$PY" --version) at $PY"

# 2. Create (or recreate) the venv if missing or built with another Python version
WANT="$("$PY" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')"
HAVE=""
if [ -x "$VENV/bin/python" ]; then
  HAVE="$("$VENV/bin/python" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')"
fi
if [ "$HAVE" != "$WANT" ]; then
  say "Creating virtual environment at $VENV (Python $WANT) ..."
  rm -rf "$VENV"
  "$PY" -m venv "$VENV"
fi

say "Installing packages (first time takes a few minutes) ..."
"$VENV/bin/python" -m pip install -q --disable-pip-version-check --upgrade pip
"$VENV/bin/python" -m pip install -q --disable-pip-version-check -r requirements.txt

# 3. Run the pipeline steps
cd src
say "Step 00: environment and MIMIC file check"
"$VENV/bin/python" s00_check_env.py
say "Step 01: convert to Parquet (labevents is the slowest; 5-20 min)"
"$VENV/bin/python" s01_ingest.py
say "Step 02: cohort and flowchart"
"$VENV/bin/python" s02_cohort.py

say "All done. Tell Claude: 'run_all finished' — Claude will read the outputs/ folder."

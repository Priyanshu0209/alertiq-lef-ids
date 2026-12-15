#!/usr/bin/env bash
# LEF-IDS one-click setup for Linux / macOS laptops
# Run:  bash setup_and_run.sh
set -e
cd "$(dirname "$0")"
echo "[1/5] Checking Python..."
python3 --version || { echo "Install Python 3.10+ first (https://www.python.org/downloads/)"; exit 1; }
echo "[2/5] Creating virtual environment (venv)..."
[ -d venv ] || python3 -m venv venv
source venv/bin/activate
echo "[3/5] Installing requirements (first time takes a few minutes)..."
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install pytest uvicorn
echo "[4/5] Running the full experiment suite..."
python run_experiments.py
echo "[5/5] Running tests..."
# PYTEST_DISABLE_PLUGIN_AUTOLOAD avoids conflicts with system pytest plugins
# (e.g. ROS launch_testing on Ubuntu machines with ROS installed).
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/ -q
echo
echo "============ SETUP + RUN COMPLETE ============"
echo "Results  : results/metrics.csv"
echo "Plots    : results/plots/"
echo "Report   : FINAL_PROJECT_REPORT.pdf"
echo "Dashboard: source venv/bin/activate && streamlit run dashboard.py"
echo "API      : source venv/bin/activate && uvicorn lef_ids.api:app --port 8000"

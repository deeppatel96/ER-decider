#!/usr/bin/env bash
# Reproduce every result and figure. Usage: bash scripts/run_all.sh [device]   (device: auto|cpu|mps|cuda)
# Needs data/raw from scripts/download_data.sh demo. Models already in results/ are reused, not retrained.
set -euo pipefail
cd "$(dirname "$0")/.."
DEV="${1:-auto}"
L=results/logs
mkdir -p "$L"
py() { python -u -m "$@" --device "$DEV"; }

# 1-2. synthetic (tier 1) and eICU (tier 2) in parallel
( py src.experiments.synthetic_core --sim easy > $L/synthetic_easy.log 2>&1
  py src.experiments.synthetic_core --sim hard > $L/synthetic_hard.log 2>&1 ) &
S=$!
py src.experiments.eicu_core > $L/eicu_core.log 2>&1 &
E=$!
wait $S $E

# 3. analyses on the trained models
py src.experiments.eig_calibration > $L/eig_calibration.log 2>&1
py src.experiments.eicu_eval       > $L/eicu_eval.log 2>&1
py src.experiments.conformal_stop  > $L/conformal_stop.log 2>&1
py src.experiments.static_baseline > $L/static_baseline.log 2>&1
py src.experiments.consistency_sweep > $L/consistency_sweep.log 2>&1
py src.experiments.export_demo     > $L/export_demo.log 2>&1

# 4. figures
for s in easy hard; do python -m src.experiments.fig_simulator --sim $s; python -m src.experiments.fig_synthetic_core --sim $s; done
python -m src.experiments.fig_eicu_data
python -m src.experiments.fig_eicu
python -m src.experiments.fig_eig_calibration
python -m src.experiments.fig_conformal
python -m src.experiments.fig_overview
python -m src.experiments.fig_eicu_walkthrough
python -m src.experiments.capacity_device --plot-only

# 5. leakage checks
python tests/test_leakage.py

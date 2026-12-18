# BEACON: Choosing Emergency Lab Tests with Bayes-consistent Expected-information Acquisition and CONformal Stopping

Which lab test to order next, and when to stop: sequential differential diagnosis with consistent information gain and conformal stopping.

Report: `report/main.pdf`.

A GRU reads vitals and lab results on a 30-minute grid and outputs a distribution over five acute
diagnoses. A class-conditional result head scores each lab panel by expected information gain (EIG)
per Medicare dollar using Bayes' rule (so EIG is never negative), a belief-consistency loss makes the
network update the same way when real results arrive, and a split-conformal rule decides when to stop.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/download_data.sh demo      # open eICU-CRD Demo 2.0.1 (+ MIMIC demos) into data/raw/
```

The synthetic simulators need no data. `data/` is git-ignored and must never be committed.

## Reproduce everything

```bash
bash scripts/run_all.sh [auto|cpu|mps|cuda]     # logs in results/logs/
cd report && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

`run_all.sh` trains (or reuses) all models, runs every analysis, redraws every figure and runs the
leakage tests (`tests/test_leakage.py`). Trained models in `results/*/models/` are reused; delete
them to retrain. A full retrain took about 4 h on an Apple M-series GPU (eICU dominates).
Device: `--device` flag or `NNDL_DEVICE` (default auto: cuda, then mps, then cpu).

| Step | Script (`src/experiments/`) | Output |
|---|---|---|
| Synthetic easy/hard: train softmax + evidential GRUs, all policies vs exact-Bayes oracle | `synthetic_core.py --sim easy\|hard` | `results/synthetic/<sim>/` |
| eICU: train, all policies, clinician replay, resolve matrix | `eicu_core.py` | `results/eicu/results.json` |
| Consistent vs naive EIG against exact EIG | `eig_calibration.py` | `results/eig_calibration/` |
| eICU bootstrap CIs, deep ensemble | `eicu_eval.py` | `results/eicu/eval.json` |
| Conformal stopping (honest vs reused threshold) | `conformal_stop.py` | `results/conformal/` |
| Static snapshot (Bingham-style) baseline | `static_baseline.py` | `results/static_baseline/` |
| Consistency-loss weight sweep (synthetic hard, seed 0) | `consistency_sweep.py` | `results/consistency/` |
| Interactive per-patient "next test" demo | `export_demo.py` | `results/demo/index.html` |
| Figures | `fig_*.py` | `results/figures/` |

Only `results/figures/` is in the repository; every other output above is created by `run_all.sh`.

After running, open `results/demo/index.html` in a browser for the demo (step through a patient, see the belief,
the conformal set and the ranked next tests with cost, EIG, coverage and per-diagnosis resolve).

## Report figures and tables

The JSON files below are written by `run_all.sh` (they are not committed).

| In report | Source |
|---|---|
| Fig. 1 method overview (schematic) | `results/figures/overview.pdf` (`fig_overview.py`) |
| Fig. 2 consistent vs naive EIG | `results/figures/eig_calibration.pdf` |
| Fig. 3 eICU policies | `results/figures/eicu_policies.pdf` |
| Fig. 4 conformal stopping | `results/figures/conformal_stopping.pdf` |
| Fig. 5 one eICU stay (appendix) | `results/figures/eicu_walkthrough.pdf` (`fig_eicu_walkthrough.py`) |
| Fig. 6 resolve scores (appendix) | `results/figures/eicu_resolve.pdf` (`fig_eicu.py`) |
| Table 1 related-work comparison | written by hand from the cited papers |
| Table 2 policies | `results/synthetic/hard/results.json`, `results/eicu/eval.json`, `results/static_baseline/results.json` |
| Table 3 consistency-loss weight (3 seeds) | `results/consistency/results_s{0,1,2}.json` (`consistency_sweep.py`) |

## Layout

```
src/data/        synthetic.py (simulators with exact posterior), eicu.py (cohort, labels, panels), common.py
src/models/      SeqDx GRU with softmax/evidential head, class-conditional and MDN result heads; ensemble
src/train.py     training loop (random order times, result-head NLL, belief-consistency loss)
src/acquire.py   EIG (Bayes-rule and naive), resolve/coverage, ordering policies
src/conformal.py split-conformal sets (LAC score)
src/experiments/ experiment and figure scripts (table above)
tests/           leakage tests: patient-disjoint splits, no future/unordered lab values, EIG uses no hidden values
report/          NeurIPS-format LaTeX report
results/figures/ report figures (tracked); run_all.sh also writes metrics, models and the demo under results/
```

## Data

| Dataset | Access | Use |
|---|---|---|
| eICU-CRD Demo 2.0.1 | open (ODbL) | real-data experiments: 953 labeled ED-to-ICU stays (819 patients) + 551 non-ED training stays |
| MIMIC-IV / MIMIC-IV-ED Demo 2.2 | open | pipeline prototyping only |
| MC-MED 1.0.1 | PhysioNet credentialed + DUA (pending) | future work (has lab order and result times) |

Labels: the highest-priority diagnosis entry of each stay is mapped to five classes by ICD code or
diagnosis text (rules in `src/data/eicu.py::diagnosis_class`, report Appendix A). Panel prices are
the 2026 Medicare prices in Table 1 of Bingham & Arussy (2026).

"""Figure for the tier-3 conformal stopping experiment (reads results/conformal/results.json).

conformal_stopping (one row; (b),(c) overlay synthetic hard and eICU)
  (a) coverage vs target, honest recalibration vs reusing the stopping threshold vs never stopping
  (b) the stopping trade-off: money spent vs prediction-set size as stopping gets more aggressive
  (c) mean set size over time without stopping (how fast the differential narrows)
Run: python -m src.experiments.fig_conformal
"""
import json
from pathlib import Path

import numpy as np

from src import viz

R = json.load(open(Path(__file__).resolve().parents[2] / "results" / "conformal" / "results.json"))
viz.setup()
plt = viz.plt
NAMES = {"synthetic_hard": "Synthetic (hard)", "eicu": "eICU (real)"}
METHODS = [("honest", "Stop, then recalibrate on split B (ours)", viz.SERIES[0], "o"),
           ("reuse", "Stop, reuse stopping threshold", viz.SERIES[1], "s"),
           ("no_stop", "Never stop (spend full budget)", viz.SERIES[2], "^")]

# One row: (a) coverage on synthetic hard (eICU numbers are in the text: its 62-stay test thirds make
# the error bars too wide to read); (b) and (c) overlay both datasets, told apart by line style.
DS_STYLE = {"synthetic_hard": dict(ls="-", marker="o", label="synthetic (hard)"),
            "eicu": dict(ls="--", marker="s", label="eICU")}
fig, axes = plt.subplots(1, 3, figsize=(12, 3.0))
r = R["synthetic_hard"]
ax = axes[0]
alphas = sorted(r["by_alpha"], key=float)
target = [1 - float(a) for a in alphas]
ax.plot([0.75, 1], [0.75, 1], color="#9e9e9e", lw=1, ls="--", label="Target")
for j, (k, lab, c, mk) in enumerate(METHODS):
    m = np.array([r["by_alpha"][a][k]["coverage"][0] for a in alphas])
    sd = np.array([r["by_alpha"][a][k]["coverage"][1] for a in alphas])
    x = np.array(target) + (j - 1) * 0.006
    ax.errorbar(x, m, yerr=sd, color=c, marker=mk, ms=6, lw=0, elinewidth=1.5, capsize=0, label=lab)
ax.set_xlim(0.76, 0.98); ax.set_ylim(0.7, 1.0)
ax.set_xlabel("target coverage (1 − α)"); ax.set_ylabel("coverage on held-out stays")
ax.set_title("(a) Coverage (synthetic hard)")
ax.legend(fontsize=7.5, loc="upper left")

ax = axes[1]
for ds, r in R.items():
    st = DS_STYLE[ds]
    sas = sorted(r["by_stop_alpha"], key=float)
    sp = [r["by_stop_alpha"][a]["honest"]["spend"][0] for a in sas]
    sz = [r["by_stop_alpha"][a]["honest"]["size"][0] for a in sas]
    ax.plot(sp, sz, color=viz.SERIES[0], ls=st["ls"], marker=st["marker"], ms=5, label=st["label"])
    for a, x_, y_ in zip(sas, sp, sz):
        if float(a) in (0.2, 0.4):
            ax.annotate(rf"$\alpha_{{stop}}$={float(a):g}", (x_, y_), textcoords="offset points",
                        xytext=(5, 4), fontsize=7.5, color=viz.TEXT2)
    ns = r["by_stop_alpha"][sas[0]]["no_stop"]
    ax.plot(ns["spend"][0], ns["size"][0], color=viz.SERIES[2], marker="^", ms=8, lw=0)
ax.margins(y=0.12)
ax.set_xlabel("mean $ spent per stay"); ax.set_ylabel("mean set size (classes)")
ax.set_title("(b) Stopping earlier: cheaper, larger sets")
ax.legend(fontsize=8, loc="lower left")

ax = axes[2]
for ds, r in R.items():
    st = DS_STYLE[ds]
    s_ = np.array(r["size_by_step"])
    hours = (np.arange(len(s_)) + 1) * 0.5
    ax.plot(hours, s_, color=viz.SERIES[0], ls=st["ls"], marker=st["marker"], ms=3, label=st["label"])
ax.set_ylim(1, 5)
ax.set_xlabel("hours since arrival"); ax.set_ylabel("mean set size (α = 0.1)")
ax.set_title("(c) Set size over time (no stopping)")
ax.legend(fontsize=8, loc="lower left")

fig.tight_layout()
print(viz.save(fig, "conformal_stopping"))

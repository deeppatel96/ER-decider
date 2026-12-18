"""Figure: is the model's EIG trustworthy? (reads results/eig_calibration/)

(a) synthetic: model EIG vs exact EIG, binned (consistent vs naive what-if scoring)
(b) how often each scorer reports impossible negative EIG, and its belief drift
(c) synthetic: information actually removed by a result: exact Bayes vs Bayes-rule update vs GRU update
Run: python -m src.experiments.fig_eig_calibration
"""
import json
from pathlib import Path

import numpy as np

from src import viz

D = Path(__file__).resolve().parents[2] / "results" / "eig_calibration"
S = json.load(open(D / "summary.json"))
syn = dict(np.load(D / "synthetic_hard.npz"))
viz.setup()
plt = viz.plt
C_B, C_N = viz.SERIES[0], viz.SERIES[1]

fig, axes = plt.subplots(1, 3, figsize=(8.2, 2.8))
ax = axes[0]
edges = np.quantile(syn["true"], np.linspace(0, 1, 11))
mid = np.digitize(syn["true"], edges[1:-1])
xs = np.array([syn["true"][mid == b].mean() for b in range(10)])
lim = max(xs.max(), 0.01) * 1.1
ax.plot([0, lim], [0, lim], color="#9e9e9e", ls="--", lw=1, label="perfect")
for key, lab, c, mk in [("eig_bayes", "consistent (Bayes rule, ours)", C_B, "o"), ("eig_naive", "naive what-if", C_N, "s")]:
    ys = np.array([syn[key][mid == b].mean() for b in range(10)])
    r = S["synthetic_hard"][key.split("_")[1]]["corr_true"]
    ax.plot(xs, ys, color=c, marker=mk, ms=5, label=f"{lab.split(' (')[0].replace('naive what-if', 'naive')} (r={r:.2f})")
ax.set_xlabel("exact EIG (nats), decile mean"); ax.set_ylabel("model EIG (nats)")
ax.set_title("(a) Model vs exact EIG")
ax.legend(fontsize=7.5, loc="upper left", handletextpad=0.3); ax.set_ylim(-0.01, 0.36)

ax = axes[1]
groups = [("Synthetic", "synthetic_hard"), ("eICU", "eicu")]
w = 0.36
x = np.arange(len(groups))
for j, (s, lab, c) in enumerate([("bayes", "consistent (ours)", C_B), ("naive", "naive what-if", C_N)]):
    v = [S[g][s]["frac_negative"] * 100 for _, g in groups]
    bars = ax.bar(x + (j - 0.5) * w, v, w * 0.92, color=c, label=lab)
    for b_, val in zip(bars, v):
        ax.text(b_.get_x() + b_.get_width() / 2, val + 0.6, f"{val:.0f}%", ha="center", fontsize=9, color=viz.TEXT)
ax.set_xticks(x, [g for g, _ in groups])
ax.set_ylabel("% of estimates with EIG < 0")
ax.set_title("(b) Negative EIG estimates")
ax.set_ylim(0, 48)
ax.legend(fontsize=7.5, loc="upper left")
ax.grid(axis="x", visible=False)

ax = axes[2]
u = S["synthetic_hard"]["update_check"]
names = ["exact Bayes", "Bayes-rule update\n(class-cond. head)", "GRU's own update"]
vals = [u["dH_exact"], u["dH_bayes_update"], u["dH_gru"]]
kls = [None, u["kl_bayes_update"], u["kl_gru"]]
cols = ["#9e9e9e", C_B, viz.SERIES[2]]
bars = ax.barh(names[::-1], vals[::-1], color=cols[::-1], height=0.6)
for b_, v, k in zip(bars, vals[::-1], kls[::-1]):
    txt = f"{v:.3f}" + ("" if k is None else f"\nKL to exact {k:.3f}")
    ax.text(v + 0.002, b_.get_y() + b_.get_height() / 2, txt, va="center", fontsize=9, color=viz.TEXT)
ax.set_xlim(0, max(vals) * 1.55)
ax.set_xlabel("uncertainty removed by one result (nats)")
ax.set_title("(c) Uncertainty removed per result")
ax.grid(axis="y", visible=False)

fig.tight_layout()
print(viz.save(fig, "eig_calibration"))

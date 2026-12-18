"""Figure: what the synthetic simulator looks like (ground truth for later experiments).

(a) class-conditional lab means -> which test points to which diagnosis
(b) Bayes-optimal accuracy over time under different information
(c) value of each test at arrival: expected information gain and information per dollar
Run: python -m src.experiments.fig_simulator --sim easy|hard
"""
import argparse

import numpy as np

from src import viz
from src.data import synthetic

ap = argparse.ArgumentParser()
ap.add_argument("--sim", default="easy", choices=["easy", "hard"])
SIM = ap.parse_args().sim
S = synthetic.get(SIM)
viz.setup()
plt = viz.plt

d = S.sample(20000, seed=0)
y, labs = d["y"], d["labs"]
vl = S.vital_loglik_cum(d["vitals"])
none = np.zeros((len(y), S.L), bool)
allm = np.ones_like(none)

fig, axes = plt.subplots(1, 3, figsize=(13, 3.6 if S.C == S.K else 4.6), gridspec_kw={"width_ratios": [1.35, 1, 1]})

# (a) heatmap: classes x labs, diverging around 0 (no shift from a "healthy" patient)
ax = axes[0]
lim = np.abs(S.MU_LAB).max()
im = ax.imshow(S.MU_LAB, cmap=viz.DIVERGING, vmin=-lim, vmax=lim, aspect="auto")
row_names = S.SUBTYPE_NAMES
ax.set_xticks(range(S.L), S.LABS, rotation=60, ha="right")
ax.set_yticks(range(S.C), row_names)
ax.grid(False)
for p, (name, cost, feats) in enumerate(S.PANELS):           # panel brackets on top
    idx = np.where(S.PANEL_OF_LAB == p)[0]
    short = {"Lactate": "Lac", "Troponin": "Trop"}.get(name, name)
    ax.annotate(f"{short}\n${cost:.0f}", xy=((idx[0] + idx[-1]) / 2, -0.65), ha="center",
                va="bottom", fontsize=7, color=viz.TEXT2, annotation_clip=False)
    if p:
        ax.axvline(idx[0] - 0.5, color="white", lw=2)
for k in range(S.C):
    for l in range(S.L):
        if abs(S.MU_LAB[k, l]) >= 1.0:
            ax.text(l, k, f"{S.MU_LAB[k, l]:+.1f}", ha="center", va="center", fontsize=7,
                    color="white")
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
cb.set_label("mean shift (SD)", color=viz.TEXT2)
ax.set_title("(a) What each lab says about each diagnosis" + ("" if S.C == S.K else " subtype"), pad=26)

# (b) Bayes accuracy over time
ax = axes[1]
t_h = (np.arange(S.T_STEPS) + 1) * 0.5
regimes = [("vitals only", none), ("vitals + all labs", allm)]
for i, (name, m) in enumerate(regimes):
    acc = [(S.posterior(vl[:, t], labs, m).argmax(1) == y).mean() for t in range(S.T_STEPS)]
    ax.plot(t_h, acc, color=viz.SERIES[i], marker="o", ms=4)
    ax.text(t_h[-1] + 0.1, acc[-1], name, va="center", fontsize=8, color=viz.TEXT)
ax.axhline(S.PRIOR.max(), color=viz.TEXT2, lw=1, ls="--")
ax.text(8.1, S.PRIOR.max() + 0.015, "guess most common", ha="right", fontsize=7, color=viz.TEXT2)
ax.set_xlim(0.3, 8.2)
ax.set_ylim(0.3, 1)
ax.set_xlabel("hours since arrival")
ax.set_ylabel("accuracy of exact Bayes posterior")
ax.set_title("(b) Time and tests both help; a ceiling remains")

# (c) EIG at arrival and EIG per dollar (two separate scales -> two bar groups, no dual axis)
ax = axes[2]
rng = np.random.default_rng(0)
n = 4000
eig = np.array([S.true_eig(vl[:n, 0], labs[:n], none[:n], p, 64, rng).mean() for p in range(S.P)])
per_dollar = eig / S.PANEL_COST * 100
order = np.argsort(per_dollar)
names = [S.PANELS[p][0] for p in order]
yy = np.arange(S.P)
ax.barh(yy, per_dollar[order], color=viz.SERIES[0], height=0.6)
for i, p in enumerate(order):
    ax.text(per_dollar[p] + 0.05, i, f"{per_dollar[p]:.2f}  (EIG {eig[p]:.2f}, ${S.PANEL_COST[p]:.0f})",
            va="center", fontsize=7, color=viz.TEXT2)
ax.set_yticks(yy, names)
ax.set_xlabel("information per $100 (nats)")
ax.set_xlim(0, per_dollar.max() * 1.9)
ax.grid(axis="y", visible=False)
ax.set_title("(c) Value of each test at arrival")

fig.tight_layout()
print(viz.save(fig, f"sim_{SIM}_overview"))

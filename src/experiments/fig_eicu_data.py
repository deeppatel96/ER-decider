"""Figure: the real-data cohort (eICU-CRD Demo, ED -> ICU).

(a) diagnosis counts, and how often each pair of diagnoses co-occurs (labels are not exclusive)
(b) which test panels clinicians actually ordered in the first 6 h, and their price
(c) when results arrived, and how often vitals were recorded, over the first 6 h
Run: python -m src.experiments.fig_eicu_data
"""
import numpy as np

from src import viz
from src.data import eicu as E

viz.setup()
plt = viz.plt
d = E.load()
d = {k: v[d["is_ed"]] for k, v in d.items()}     # profile the ED cohort only
K, names = len(E.CLASSES), [c.replace("_", " ") for c in E.CLASSES]
hours = (np.arange(E.T_STEPS) + 1) * 0.5

fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8), gridspec_kw={"width_ratios": [1.1, 1, 1]})

# (a) co-occurrence: share of stays of class i (row, assigned label) that also carry diagnosis j
ax = axes[0]
co = np.array([[d["y_multi"][d["y"] == i, j].mean() for j in range(K)] for i in range(K)])
im = ax.imshow(co, cmap=viz.SEQUENTIAL, vmin=0, vmax=1)
ax.set_xticks(range(K), names, rotation=35, ha="right")
counts = np.bincount(d["y"], minlength=K)
ax.set_yticks(range(K), [f"{n}  (n={c})" for n, c in zip(names, counts)])
ax.grid(False)
for i in range(K):
    for j in range(K):
        ax.text(j, i, f"{co[i, j]:.0%}", ha="center", va="center", fontsize=7,
                color="white" if co[i, j] > 0.55 else viz.TEXT)
ax.set_xlabel("also has this diagnosis coded")
ax.set_title("(a) Assigned label vs. other coded diagnoses")

# (b) panel availability (ordered within 6 h) vs price
ax = axes[1]
avail = d["available"].mean(0)
order = np.argsort(avail)
yy = np.arange(len(E.PANELS))
ax.barh(yy, avail[order], color=viz.SERIES[0], height=0.6)
for i, p in enumerate(order):
    ax.text(avail[p] + 0.01, i, f"{avail[p]:.0%}  (${E.PANEL_COST[p]:.2f})", va="center", fontsize=7.5,
            color=viz.TEXT2)
ax.set_yticks(yy, [E.PANELS[p][0] for p in order])
ax.set_xlim(0, 1.25)
ax.set_xlabel("share of stays with the panel measured in first 6 h")
ax.grid(axis="y", visible=False)
ax.set_title("(b) What clinicians ordered (and its price)")

# (c) timing: share of all ordered panels resulted by each step; vitals recorded per step
ax = axes[2]
rt = d["clin_reveal_t"][d["available"]]
cum = np.array([(rt <= t).mean() for t in range(E.T_STEPS)])
vit = d["vital_observed"].any(2).mean(0)
ax.plot(hours, cum, color=viz.SERIES[0], marker="o", ms=3)
ax.text(hours[-1] + 0.1, cum[-1], "labs resulted\n(cumulative)", fontsize=7.5, va="center")
ax.plot(hours, vit, color=viz.SERIES[1], marker="o", ms=3)
ax.text(hours[-1] + 0.1, vit[-1], "any vital sign\nrecorded in step", fontsize=7.5, va="center")
ax.set_xlim(0.3, 8.0)
ax.set_ylim(0, 1.05)
ax.set_xlabel("hours since first record (arrival proxy)")
ax.set_ylabel("share")
ax.set_title("(c) Results come early; vitals are sparse")

fig.text(0.01, -0.04, f"eICU-CRD Demo: {len(d['y'])} ICU stays admitted from the ED ({len(set(d['patient_id']))} patients), "
         "labels from ICD-9 codes / diagnosis strings (primary diagnosis wins).", fontsize=7.5, color=viz.TEXT2)
fig.tight_layout()
print(viz.save(fig, "eicu_data"))

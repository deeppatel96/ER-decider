"""Figures for the tier-2 eICU experiment (reads results/eicu/results.json).

eicu_models   : softmax vs evidential GRU over time with the clinicians' real order times
eicu_policies : macro-F1 / AUROC vs money spent per ordering policy; clinicians as a reference point
eicu_resolve  : which test separates which diagnosis (model estimate), with price
Run: python -m src.experiments.fig_eicu
"""
import argparse
import json

import numpy as np

from src import viz
from src.data import eicu as E
from src.experiments.eicu_core import out_dir

ap = argparse.ArgumentParser()
ap.add_argument("--clin-mix", type=float, default=0.0)
CM = ap.parse_args().clin_mix
OUT = out_dir(CM)
TAG = "" if CM == 0 else f"_cm{CM:g}"
viz.setup()
plt = viz.plt
R = json.load(open(OUT / "results.json"))
HOURS = (np.arange(E.T_STEPS) + 1) * 0.5
NICE = {"softmax": "Softmax GRU", "evidential": "Evidential GRU", "clinician": "Clinicians (actual orders)",
        "random": "Random", "cheapest": "Cheapest first", "fixed": "Fixed clinical order",
        "eig": "EIG (ignores cost)", "eig_cost": "EIG per $ (ours)", "eig_cost_naive": "EIG per $ (naive what-if)", "vitals_only": "Vitals only"}
heads = ["softmax", "evidential"]

# ---------------- models over time -----------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(12, 3.3))
for ax, metric, title in [(axes[0], "macro_auroc", "(a) Macro-AUROC"), (axes[1], "macro_f1", "(b) Macro-F1"),
                          (axes[2], "ece", "(c) Calibration error (ECE)")]:
    for i, h in enumerate(heads):
        runs = np.array([[r.get(metric, np.nan) for r in R["passive"][k]] for k in R["passive"] if k.startswith(h)])
        m, sd = np.nanmean(runs, 0), np.nanstd(runs, 0)
        ax.plot(HOURS, m, color=viz.SERIES[i], marker="o", ms=3, label=NICE[h])
        ax.fill_between(HOURS, m - sd, m + sd, color=viz.SERIES[i], alpha=0.18, lw=0)
    ax.set_title(title)
    ax.set_xlabel("hours since arrival")
axes[0].axhline(0.5, color=viz.TEXT2, lw=1, ls=":")
axes[0].text(HOURS[0], 0.505, "chance", ha="left", fontsize=7, color=viz.TEXT2)
axes[0].legend(fontsize=8, loc="center right")
fig.text(0.5, -0.04, f"eICU test split ({int((E.load()['split'] == 2).sum())} stays), tests revealed when clinicians actually got them; "
         "band = ±1 SD over 5 seeds.", ha="center", fontsize=7.5, color=viz.TEXT2)
fig.tight_layout()
print(viz.save(fig, f"eicu_models{TAG}"))

# ---------------- policies ------------------------------------------------------------------------
pols = ["random", "cheapest", "fixed", "eig", "eig_cost", "eig_cost_naive"]
colors = {p: viz.SERIES[i] for i, p in enumerate(pols)}
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), gridspec_kw={"width_ratios": [1, 1.2]})
for ax, metric, ylab in [(axes[0], "macro_auroc", "macro-AUROC at 6 h")]:
    act = [r for r in R["active"] if r["head"] == "softmax"]
    v0 = [r[metric] for r in act if r["policy"] == "vitals_only"]
    for p in pols:
        xs, ys, es = [0.0], [np.mean(v0)], [np.std(v0)]
        for b in sorted({r["budget"] for r in act if r["policy"] == p}):
            rs = [r[metric] for r in act if r["policy"] == p and r["budget"] == b]
            xs.append(np.mean([r["spent"] for r in act if r["policy"] == p and r["budget"] == b]))
            ys.append(np.mean(rs))
            es.append(np.std(rs))
        ax.errorbar(xs, ys, yerr=es, color=colors[p], marker="o", ms=4, capsize=2, lw=2, label=NICE[p])
    cl = [r for r in act if r["policy"] == "clinician"]
    ax.errorbar(np.mean([r["spent"] for r in cl]), np.mean([r[metric] for r in cl]),
                yerr=np.std([r[metric] for r in cl]), color=viz.TEXT, marker="*", ms=12, capsize=2, ls="none",
                label=NICE["clinician"])
    ax.set_xlabel("mean $ spent per patient")
    ax.set_ylabel(ylab)
axes[0].set_title("(a) Ranking quality per dollar")
axes[0].set_ylim(0.56, 0.80)
axes[0].legend(fontsize=7.5, loc="lower right", ncol=1)

ax = axes[1]
B = 30
act = [r for r in R["active"] if r["head"] == "softmax"]
rows = pols + ["clinician"]
freq = np.array([np.mean([r["panel_freq"] for r in act if r["policy"] == p and
                          (r["budget"] == B or p == "clinician")], 0) for p in rows])
im = ax.imshow(freq, cmap=viz.SEQUENTIAL, vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(len(E.PANELS)), [f"{ {'Lactate': 'Lac', 'Troponin': 'Trop'}.get(n, n)}\n${c:.0f}" for n, c, _ in E.PANELS], fontsize=8.5)
ax.set_yticks(range(len(rows)), [NICE[p].replace(" (", "\n(") for p in rows], fontsize=8.5)
ax.grid(False)
for i in range(len(rows)):
    for j in range(len(E.PANELS)):
        ax.text(j, i, f"{freq[i, j]:.0%}", ha="center", va="center", fontsize=8,
                color="white" if freq[i, j] > 0.55 else viz.TEXT)
ax.set_title(f"(b) Share of patients given each test (${B} budget)")
fig.tight_layout()
print(viz.save(fig, f"eicu_policies{TAG}"))

# ---------------- resolve heatmap ------------------------------------------------------------------
res = np.mean([np.array(v["resolve"]) for k, v in R["resolve"].items() if k.startswith("softmax")], 0)  # [P,K]
fig, ax = plt.subplots(figsize=(7.2, 3.8))
im = ax.imshow(res, cmap=viz.SEQUENTIAL, aspect="auto", vmin=0)
ax.set_yticks(range(len(E.PANELS)), [f"{n}  (${c:.2f})" for n, c, _ in E.PANELS])
ax.set_xticks(range(len(E.CLASSES)), [c.replace("_", " ") for c in E.CLASSES], rotation=20, ha="right")
ax.grid(False)
for i in range(res.shape[0]):
    for j in range(res.shape[1]):
        ax.text(j, i, f"{res[i, j]:.3f}", ha="center", va="center", fontsize=7,
                color="white" if res[i, j] > res.max() * 0.55 else viz.TEXT)
cb = fig.colorbar(im, ax=ax, fraction=0.04)
cb.set_label("info gain about 'this diagnosis or not' (nats)", color=viz.TEXT2, fontsize=7.5)
ax.set_title("Which test separates which diagnosis (model estimate at arrival)")
fig.text(0.01, -0.03, "One-vs-rest expected information gain from the GRU's class-conditional result head (Bayes' rule), averaged over "
         "eICU test stays and 5 seeds.", fontsize=7.5, color=viz.TEXT2)
fig.tight_layout()
print(viz.save(fig, f"eicu_resolve{TAG}"))

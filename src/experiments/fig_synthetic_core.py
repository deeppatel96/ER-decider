"""Figures for the tier-1 synthetic experiment (reads results/synthetic/results.json).

fig 1 synth_model_vs_bayes : softmax vs evidential GRU vs exact Bayes, over time
fig 2 synth_policies       : accuracy vs money spent, accuracy over time, what each policy buys
fig 3 synth_walkthrough    : one patient, posterior over time as the EIG/$ policy orders tests
Run: python -m src.experiments.fig_synthetic_core --sim easy|hard
"""
import argparse
import json

import numpy as np
import torch

from src import viz
from src.acquire import run_episodes
from src.experiments.synthetic_core import setup
from src.models.seqdx import SeqDx

ap = argparse.ArgumentParser()
ap.add_argument("--sim", default="easy", choices=["easy", "hard"])
SIM = ap.parse_args().sim
S, OUT, META = setup(SIM)
viz.setup()
plt = viz.plt
R = json.load(open(OUT / "results.json"))
HOURS = (np.arange(S.T_STEPS) + 1) * 0.5
NICE = {"softmax": "Softmax GRU", "evidential": "Evidential GRU", "bayes": "Exact Bayes",
        "random": "Random", "cheapest": "Cheapest first", "fixed": "Fixed clinical order",
        "eig": "EIG (ignores cost)", "eig_cost": "EIG per $ (ours)", "eig_cost_naive": "EIG per $ (naive what-if)", "oracle_eig_cost": "Oracle EIG per $",
        "vitals_only": "Vitals only"}


def seed_band(key, metric, head):
    runs = [R["passive"][k] for k in R["passive"] if k.startswith(head)]
    a = np.array([[r[metric] for r in run] for run in runs])
    return a.mean(0), a.min(0), a.max(0)


# ---------------- fig 1: model vs Bayes ------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(12, 3.3))
for ax, metric, title, ylab in [
        (axes[0], "acc", "(a) Accuracy over time", "accuracy"),
        (axes[1], "kl_to_bayes", "(b) Distance from the exact answer", "KL(Bayes ‖ model), nats"),
        (axes[2], "ece", "(c) Calibration error", "ECE (lower = better)")]:
    if metric != "kl_to_bayes":
        b = np.array([r["bayes"][metric] for r in next(iter(R["passive"].values()))])
        ax.plot(HOURS, b, color=viz.TEXT2, ls="--", lw=1.5)
        ax.text(HOURS[-1] + 0.1, b[-1], "Exact Bayes", fontsize=8, va="center", color=viz.TEXT2)
    for i, head in enumerate(["softmax", "evidential"]):
        m, lo, hi = seed_band(None, metric, head)
        ax.plot(HOURS, m, color=viz.SERIES[i], marker="o", ms=3)
        ax.fill_between(HOURS, lo, hi, color=viz.SERIES[i], alpha=0.18, lw=0)
    ax.set_title(title)
    ax.set_xlabel("hours since arrival")
    ax.set_ylabel(ylab)
    ax.set_xlim(0.3, 7.6)
handles = [plt.Line2D([], [], color=viz.SERIES[i], marker="o", ms=4, label=NICE[h])
           for i, h in enumerate(["softmax", "evidential"])]
handles.append(plt.Line2D([], [], color=viz.TEXT2, ls="--", label="Exact Bayes (ground truth)"))
fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.07))
fig.text(0.5, -0.04, "Tests ordered at random times (60% of panels per stay); shaded = range over 3 seeds; "
         "2,000 synthetic test stays.", ha="center", fontsize=7.5, color=viz.TEXT2)
fig.tight_layout()
print(viz.save(fig, f"synth_{SIM}_model_vs_bayes"))

# ---------------- fig 2: policies -------------------------------------------------------------
act = [r for r in R["active"] if r["head"] == "softmax"]
pols = ["random", "cheapest", "fixed", "eig", "eig_cost", "eig_cost_naive", "oracle_eig_cost"]
colors = {p: viz.SERIES[i] for i, p in enumerate(pols)}
v0 = np.mean([r["acc"] for r in act if r["policy"] == "vitals_only"])

fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), gridspec_kw={"width_ratios": [1.15, 1, 1.05]})
ax = axes[0]
for p in pols:
    xs, ys = [0.0], [v0]
    for b in sorted({r["budget"] for r in act if r["policy"] == p}):
        rs = [r for r in act if r["policy"] == p and r["budget"] == b]
        xs.append(np.mean([r["spent"] for r in rs]))
        ys.append(np.mean([r["acc"] for r in rs]))
    ls = "--" if p == "oracle_eig_cost" else "-"
    ax.plot(xs, ys, color=colors[p], marker="o", ms=4, ls=ls, label=NICE[p])
ax.set_xlabel("mean $ spent per patient")
ax.set_ylabel("accuracy at 6 h")
ax.set_title("(a) Accuracy per dollar")
ax.legend(fontsize=7.5, loc="lower right")

ax = axes[1]
B = 30
for p in pols:
    rs = [r for r in act if r["policy"] == p and r["budget"] == B]
    a = np.mean([r["acc_t"] for r in rs], 0)
    ax.plot(HOURS, a, color=colors[p], ls="--" if p == "oracle_eig_cost" else "-")
a0 = np.mean([r["acc_t"] for r in act if r["policy"] == "vitals_only"], 0)
ax.plot(HOURS, a0, color=viz.TEXT2, lw=1, ls=":")
ax.text(HOURS[-1] + 0.1, a0[-1], "vitals only", fontsize=7, color=viz.TEXT2, va="center")
ax.set_xlim(0.3, 7.8)
ax.set_xlabel("hours since arrival")
ax.set_ylabel("accuracy")
ax.set_title(f"(b) Accuracy over time (budget ${B})")

ax = axes[2]
freq = np.array([np.mean([r["panel_freq"] for r in act if r["policy"] == p and r["budget"] == B], 0)
                 for p in pols])
im = ax.imshow(freq, cmap=viz.SEQUENTIAL, vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(S.P), [f"{n}\n${c:.0f}" for n, c, _ in S.PANELS], fontsize=7.5)
ax.set_yticks(range(len(pols)), [NICE[p] for p in pols], fontsize=8)
ax.grid(False)
for i in range(len(pols)):
    for j in range(S.P):
        ax.text(j, i, f"{freq[i, j]:.0%}", ha="center", va="center", fontsize=7,
                color="white" if freq[i, j] > 0.55 else viz.TEXT)
ax.set_title(f"(c) Share of patients given each test (${B})")
fig.tight_layout()
print(viz.save(fig, f"synth_{SIM}_policies"))

# ---------------- fig 3: one-patient walkthrough ----------------------------------------------
test = dict(np.load(OUT / "test_data.npz"))
model = SeqDx(S.V, S.L, S.P, S.K, head="evidential")
model.load_state_dict(torch.load(OUT / "models" / "evidential_s0.pt", map_location="cpu"))
model.eval()
sub = {k: v[:400] for k, v in test.items()}
torch.manual_seed(0)
ep = run_episodes(sub, META, model, "eig_cost", 30, sim=S)
# pick a patient where the ordered tests visibly narrow the differential: largest entropy drop
# across the steps at which tests were ordered, ending correct (a chosen example, not typical)
Hs = S.entropy(ep["probs"], 2)                                    # [n,T]
drop = np.zeros(len(sub["y"]))
for p in range(S.P):
    t = ep["reveal_t"][:, p]
    m = (t > 0) & (t < S.T_STEPS)
    drop[m] += Hs[m, t[m] - 1] - Hs[m, t[m]]
last = np.where(ep["reveal_t"] < S.T_STEPS, ep["reveal_t"], -1).max(1)
ok = (ep["n_tests"] >= 3) & (ep["probs"][:, -1].argmax(1) == sub["y"]) & (last >= 3) & (sub["y"] != S.CLASSES.index("neuro"))
i = int(np.argmax(np.where(ok, drop, -np.inf)))
fig, ax = plt.subplots(figsize=(8.5, 3.6))
stack = np.vstack([ep["probs"][i, :, k] for k in range(S.K)])
ax.stackplot(HOURS, stack, colors=viz.SERIES[:S.K], alpha=0.85, edgecolor="white", linewidth=1)
bayes_cum = np.cumsum(ep["bayes"][i], 1)                     # band boundaries of exact Bayes
for k in range(S.K - 1):
    ax.plot(HOURS, bayes_cum[:, k], color="white", lw=1.2, ls=(0, (2, 2)))
for j, p in enumerate(np.argsort(ep["reveal_t"][i])):
    t = ep["reveal_t"][i, p]
    if t < S.T_STEPS:
        ax.axvline(HOURS[t], color=viz.TEXT, lw=1)
        ax.text(HOURS[t], 1.02 + 0.07 * (j % 2), f"{S.PANELS[p][0]} \\${S.PANEL_COST[p]:.0f}", ha="center",
                fontsize=8, color=viz.TEXT)
for k in range(S.K):
    if ep["probs"][i, -1, k] < 0.06 and k != sub["y"][i]:
        continue                                              # skip slivers (labels would collide)
    ax.text(HOURS[-1] + 0.08, np.cumsum(ep["probs"][i, -1])[k] - ep["probs"][i, -1, k] / 2,
            S.CLASSES[k].replace("_", " ") + (" ✓ true" if k == sub["y"][i] else ""),
            fontsize=8, va="center", color=viz.TEXT)
ax.set_xlim(HOURS[0] - 0.15, HOURS[-1])
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=viz.SERIES[k], label=c.replace("_", " "))
                   for k, c in enumerate(S.CLASSES)], loc="upper left", bbox_to_anchor=(1.0, 0.35),
          fontsize=7.5, title="diagnosis", title_fontsize=8)
ax.set_ylim(0, 1)
ax.set_xlabel("hours since arrival")
ax.set_ylabel("model probability (stacked)")
ax.grid(False)
ax.set_title("One synthetic patient: the differential narrows as the policy orders tests", pad=26)
fig.text(0.01, -0.03, "Colored bands: evidential GRU's probability of each diagnosis. Dotted white lines: "
         "exact Bayes probabilities (ground truth).\nVertical lines: tests ordered by EIG per \\$ (budget \\$30). "
         "Example chosen to show a large narrowing; not a typical patient.",
         fontsize=7.5, color=viz.TEXT2)
fig.tight_layout()
print(viz.save(fig, f"synth_{SIM}_walkthrough"))

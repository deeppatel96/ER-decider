"""One real eICU test stay under the EIG-per-dollar policy (budget $30): belief, conformal set, ranking.

PATIENT SELECTION RULE (deterministic, not hand-picked): replay the policy on every test stay (split 2)
in stored test order and take the FIRST stay such that
  (1) the policy orders >= 2 panels within the 6 h,
  (2) the true diagnosis is the model's top-1 prediction at 6 h, and
  (3) the conformal set (alpha = 0.1) at 6 h is strictly smaller than at 0.5 h.
Conformal thresholds are calibrated per step on the validation split (split 1) under the same policy and
budget, as in export_demo.per_step_q. Model: softmax GRU, hidden 64, seed 0.

(a) model probability of each diagnosis per half-hour step, with the panels the policy orders
(b) conformal-set members per step (filled chip = in the set)
(c) EIG per $ of each still-available panel at the first ordering step
Run: python -m src.experiments.fig_eicu_walkthrough [--device cpu]
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from src import viz
from src.config import add_device_arg, get_device
from src.data import eicu as E
from src.experiments.export_demo import ROOT, per_step_q, trace
from src.models.seqdx import SeqDx

BUDGET, ALPHA, HIDDEN = 30, 0.1, 64
NICE = {"cardiopulm_acs": "cardiopulm./ACS", "sepsis": "sepsis", "acute_hf": "acute HF",
        "neuro": "neuro", "renal_metabolic": "renal/metabolic"}


def main():
    ap = add_device_arg(argparse.ArgumentParser())
    ap.set_defaults(device="cpu")
    device = get_device(ap.parse_args().device)
    meta = dict(E.META, lab_names=list(E.LABS))
    model = SeqDx(meta["V"], meta["L"], meta["P"], meta["K"], hidden=HIDDEN, head="softmax")
    model.load_state_dict(torch.load(ROOT / f"results/eicu/models/softmax_h{HIDDEN}_s0.pt", map_location="cpu"))
    model = model.to(device).eval()
    d = E.load()
    torch.manual_seed(0)                                                  # EIG uses MC samples
    q = per_step_q(E.split(d, 1), meta, model, BUDGET, ALPHA)
    te = E.split(d, 2)
    steps = trace(te, meta, model, BUDGET, q)
    T, n = len(steps), len(te["y"])
    choice = np.stack([s["choice"] for s in steps], 1)                       # [n,T]
    probs = np.stack([s["p_after"] for s in steps], 1)                       # [n,T,K]
    sets = np.stack([s["set_after"] for s in steps], 1)                      # [n,T,K]
    size = sets.sum(-1)
    ok = ((choice >= 0).sum(1) >= 2) & (probs[:, -1].argmax(1) == te["y"]) & (size[:, -1] < size[:, 0])
    print(f"{ok.sum()} of {n} test stays meet the rule")
    i = int(np.argmax(ok))
    assert ok[i]
    y = int(te["y"][i])
    names, cost = meta["panel_names"], meta["panel_cost"]
    orders = [(t, int(choice[i, t])) for t in range(T) if choice[i, t] >= 0]
    hours = (np.arange(T) + 1) * 0.5
    print(f"chosen test index {i} (test order), true {E.CLASSES[y]}; orders:",
          [(hours[t], names[p], cost[p]) for t, p in orders], "set sizes", size[i].tolist(),
          "spent", steps[-1]["spent"][i])

    viz.setup()
    plt = viz.plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5})
    fig = plt.figure(figsize=(7.5, 2.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[2.0, 1.3, 0.8], wspace=0.85)
    ax, axb, axc = (fig.add_subplot(gs[k]) for k in range(3))

    # (a) belief over time
    for k, c in enumerate(E.CLASSES):
        true = k == y
        ax.plot(hours, probs[i, :, k], color=viz.SERIES[k], lw=2.6 if true else 1.3, marker="o",
                ms=3.2 if true else 2, zorder=3 if true else 2,
                label=NICE[c] + (" (true)" if true else ""))
    for j, (t, p) in enumerate(orders):
        ax.axvline(hours[t], color=viz.TEXT2, lw=0.9, ls="--", zorder=1)
        ax.text(hours[t] + 0.07, 0.98, f"{names[p]} \\${cost[p]:.2f}", ha="left", va="top", rotation=90,
                fontsize=7.5, color=viz.TEXT)
    ax.set_ylim(0, 1)
    ax.set_xlim(0.3, 6.2)
    ax.set_xticks([1, 2, 3, 4, 5, 6])
    ax.set_xlabel("hours since arrival")
    ax.set_ylabel("model probability")
    ax.set_title("(a) Belief over time", y=1.07)
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, -0.03), ncol=5,
               fontsize=7.5, handlelength=1.6, columnspacing=1.2)

    # (b) conformal-set chips
    for k in range(len(E.CLASSES)):
        row = len(E.CLASSES) - 1 - k
        for t in range(T):
            inn = sets[i, t, k]
            axb.scatter(hours[t], row, s=24, marker="s", color=viz.SERIES[k] if inn else "white",
                        edgecolor=viz.SERIES[k] if inn else "#cfcfcf", lw=0.8, zorder=3)
    for t, _ in orders:
        axb.axvline(hours[t], color=viz.TEXT2, lw=0.9, ls="--", zorder=1)
    axb.set_yticks(range(len(E.CLASSES)))
    axb.set_yticklabels([NICE[c] + (" (true)" if k == y else "") for k, c in reversed(list(enumerate(E.CLASSES)))],
                        fontsize=7.5)
    axb.set_ylim(-0.6, len(E.CLASSES) - 0.4)
    axb.set_xlim(0.2, 6.3)
    axb.set_xticks([1, 2, 3, 4, 5, 6])
    axb.grid(False)
    axb.spines["left"].set_visible(False)
    axb.tick_params(axis="y", length=0)
    axb.set_xlabel("hours since arrival")
    axb.set_title("(b) 90% conformal set", y=1.07)
    for t in range(T):
        axb.text(hours[t], len(E.CLASSES) - 0.45, str(size[i, t]), ha="center", va="bottom", fontsize=7.5,
                 color=viz.TEXT2)
    axb.text(0.2, len(E.CLASSES) - 0.45, "size", ha="right", va="bottom", fontsize=7.5, color=viz.TEXT2)

    # (c) EIG per $ at first ordering step
    t0 = orders[0][0]
    s0 = steps[t0]
    cand = np.where(s0["afford"][i] & ~np.isnan(s0["eig"][i]))[0]
    val = s0["eig"][i, cand] / cost[cand] * 100
    order = np.argsort(val)
    cand, val = cand[order], val[order]
    colors = [viz.SERIES[0] if p == orders[0][1] else "#bdbdbd" for p in cand]
    axc.barh(range(len(cand)), val, color=colors, height=0.65)
    axc.set_yticks(range(len(cand)))
    axc.set_yticklabels([f"{names[p]} \\${cost[p]:.2f}" for p in cand], fontsize=7.5)
    axc.tick_params(axis="y", length=0)
    axc.grid(axis="y", visible=False)
    axc.set_xlabel("nats per \\$100")
    axc.set_title(f"(c) EIG per \\$ at {hours[t0]:g} h", y=1.07)

    for a in (ax, axb, axc):
        a.tick_params(labelsize=7.5)
        a.xaxis.label.set_size(7.5)
        a.yaxis.label.set_size(7.5)
    print(viz.save(fig, "eicu_walkthrough"))


if __name__ == "__main__":
    main()

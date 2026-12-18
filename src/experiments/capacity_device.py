"""Is a small GRU enough, and is the GPU (MPS) worth it?

Sweeps the hidden size and trains on CPU and MPS; records validation NLL (vs the exact Bayes
floor), parameter count and seconds per epoch. Figure -> results/figures/capacity_device.png
Run: python -m src.experiments.capacity_device
"""
import json
import time

import numpy as np
import torch

from src import viz
from src.data.common import random_reveal_times
from src.experiments.synthetic_core import setup

S, OUT, META = setup("easy")
from src.train import train_model

HIDDEN = [16, 32, 64, 128, 256]
DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
EPOCHS = 25


def bayes_val_nll(val):
    r = random_reveal_times(len(val["y"]), S.T_STEPS, val["available"], 0.6, np.random.default_rng(999))
    vl = S.vital_loglik_cum(val["vitals"])
    out = []
    for t in range(S.T_STEPS):
        p = S.posterior(vl[:, t], val["labs"], S.lab_mask_from_panels(r <= t))
        out.append(-np.log(p[np.arange(len(val["y"])), val["y"]]).mean())
    return float(np.mean(out))


def run():
    train, val = S.sample(8000, 1), S.sample(2000, 2)
    rows = []
    for dev in DEVICES:
        for h in HIDDEN:
            t0 = time.time()
            model, hist = train_model(train, val, META, "softmax", 0, epochs=EPOCHS, hidden=h, device=dev)
            sec = (time.time() - t0) / EPOCHS
            rows.append({"device": dev, "hidden": h, "params": sum(p.numel() for p in model.parameters()),
                         "best_val_nll": min(r["val_nll"] for r in hist),
                         "train_loss_last": hist[-1]["loss"], "sec_per_epoch": sec})
            print(rows[-1], flush=True)
    res = {"bayes_val_nll": bayes_val_nll(val), "rows": rows}
    json.dump(res, open(OUT / "capacity_device.json", "w"), indent=1)
    return res


def plot(res):
    viz.setup()
    plt = viz.plt
    rows = res["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    ax = axes[0]
    cpu = [r for r in rows if r["device"] == "cpu"]
    ax.plot([r["params"] for r in cpu], [r["best_val_nll"] for r in cpu], color=viz.SERIES[0], marker="o")
    for r in cpu:
        ax.annotate(f"H={r['hidden']}", (r["params"], r["best_val_nll"]), textcoords="offset points",
                    xytext=(0, 7), ha="center", fontsize=7, color=viz.TEXT2)
    ax.axhline(res["bayes_val_nll"], color=viz.TEXT2, ls="--", lw=1.2)
    ax.text(cpu[0]["params"], res["bayes_val_nll"] + 0.001, "exact Bayes (best possible)", fontsize=7.5,
            color=viz.TEXT2, va="bottom")
    ax.set_xscale("log")
    ax.set_xlabel("model parameters (log scale)")
    ax.set_ylabel("validation NLL (lower = better)")
    ax.set_title("(a) Bigger GRUs barely help: the gap is already small")

    ax = axes[1]
    for i, dev in enumerate(DEVICES):
        rs = [r for r in rows if r["device"] == dev]
        ax.plot([r["hidden"] for r in rs], [r["sec_per_epoch"] for r in rs], color=viz.SERIES[i], marker="o")
        ax.text(rs[-1]["hidden"] * 1.08, rs[-1]["sec_per_epoch"], dev.upper(), fontsize=8, va="center")
    ax.set_xscale("log", base=2)
    ax.set_xticks(HIDDEN, [str(h) for h in HIDDEN])
    ax.set_xlabel("GRU hidden size")
    ax.set_ylabel("seconds per epoch (8,000 stays)")
    ax.set_title("(b) Training speed: CPU vs Apple GPU")
    fig.tight_layout()
    print(viz.save(fig, "capacity_device"))


if __name__ == "__main__":
    import sys
    plot(json.load(open(OUT / "capacity_device.json")) if "--plot-only" in sys.argv else run())

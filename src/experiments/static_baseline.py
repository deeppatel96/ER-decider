"""Static-snapshot baseline in the style of Bingham & Arussy (2026).

The classifier sees only the current snapshot (current vitals + labs revealed so far + mask), never the
history: the same network as ours with its recurrent state reset every step. It is trained on
(stay, step) snapshots with random lab masks. Tests are scored with the naive what-if (sample labs
from the generator, re-run the classifier), as in their CVAE + classifier pipeline; we also report the
static model with our consistent Bayes-rule scoring to separate the two effects. Actions are whole
panels at Medicare prices, as for every other policy (they score single features; in a panel-priced
setting ordering any feature reveals its panel).
Run: python -m src.experiments.static_baseline [--device auto]  -> results/static_baseline/results.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src import metrics
from src.acquire import run_episodes
from src.config import add_device_arg, get_device
from src.data import eicu as E
from src.data import synthetic
from src.experiments.synthetic_core import meta_for
from src.models.seqdx import SeqDx
from src.train import train_model

ROOT = Path(__file__).resolve().parents[2] / "results"
OUT = ROOT / "static_baseline"
POLICIES = ["eig_cost_naive", "eig_cost", "fixed", "random"]


class Static(nn.Module):
    """Wraps a SeqDx so that every step starts from an empty memory (snapshot model)."""

    def __init__(self, m):
        super().__init__()
        self.m, self.K, self.head = m, m.K, m.head

    def step(self, x_t, h=None):
        z, _ = self.m.step(x_t, None)
        return z, None

    def encode(self, x, h0=None):
        n, T, F = x.shape
        z, _ = self.m.encode(x.reshape(n * T, 1, F))
        return z.reshape(n, T, -1), None

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.m, name)


def snapshots(d):
    """[n,T,...] stays -> [n*T,1,...] one-step stays (each step is its own sample)."""
    n, T = d["vitals"].shape[:2]
    out = {"vitals": d["vitals"].reshape(n * T, 1, -1)}
    for k in ["y", "labs", "available", "lab_available"]:
        if k in d:
            out[k] = np.repeat(d[k], T, 0)
    return out


def run(name, tr, va, te, meta, seeds, budgets, device, sim=None, hidden=64, train_kw=None):
    rows = []
    for seed in seeds:
        path = OUT / name / f"static_s{seed}.pt"
        m = SeqDx(meta["V"], meta["L"], meta["P"], meta["K"], hidden=hidden, head="softmax")
        if path.exists():
            m.load_state_dict(torch.load(path, map_location="cpu"))
        else:
            t0 = time.time()
            m, _ = train_model(snapshots(tr), snapshots(va), meta, "softmax", seed, hidden=hidden,
                               device=device, **(train_kw or {}))
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(m.state_dict(), path)
            print(f"{name}: trained static s{seed} in {time.time() - t0:.0f}s", flush=True)
        model = Static(m.to(device).eval())
        with torch.no_grad():
            for pol in POLICIES:
                for b in budgets:
                    ep = run_episodes(te, meta, model, pol, b, seed=seed, sim=sim)
                    s = metrics.summary(ep["probs"][:, -1], te["y"])
                    row = {"seed": seed, "policy": pol, "budget": b, "spent": float(ep["spent"].mean()), **s}
                    if "y_multi" in te:
                        row["acc_any"] = float(te["y_multi"][np.arange(len(te["y"])), ep["probs"][:, -1].argmax(1)].mean())
                    rows.append(row)
                    print(f"{name} s{seed} {pol:15s} B={b:3d} acc={s['acc']:.3f} "
                          f"auroc={s.get('macro_auroc', float('nan')):.3f} spent=${row['spent']:.1f}", flush=True)
    return rows


def main():
    ap = add_device_arg(argparse.ArgumentParser())
    device = get_device(ap.parse_args().device)
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    sim = synthetic.get("hard")
    res["synthetic_hard"] = run("synthetic_hard", sim.sample(8000, 1), sim.sample(2000, 2), sim.sample(2000, 3),
                                meta_for(sim), [0, 1, 2], [10, 20, 30, 45, 60], device, sim=sim,
                                train_kw=dict(epochs=20, batch=512))
    d = E.load()
    hidden = json.load(open(ROOT / "eicu/results.json"))["hidden"]
    res["eicu"] = run("eicu", E.split(d, 0), E.split(d, 1), E.split(d, 2), E.META, [0, 1, 2, 3, 4],
                      [10, 20, 30, 45, 130], device, hidden=hidden,
                      train_kw=dict(epochs=60, batch=256, lr=2e-3, p_order=0.6))
    json.dump(res, open(OUT / "results.json", "w"))
    print("saved", OUT / "results.json")


if __name__ == "__main__":
    main()

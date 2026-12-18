"""Tier-1 experiment on the synthetic simulator.

1. Train softmax and evidential GRUs (3 seeds each).
2. Passive evaluation: random test ordering; per-step accuracy / NLL / ECE / KL to exact Bayes.
3. Active evaluation: ordering policies x budgets; final and time-averaged accuracy, spend.
4. Does the model's EIG pick the same test as the exact EIG would?
Run: python -m src.experiments.synthetic_core --sim easy|hard   (results -> results/synthetic/<sim>/)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from src import metrics
from src.acquire import run_episodes
from src.config import add_device_arg, get_device
from src.data import synthetic
from src.data.common import build_sequence, random_reveal_times, to_t
from src.models.seqdx import SeqDx
from src.train import train_model

BASE = Path(__file__).resolve().parents[2] / "results" / "synthetic"
HEADS, SEEDS = ["softmax", "evidential"], [0, 1, 2]
BUDGETS = [0, 10, 20, 30, 45, 60, 110]
POLICIES = ["random", "cheapest", "fixed", "eig", "eig_cost", "eig_cost_naive", "oracle_eig_cost"]
S, OUT, META = None, None, None          # set by setup()
CONSISTENCY = 1.0                         # belief-consistency loss weight (chosen on synthetic hard)


def meta_for(sim):
    return dict(K=sim.K, V=sim.V, L=sim.L, P=sim.P, panel_of_lab=sim.PANEL_OF_LAB,
                panel_cost=sim.PANEL_COST, panel_names=[p[0] for p in sim.PANELS], classes=sim.CLASSES)


def setup(sim_name: str = "easy"):
    """Select the simulator; sets module globals S, OUT, META and returns them."""
    global S, OUT, META
    S, OUT, META = synthetic.get(sim_name), BASE / sim_name, None
    META = meta_for(S)
    return S, OUT, META


def load_or_train(head, seed, train, val, device):
    path = OUT / "models" / f"{head}_s{seed}.pt"
    model = SeqDx(S.V, S.L, S.P, S.K, head=head)
    if path.exists():
        model.load_state_dict(torch.load(path, map_location="cpu"))
        return model.to(device).eval()
    t0 = time.time()
    model, hist = train_model(train, val, META, head, seed, device=device, consistency=CONSISTENCY)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    json.dump(hist, open(OUT / "models" / f"{head}_s{seed}_hist.json", "w"))
    print(f"trained {head} s{seed} on {device} in {time.time() - t0:.0f}s")
    return model


def passive_eval(model, test):
    T = S.T_STEPS
    r = random_reveal_times(len(test["y"]), T, test["available"], 0.6, np.random.default_rng(123))
    x, _ = build_sequence(test, r, S.PANEL_OF_LAB)
    with torch.no_grad():
        z, _ = model.encode(to_t(x, device=next(model.parameters()).device)[0])
        p = model.probs(z).cpu().numpy()
    vl = S.vital_loglik_cum(test["vitals"])
    rows = []
    for t in range(T):
        pb = S.posterior(vl[:, t], test["labs"], S.lab_mask_from_panels(r <= t))
        rows.append({"t": t, **metrics.summary(p[:, t], test["y"], pb),
                     "bayes": metrics.summary(pb, test["y"])})
    return rows


def main():
    ap = add_device_arg(argparse.ArgumentParser())
    ap.add_argument("--sim", default="easy", choices=["easy", "hard"])
    args = ap.parse_args()
    setup(args.sim)
    device = get_device(args.device)
    print("sim:", args.sim, "device:", device)
    OUT.mkdir(parents=True, exist_ok=True)
    train, val, test = S.sample(8000, 1), S.sample(2000, 2), S.sample(2000, 3)
    y = test["y"]
    res = {"passive": {}, "active": [], "agreement": {}}
    for head in HEADS:
        for seed in SEEDS:
            model = load_or_train(head, seed, train, val, device)
            res["passive"][f"{head}_s{seed}"] = passive_eval(model, test)
            for policy in POLICIES:
                for b in BUDGETS:
                    if b == 0 and policy != "random":
                        continue                       # budget 0 = vitals only, same for all
                    if policy == "oracle_eig_cost" and seed != 0:
                        continue                       # model-free choices; one run suffices
                    t0 = time.time()
                    ep = run_episodes(test, META, model, "none" if b == 0 else policy, b,
                                      seed=seed, sim=S, keep_eig=(policy == "eig_cost" and b == 30 and seed == 0))
                    acc_t = (ep["probs"].argmax(2) == y[:, None]).mean(0)
                    bacc_t = (ep["bayes"].argmax(2) == y[:, None]).mean(0)
                    row = {"head": head, "seed": seed, "policy": "vitals_only" if b == 0 else policy,
                           "budget": b, **metrics.summary(ep["probs"][:, -1], y, ep["bayes"][:, -1]),
                           "acc_t": acc_t.tolist(), "acc_auc": float(acc_t.mean()),
                           "bayes_acc_t": bacc_t.tolist(), "spent": float(ep["spent"].mean()),
                           "n_tests": float(ep["n_tests"].mean()),
                           "first_order_step": first_order_step(ep),
                           "panel_freq": (ep["reveal_t"] < S.T_STEPS).mean(0).tolist()}
                    res["active"].append(row)
                    print(f"{head} s{seed} {row['policy']:16s} B={b:3d}  acc={row['acc']:.3f} "
                          f"auc={row['acc_auc']:.3f} spent=${row['spent']:.1f} ({time.time() - t0:.1f}s)")
                    if ep["eig_log"]:
                        res["agreement"][head] = agreement(ep["eig_log"], test)
            json.dump(res, open(OUT / "results.json", "w"))
    np.savez(OUT / "test_data.npz", **test)
    print("saved", OUT / "results.json")


def first_order_step(ep):
    ordered = ep["n_tests"] > 0
    return float(ep["reveal_t"].min(1)[ordered].mean()) if ordered.any() else None


def agreement(eig_log, test):
    """At logged decision states, compare model-EIG ranking with exact EIG (affordable panels)."""
    rng = np.random.default_rng(7)
    vl = S.vital_loglik_cum(test["vitals"])
    top1, rank_corr = [], []
    for t, eig, revealed, afford in eig_log:
        teig = np.stack([S.true_eig(vl[:, t], test["labs"], S.lab_mask_from_panels(revealed), p, 48, rng)
                         for p in range(S.P)], 1)
        for i in range(0, len(eig), 4):                 # subsample states for speed
            m = afford[i] & ~np.isnan(eig[i])
            if m.sum() < 2:
                continue
            top1.append(np.argmax(np.where(m, eig[i], -np.inf)) == np.argmax(np.where(m, teig[i], -np.inf)))
            a, b = eig[i][m], teig[i][m]
            rank_corr.append(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1])
    return {"top1_agree": float(np.mean(top1)), "spearman": float(np.nanmean(rank_corr)), "n_states": len(top1)}


if __name__ == "__main__":
    main()

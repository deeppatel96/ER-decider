"""Tier-2 experiment on real data (eICU-CRD Demo, ED -> ICU stays).

1. Pick the GRU size on validation (softmax head), then train softmax and evidential GRUs, 5 seeds.
2. Passive evaluation with the clinicians' real order times: per-step accuracy, macro-F1, AUROC, ECE.
3. Active evaluation: ordering policies x budgets; panels can only be revealed if actually measured.
4. Resolve matrix: how well each panel separates each diagnosis from the rest (model estimate).
Run: python -m src.experiments.eicu_core [--device auto] [--clin-mix 0]
     results -> results/eicu/ (clin_mix 0: random training order) or results/eicu_cm<x>/ otherwise
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from src import metrics
from src.acquire import model_eig, run_episodes
from src.config import add_device_arg, get_device
from src.data import eicu as E
from src.data.common import build_sequence, to_t
from src.models.seqdx import SeqDx
from src.train import train_model

BASE = Path(__file__).resolve().parents[2] / "results"
OUT = BASE / "eicu"
HEADS, SEEDS = ["softmax", "evidential"], [0, 1, 2, 3, 4]
BUDGETS = [0, 10, 20, 30, 45, 60, 130]
POLICIES = ["clinician", "random", "cheapest", "fixed", "eig", "eig_cost", "eig_cost_naive"]
META = E.META
TRAIN_KW = dict(epochs=150, batch=64, lr=2e-3, clin_mix=0.0, p_order=0.6, consistency=1.0)


def out_dir(clin_mix: float) -> Path:
    return BASE / ("eicu" if clin_mix == 0 else f"eicu_cm{clin_mix:g}")


def train_or_load(head, seed, hidden, tr, va, device):
    path = OUT / "models" / f"{head}_h{hidden}_s{seed}.pt"
    model = SeqDx(META["V"], META["L"], META["P"], META["K"], hidden=hidden, head=head)
    if path.exists():
        model.load_state_dict(torch.load(path, map_location="cpu"))
        return model.to(device).eval(), None
    t0 = time.time()
    model, hist = train_model(tr, va, META, head, seed, hidden=hidden, device=device, **TRAIN_KW)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    json.dump(hist, open(path.with_suffix(".json"), "w"))
    print(f"trained {head} h{hidden} s{seed} in {time.time() - t0:.0f}s; best val nll "
          f"{min(r['val_nll'] for r in hist):.3f}", flush=True)
    return model, hist


def passive_eval(model, d):
    x, _ = build_sequence(d, d["clin_reveal_t"], META["panel_of_lab"])
    with torch.no_grad():
        p = model.probs(model.encode(to_t(x, device=next(model.parameters()).device)[0])[0]).cpu().numpy()
    return [{"t": t, **metrics.summary(p[:, t], d["y"])} for t in range(E.T_STEPS)], p


def main():
    global OUT
    ap = add_device_arg(argparse.ArgumentParser())
    ap.add_argument("--clin-mix", type=float, default=0.0,
                    help="share of training stays using real clinician order times (0 = random only)")
    args = ap.parse_args()
    TRAIN_KW["clin_mix"] = args.clin_mix
    OUT = out_dir(args.clin_mix)
    device = get_device(args.device)
    OUT.mkdir(parents=True, exist_ok=True)
    d = E.load()
    tr, va, te = E.split(d, 0), E.split(d, 1), E.split(d, 2)
    print(f"device {device}; train {len(tr['y'])} val {len(va['y'])} test {len(te['y'])}", flush=True)

    # 1. model size on validation only
    size_nll = {}
    for h in (16, 32, 64):
        _, hist = train_or_load("softmax", 0, h, tr, va, device)
        hist = hist or json.load(open(OUT / "models" / f"softmax_h{h}_s0.json"))
        size_nll[h] = min(r["val_nll"] for r in hist)
    hidden = min(size_nll, key=size_nll.get)
    print("val NLL by hidden size", size_nll, "-> using", hidden, flush=True)

    res = {"hidden": hidden, "size_val_nll": size_nll, "passive": {}, "active": [], "resolve": {}}
    y = te["y"]
    for head in HEADS:
        for seed in SEEDS:
            model, _ = train_or_load(head, seed, hidden, tr, va, device)
            res["passive"][f"{head}_s{seed}"], _ = passive_eval(model, te)
            for policy in POLICIES:
                for b in BUDGETS:
                    if (b == 0 and policy != "random") or (policy == "clinician" and b != BUDGETS[-1]):
                        continue
                    torch.manual_seed(seed)
                    ep = run_episodes(te, META, model, "none" if b == 0 else policy, b, seed=seed)
                    acc_t = (ep["probs"].argmax(2) == y[:, None]).mean(0)
                    row = {"head": head, "seed": seed, "budget": b,
                           "policy": "vitals_only" if b == 0 else policy,
                           **metrics.summary(ep["probs"][:, -1], y), "acc_t": acc_t.tolist(),
                           "acc_auc": float(acc_t.mean()), "spent": float(ep["spent"].mean()),
                           "n_tests": float(ep["n_tests"].mean()),
                           "panel_freq": (ep["reveal_t"] < E.T_STEPS).mean(0).tolist()}
                    res["active"].append(row)
                    print(f"{head} s{seed} {row['policy']:12s} B={b:3d} acc={row['acc']:.3f} "
                          f"mF1={row['macro_f1']:.3f} auc_t={row['acc_auc']:.3f} spent=${row['spent']:.1f}", flush=True)
            # 4. resolve matrix at arrival (all panels hypothetical), averaged over test stays
            torch.manual_seed(seed)
            with torch.no_grad():
                eig, p0, resolve = model_eig(model, None, te["vitals"][:, 0], te["labs"],
                                             np.zeros_like(te["available"]), META["panel_of_lab"], 64)
            res["resolve"][f"{head}_s{seed}"] = {"resolve": resolve.mean(0).tolist(), "eig": eig.mean(0).tolist(),
                                                 "resolve_by_true": [resolve[y == k].mean(0).tolist() for k in range(META["K"])]}
            json.dump(res, open(OUT / "results.json", "w"))
    print("saved", OUT / "results.json", flush=True)


if __name__ == "__main__":
    main()

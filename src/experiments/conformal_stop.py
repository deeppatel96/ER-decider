"""Tier-3 experiment: conformal stopping.

The ordering policy (EIG per dollar, fixed budget) runs on every stay. A stay *stops* (diagnosis is
declared, no more tests) at the first step whose conformal set has <= `stop_size` classes. The final
prediction set is the set at the stopping step.

Two ways to pick the final threshold:
  honest : stopping thresholds come from split A; the final threshold is recalibrated on split B,
           using the scores *at the stopping step* (same policy + stopping rule run on B).
           Proposition: P(y in set) >= 1 - alpha, because (state at stop, label) pairs of B and test
           are exchangeable once the rule is fixed.
  reuse  : the per-step threshold from split A, also used for the final set (no guarantee: the stop
           step is chosen by looking at the set).

Predictions at step t depend only on the history up to t, so one full-budget run per split gives
every stopping rule for free: spend at stop = cost of panels revealed at or before the stop step.
Run: python -m src.experiments.conformal_stop [--device auto]   -> results/conformal/results.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src import conformal as C
from src.acquire import run_episodes
from src.config import add_device_arg, get_device
from src.data import eicu as E
from src.data import synthetic
from src.experiments.synthetic_core import meta_for
from src.models.seqdx import SeqDx

ROOT = Path(__file__).resolve().parents[2] / "results"
OUT = ROOT / "conformal"
ALPHAS = [0.05, 0.1, 0.2]
STOP_ALPHAS = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4]     # stopping aggressiveness (final alpha fixed at 0.1)
N_REPEATS = 200                                     # random A/B/test re-splits


def spend_at(reveal_t, cost, tau):
    return ((reveal_t <= tau[:, None]) * cost[None]).sum(1)


def per_step_q(probs, y, alpha):
    return np.array([C.calibrate(C.scores(probs[:, t], y), alpha) for t in range(probs.shape[1])])


def stop_times(probs, q_t, stop_size=1):
    n, T, _ = probs.shape
    size = np.stack([C.sets(probs[:, t], q_t[t]).sum(1) for t in range(T)], 1)
    hit = size <= stop_size
    return np.where(hit.any(1), hit.argmax(1), T - 1)


def evaluate(run, y, cost, idx_a, idx_b, idx_te, alpha, stop_alpha):
    p, r = run["probs"], run["reveal_t"]
    T = p.shape[1]
    q_a = per_step_q(p[idx_a], y[idx_a], stop_alpha)          # stopping thresholds (split A)
    tau = stop_times(p, q_a)
    at_stop = p[np.arange(len(y)), tau]
    q_b = C.calibrate(C.scores(at_stop[idx_b], y[idx_b]), alpha)
    out = {}
    sets = {"honest": C.sets(at_stop[idx_te], q_b)}
    q_reuse = per_step_q(p[idx_a], y[idx_a], alpha)
    sets["reuse"] = np.stack([C.sets(at_stop[i:i + 1], q_reuse[tau[i]])[0] for i in idx_te])
    q_full = C.calibrate(C.scores(p[idx_b, T - 1], y[idx_b]), alpha)
    sets["no_stop"] = C.sets(p[idx_te, T - 1], q_full)
    for k, s in sets.items():
        cov, size = C.coverage_and_size(s, y[idx_te])
        tt = tau[idx_te] if k != "no_stop" else np.full(len(idx_te), T - 1)
        out[k] = {"coverage": cov, "size": size, "spend": float(spend_at(r[idx_te], cost, tt).mean()),
                  "stop_step": float(tt.mean()), "singleton": float((s.sum(1) == 1).mean()),
                  "acc": float((p[idx_te, tt].argmax(1) == y[idx_te]).mean())}
    return out


def summarise(rows):
    keys = rows[0].keys()
    return {k: {m: [float(np.mean([r[k][m] for r in rows])), float(np.std([r[k][m] for r in rows]))]
                for m in rows[0][k]} for k in keys}


def run_dataset(name, model_paths, make_model, data, meta, budget, device, rng):
    y, cost = data["y"], meta["panel_cost"]
    runs = []
    for path in model_paths:
        model = make_model()
        model.load_state_dict(torch.load(path, map_location="cpu"))
        model = model.to(device).eval()
        with torch.no_grad():
            runs.append(run_episodes(data, meta, model, "eig_cost", budget, seed=0))
        print(f"{name}: ran {path.name}", flush=True)
    n = len(y)
    res = {"budget": budget, "n": n, "by_alpha": {}, "by_stop_alpha": {}}
    splits = []
    for _ in range(N_REPEATS):
        perm = rng.permutation(n)
        splits.append(np.array_split(perm, 3))
    for a in ALPHAS:
        rows = [evaluate(runs[i % len(runs)], y, cost, *splits[i], a, a) for i in range(N_REPEATS)]
        res["by_alpha"][str(a)] = summarise(rows)
    for sa in STOP_ALPHAS:
        rows = [evaluate(runs[i % len(runs)], y, cost, *splits[i], 0.1, sa) for i in range(N_REPEATS)]
        res["by_stop_alpha"][str(sa)] = summarise(rows)
    # per-step set size under per-step calibration (one repeat per model, for the timeline figure)
    T = runs[0]["probs"].shape[1]
    size_t = []
    for run in runs:
        a_idx, b_idx, te_idx = splits[0]
        q = per_step_q(run["probs"][b_idx], y[b_idx], 0.1)
        size_t.append([float(C.sets(run["probs"][te_idx, t], q[t]).sum(1).mean()) for t in range(T)])
    res["size_by_step"] = np.mean(size_t, 0).tolist()
    return res


def main():
    ap = add_device_arg(argparse.ArgumentParser())
    args = ap.parse_args()
    device = get_device(args.device)
    rng = np.random.default_rng(0)
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}

    sim = synthetic.get("hard")
    meta = meta_for(sim)
    data = sim.sample(6000, 4)                       # fresh stays, never used in training or selection
    mdir = ROOT / "synthetic" / "hard" / "models"
    res["synthetic_hard"] = run_dataset(
        "synthetic_hard", sorted(mdir.glob("softmax_s*.pt")),
        lambda: SeqDx(sim.V, sim.L, sim.P, sim.K, head="softmax"), data, meta, 60, device, rng)

    hidden = json.load(open(ROOT / "eicu" / "results.json"))["hidden"]
    d = E.load()
    ev = E.split(d, 2)          # test stays only: val was used for early stopping / size selection
    m = E.META
    res["eicu"] = run_dataset(
        "eicu", sorted((ROOT / "eicu" / "models").glob(f"softmax_h{hidden}_s*.pt")),
        lambda: SeqDx(m["V"], m["L"], m["P"], m["K"], hidden=hidden, head="softmax"), ev, m, 130, device, rng)

    json.dump(res, open(OUT / "results.json", "w"), indent=1)
    for ds, r in res.items():
        print(ds, "alpha=0.1:", {k: {m_: round(v[0], 3) for m_, v in s.items()}
                                 for k, s in r["by_alpha"]["0.1"].items()})


if __name__ == "__main__":
    main()

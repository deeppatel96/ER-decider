"""Belief-consistency loss weight sweep (report Table 2). Synthetic hard, softmax GRU, seeds 0-2.

For each weight lambda in {0, 1, 3}: train (or reuse a cached model), then measure
  update : how the GRU's belief changes when a result arrives vs the exact posterior and the
           Bayes-rule update with its own class-conditional head (eig_calibration.update_check,
           first 1000 test stays)
  acc/KL/NLL at 6 h under the EIG-per-dollar policy with budgets $30 and $60 (2000 test stays).
Output: results/consistency/results_s<seed>.json (+ models/). Usage: --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from src import metrics
from src.acquire import run_episodes
from src.config import add_device_arg, get_device
from src.data import synthetic
from src.experiments.eig_calibration import update_check
from src.experiments.synthetic_core import meta_for
from src.models.seqdx import SeqDx
from src.train import train_model

OUT = Path(__file__).resolve().parents[2] / "results" / "consistency"
LAMBDAS = [0.0, 1.0, 3.0]


def main():
    ap = add_device_arg(argparse.ArgumentParser())
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()
    device = get_device(args.device)
    (OUT / "models").mkdir(parents=True, exist_ok=True)
    sim = synthetic.get("hard")
    meta = meta_for(sim)
    tr, va, te = sim.sample(8000, 1), sim.sample(2000, 2), sim.sample(2000, 3)
    sub = {k: v[:1000] for k, v in te.items()}
    for seed in args.seeds:
        out = {}
        for lam in LAMBDAS:
            t0 = time.time()
            path = OUT / "models" / f"softmax_s{seed}_lam{lam:g}.pt"
            if path.exists():
                m = SeqDx(sim.V, sim.L, sim.P, sim.K)
                m.load_state_dict(torch.load(path, map_location="cpu"))
            else:
                m, _ = train_model(tr, va, meta, "softmax", seed, device=device, consistency=lam)
                m = m.cpu()
                torch.save(m.state_dict(), path)
            m.eval()
            r = {"update": update_check(sub, sim, m)}
            m = m.to(device)
            for b in [30, 60]:
                torch.manual_seed(seed)                   # Monte Carlo EIG samples
                ep = run_episodes(te, meta, m, "eig_cost", b, sim=sim)
                r[f"acc_{b}"] = float((ep["probs"][:, -1].argmax(1) == te["y"]).mean())
                r[f"kl_bayes_{b}"] = metrics.kl(ep["bayes"][:, -1], ep["probs"][:, -1])
                r[f"nll_{b}"] = metrics.nll(ep["probs"][:, -1], te["y"])
            out[f"{lam:g}"] = r
            print(f"seed={seed} lambda={lam:g} ({time.time() - t0:.0f}s)", json.dumps(r), flush=True)
        json.dump(out, open(OUT / f"results_s{seed}.json", "w"), indent=1)
        print("saved", OUT / f"results_s{seed}.json")


if __name__ == "__main__":
    main()

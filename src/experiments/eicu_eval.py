"""eICU evaluation with uncertainty: 5 seeds vs their deep ensemble, multi-label-aware accuracy, and
paired bootstrap confidence intervals (resampling test stays).

acc_any : top-1 prediction matches ANY of the stay's diagnosis classes (41% of stays have several)
Paired difference: the same bootstrap resample of stays is used for both policies, so the CI is for
the difference itself (95% percentile interval, 1000 resamples).
Run: python -m src.experiments.eicu_eval [--device auto]   -> results/eicu/eval.json, eval_probs.npz
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score

from src.acquire import run_episodes
from src.config import add_device_arg, get_device
from src.data import eicu as E
from src.metrics import ece, nll
from src.models.ensemble import Ensemble
from src.models.seqdx import SeqDx

ROOT = Path(__file__).resolve().parents[2] / "results"
POLICIES = ["none", "clinician", "random", "cheapest", "fixed", "eig_cost", "eig_cost_naive"]
BUDGETS = [10, 20, 30, 45, 130]
N_BOOT = 1000
METRICS = ["macro_auroc", "macro_f1", "acc", "acc_any", "nll", "ece"]


def metric(name, p, y, ym):
    if name == "macro_auroc":
        return float(roc_auc_score(np.eye(p.shape[1])[y], p, average="macro"))
    if name == "macro_f1":
        return float(f1_score(y, p.argmax(1), average="macro"))
    if name == "acc":
        return float((p.argmax(1) == y).mean())
    if name == "acc_any":
        return float(ym[np.arange(len(y)), p.argmax(1)].mean())
    return nll(p, y) if name == "nll" else ece(p, y)


def runs_for(policy):
    if policy == "none":
        return [0]
    if policy == "clinician":
        return [130]
    return BUDGETS


def main():
    ap = add_device_arg(argparse.ArgumentParser())
    device = get_device(ap.parse_args().device)
    R = json.load(open(ROOT / "eicu/results.json"))
    hidden, m = R["hidden"], E.META
    te = E.split(E.load(), 2)
    y, ym = te["y"], te["y_multi"].astype(bool)
    members = []
    for s in range(5):
        mod = SeqDx(m["V"], m["L"], m["P"], m["K"], hidden=hidden, head="softmax")
        mod.load_state_dict(torch.load(ROOT / f"eicu/models/softmax_h{hidden}_s{s}.pt", map_location="cpu"))
        members.append(mod.to(device).eval())
    ens = Ensemble(members).eval()

    probs, spent = {}, {}
    with torch.no_grad():
        for pol in POLICIES:
            for b in runs_for(pol):
                for name, mods in [("seeds", members), ("ensemble", [ens])]:
                    if name == "ensemble" and pol == "eig_cost_naive":
                        continue
                    ps, sp = [], []
                    for i, mod in enumerate(mods):
                        ep = run_episodes(te, m, mod, pol, b, seed=i)
                        ps.append(ep["probs"][:, -1])
                        sp.append(ep["spent"].mean())
                    probs[(name, pol, b)] = np.stack(ps)
                    spent[(name, pol, b)] = float(np.mean(sp))
                print(f"ran {pol} B={b}", flush=True)

    rng = np.random.default_rng(0)
    n = len(y)
    boots = []
    while len(boots) < N_BOOT:
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) == m["K"]:
            boots.append(idx)

    def score(key, name, idx=None):
        idx = np.arange(n) if idx is None else idx
        return float(np.mean([metric(name, p[idx], y[idx], ym[idx]) for p in probs[key]]))

    rows, boot_vals = [], {}
    for key in probs:
        row = {"model": key[0], "policy": key[1], "budget": key[2], "spent": spent[key]}
        for mt in METRICS:
            bv = np.array([score(key, mt, i) for i in boots]) if mt in ("macro_auroc", "acc_any", "macro_f1") else None
            row[mt] = score(key, mt)
            if bv is not None:
                boot_vals[(key, mt)] = bv
                row[mt + "_ci"] = [float(np.percentile(bv, 2.5)), float(np.percentile(bv, 97.5))]
        rows.append(row)
        print(row["model"], row["policy"], row["budget"], f"auroc {row['macro_auroc']:.3f} "
              f"[{row['macro_auroc_ci'][0]:.3f},{row['macro_auroc_ci'][1]:.3f}] acc_any {row['acc_any']:.3f}", flush=True)

    diffs = []
    for name in ["seeds", "ensemble"]:
        for b in BUDGETS:
            ours = (name, "eig_cost", b)
            for other in ["fixed", "random", "cheapest", "eig_cost_naive"]:
                ok = (name, other, b)
                if ok not in probs:
                    continue
                for mt in ("macro_auroc", "acc_any"):
                    d = boot_vals[(ours, mt)] - boot_vals[(ok, mt)]
                    diffs.append({"model": name, "budget": b, "vs": other, "metric": mt,
                                  "diff": score(ours, mt) - score(ok, mt),
                                  "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                                  "p_le_0": float((d <= 0).mean())})
    json.dump({"rows": rows, "diffs": diffs}, open(ROOT / "eicu/eval.json", "w"), indent=1)
    np.savez_compressed(ROOT / "eicu/eval_probs.npz", y=y, y_multi=ym,
                        **{"|".join(map(str, k)): v for k, v in probs.items()})
    print("saved", ROOT / "eicu/eval.json")


if __name__ == "__main__":
    main()

"""Per-patient "next test" tables + interactive demo page.

For a sample of held-out stays, replays the EIG-per-dollar policy step by step and records, at every
30-min step: the diagnosis probabilities, the conformal set (alpha = 0.1, per-step threshold from a
separate calibration split), and for every panel: price, EIG, EIG per $, per-diagnosis resolve and
coverage = probability mass of diagnoses the panel meaningfully informs (resolve > TAU nats).
Outputs results/demo/next_test_<ds>.csv (one row per stay x step x panel) and results/demo/index.html.
Run: python -m src.experiments.export_demo [--device auto]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from src import conformal as C
from src.acquire import model_eig, run_episodes
from src.config import add_device_arg, get_device
from src.data import eicu as E
from src.data import synthetic
from src.data.common import build_step
from src.experiments.synthetic_core import meta_for
from src.models.seqdx import SeqDx

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "demo"
TAU = 0.02          # nats; a panel "covers" diagnosis k if it is expected to cut k's uncertainty this much
N_SHOW = 40


@torch.no_grad()
def trace(d, meta, model, budget, q_t, n_samples=64, seed=0):
    torch.manual_seed(seed)
    pol, cost = meta["panel_of_lab"], meta["panel_cost"]
    n, T, _ = d["vitals"].shape
    P = len(cost)
    dev = next(model.parameters()).device
    revealed = np.zeros((n, P), bool)
    spent = np.zeros(n)
    h = None
    steps = []
    for t in range(T):
        eig, p0, res = model_eig(model, h, d["vitals"][:, t], d["labs"], revealed, pol, n_samples)
        afford = (~revealed) & d["available"] & (spent[:, None] + cost[None] <= budget + 1e-9)
        score = np.where(afford & ~np.isnan(eig), eig / cost, -np.inf)
        best = score.argmax(1)
        ok = np.isfinite(score.max(1)) & (np.nan_to_num(eig[np.arange(n), best]) > 0.01)
        choice = np.where(ok, best, -1)
        before = revealed.copy()
        revealed[ok, best[ok]] = True
        spent[ok] += cost[best[ok]]
        z, h = model.step(torch.as_tensor(build_step(d["vitals"][:, t], d["labs"], revealed, pol), device=dev), h)
        p1 = model.probs(z).cpu().numpy()
        cover = (p0[:, None, :] * (res > TAU)).sum(-1)                         # [n,P]
        steps.append(dict(p_before=p0, p_after=p1, eig=eig, resolve=res, cover=cover, afford=afford,
                          revealed_before=before, choice=choice, spent=spent.copy(),
                          set_after=C.sets(p1, q_t[t])))
    return steps


def export(name, d, meta, model, budget, q_t, idx, extra_label=None):
    steps = trace({k: v[idx] for k, v in d.items()}, meta, model, budget, q_t)
    names, cost, classes = meta["panel_names"], meta["panel_cost"], meta["classes"]
    pol = meta["panel_of_lab"]
    lab_names = meta.get("lab_names")
    patients, rows = [], []
    for i, j in enumerate(idx):
        pat = {"id": int(j), "y": classes[int(d["y"][j])], "steps": []}
        if extra_label is not None:
            pat["detail"] = extra_label[j]
        for t, s in enumerate(steps):
            tests = []
            for p in range(len(names)):
                e = s["eig"][i, p]
                tests.append({"panel": names[p], "cost": float(cost[p]),
                              "eig": None if np.isnan(e) else round(float(e), 4),
                              "value": None if np.isnan(e) else round(float(e / cost[p] * 100), 4),
                              "coverage": round(float(s["cover"][i, p]), 3),
                              "resolve": [round(float(r), 4) for r in s["resolve"][i, p]],
                              "available": bool(d["available"][j, p]),
                              "done": bool(s["revealed_before"][i, p]),
                              "affordable": bool(s["afford"][i, p])})
                if not s["revealed_before"][i, p]:
                    rows.append([name, int(j), t, names[p], cost[p], tests[-1]["eig"], tests[-1]["value"],
                                 tests[-1]["coverage"], bool(d["available"][j, p]), s["choice"][i] == p])
            c = int(s["choice"][i])
            result = None
            if c >= 0:
                feats = np.where(pol == c)[0]
                result = [[lab_names[f] if lab_names else f"lab{f}", round(float(d["labs"][j, f]), 2)] for f in feats]
            pat["steps"].append({"t": t, "p_before": [round(float(x), 4) for x in s["p_before"][i]],
                                 "p_after": [round(float(x), 4) for x in s["p_after"][i]],
                                 "set": [classes[k] for k in np.where(s["set_after"][i])[0]],
                                 "chosen": names[c] if c >= 0 else None, "result": result,
                                 "spent": float(s["spent"][i]), "tests": tests})
        patients.append(pat)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"next_test_{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "stay", "step", "panel", "cost_usd", "eig_nats", "eig_per_100usd",
                    "coverage_prob_mass", "available", "chosen"])
        w.writerows(rows)
    return {"name": name, "classes": classes, "panels": names, "budget": budget, "tau": TAU, "patients": patients}


def per_step_q(d, meta, model, budget, alpha=0.1):
    run = run_episodes(d, meta, model, "eig_cost", budget, seed=1)
    return np.array([C.calibrate(C.scores(run["probs"][:, t], d["y"]), alpha)
                     for t in range(run["probs"].shape[1])])


def main():
    ap = add_device_arg(argparse.ArgumentParser())
    device = get_device(ap.parse_args().device)
    rng = np.random.default_rng(0)
    out = []

    sim = synthetic.get("hard")
    meta = dict(meta_for(sim), lab_names=list(sim.LABS))
    model = SeqDx(sim.V, sim.L, sim.P, sim.K, head="softmax")
    model.load_state_dict(torch.load(ROOT / "results/synthetic/hard/models/softmax_s0.pt", map_location="cpu"))
    model = model.to(device).eval()
    q = per_step_q(sim.sample(2000, 5), meta, model, 60)
    test = sim.sample(2000, 3)
    idx = np.sort(rng.choice(len(test["y"]), N_SHOW, replace=False))
    sub = [sim.SUBTYPE_NAMES[int(s)] for s in test["subtype"]]
    out.append(export("synthetic_hard", test, meta, model, 60, q, idx, sub))
    print("synthetic done", flush=True)

    hidden = json.load(open(ROOT / "results/eicu/results.json"))["hidden"]
    m = dict(E.META, lab_names=list(E.LABS))
    model = SeqDx(m["V"], m["L"], m["P"], m["K"], hidden=hidden, head="softmax")
    model.load_state_dict(torch.load(ROOT / f"results/eicu/models/softmax_h{hidden}_s0.pt", map_location="cpu"))
    model = model.to(device).eval()
    d = E.load()
    q = per_step_q(E.split(d, 1), m, model, 130)          # calibrate on validation stays
    te = E.split(d, 2)
    idx = np.sort(rng.choice(len(te["y"]), N_SHOW, replace=False))
    out.append(export("eicu", te, m, model, 130, q, idx))

    html = (ROOT / "src/experiments/demo_template.html").read_text()
    (OUT / "index.html").write_text(html.replace("/*DATA*/null", json.dumps(out)))
    print("wrote", OUT / "index.html")


if __name__ == "__main__":
    main()

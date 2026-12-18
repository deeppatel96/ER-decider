"""Is the model's expected information gain (EIG) trustworthy? Consistent (Bayes) vs naive what-if scoring.

For held-out stays under a random ordering schedule, at every step and for every not-yet-revealed
(available) panel we record:
  * predicted EIG, consistent and naive scoring (src/acquire.model_eig)
  * belief drift: total-variation distance between the average what-if belief and the current belief
  * realised drop: H(belief now) - H(belief after revealing the panel's TRUE values)
    (its average over stays with the same prediction should equal the predicted EIG)
  * exact EIG from the simulator (synthetic only)
update_check (synthetic): after a result arrives, compare the GRU's own updated belief and the Bayes-rule
update p(k|h) q(x|k,h) with the exact posterior (KL, entropy drop).
Run: python -m src.experiments.eig_calibration [--device auto]  -> results/eig_calibration/*.npz + summary.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.acquire import model_eig
from src.config import add_device_arg, get_device
from src.data import eicu as E
from src.data import synthetic
from src.data.common import build_step, random_reveal_times
from src.experiments.synthetic_core import meta_for
from src.models.seqdx import SeqDx

ROOT = Path(__file__).resolve().parents[2] / "results"
OUT = ROOT / "eig_calibration"


def H(p):
    return -(p * np.log(np.clip(p, 1e-12, None))).sum(-1)


@torch.no_grad()
def collect(d, meta, model, sim=None, n_samples=64, seed=0):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    pol = meta["panel_of_lab"]
    n, T, _ = d["vitals"].shape
    P = len(meta["panel_cost"])
    dev = next(model.parameters()).device
    reveal_t = random_reveal_times(n, T, d["available"], 0.6, rng)
    vl = sim.vital_loglik_cum(d["vitals"]) if sim is not None else None
    rows = {k: [] for k in ["eig_bayes", "eig_naive", "drift_bayes", "drift_naive", "realised", "true", "panel", "t"]}
    h = None
    for t in range(T):
        revealed = reveal_t < t
        eb, p0, _, db = model_eig(model, h, d["vitals"][:, t], d["labs"], revealed, pol, n_samples, "bayes", True)
        en, _, _, dn = model_eig(model, h, d["vitals"][:, t], d["labs"], revealed, pol, n_samples, "naive", True)
        for p in range(P):
            ok = ~revealed[:, p] & d["available"][:, p]
            if not ok.any():
                continue
            rev2 = revealed.copy()
            rev2[:, p] = True
            z, _ = model.step(torch.as_tensor(build_step(d["vitals"][:, t], d["labs"], rev2, pol), device=dev), h)
            realised = H(p0) - H(model.probs(z).cpu().numpy())
            if sim is not None:
                vt = vl[:, t] if t >= 0 else None
                te = sim.true_eig(vt[ok], d["labs"][ok], sim.lab_mask_from_panels(revealed[ok]), p, 64, rng)
            else:
                te = np.full(ok.sum(), np.nan)
            for k, v in [("eig_bayes", eb[ok, p]), ("eig_naive", en[ok, p]), ("drift_bayes", db[ok, p]),
                         ("drift_naive", dn[ok, p]), ("realised", realised[ok]), ("true", te),
                         ("panel", np.full(ok.sum(), p)), ("t", np.full(ok.sum(), t))]:
                rows[k].append(np.asarray(v, np.float32))
        z, h = model.step(torch.as_tensor(build_step(d["vitals"][:, t], d["labs"], reveal_t <= t, pol), device=dev), h)
    return {k: np.concatenate(v) for k, v in rows.items()}


@torch.no_grad()
def update_check(d, sim, model, seed=0):
    from src.metrics import kl
    pol = sim.PANEL_OF_LAB
    rng = np.random.default_rng(seed)
    n, T, _ = d["vitals"].shape
    rt = random_reveal_times(n, T, d["available"], 0.6, rng)
    vl = sim.vital_loglik_cum(d["vitals"])
    acc = {"before": [], "gru": [], "bayes_update": [], "exact": []}
    out = {k: [] for k in ["kl_before", "kl_gru", "kl_bayes_update", "dH_gru", "dH_bayes_update", "dH_exact"]}
    h = None
    for t in range(T):
        rev = rt < t
        z0, _ = model.step(torch.as_tensor(build_step(d["vitals"][:, t], d["labs"], rev, pol)), h)
        p0 = model.probs(z0).numpy()
        mu, ls = model.cc_params(z0)
        mu, sd = mu.numpy(), np.exp(ls.numpy())
        e0 = sim.posterior(vl[:, t], d["labs"], sim.lab_mask_from_panels(rev))
        for p in range(sim.P):
            ok = ~rev[:, p]
            if not ok.any():
                continue
            r2 = rev.copy()
            r2[:, p] = True
            z, _ = model.step(torch.as_tensor(build_step(d["vitals"][:, t], d["labs"], r2, pol)), h)
            pg = model.probs(z).numpy()
            f = pol == p
            ll = (-0.5 * ((d["labs"][:, None, f] - mu[..., f]) / sd[..., f]) ** 2 - np.log(sd[..., f])).sum(-1)
            lp = np.log(np.clip(p0, 1e-9, None)) + ll
            pb = np.exp(lp - lp.max(1, keepdims=True))
            pb /= pb.sum(1, keepdims=True)
            ex = sim.posterior(vl[:, t], d["labs"], sim.lab_mask_from_panels(r2))
            out["kl_before"].append(kl(e0[ok], p0[ok]))
            out["kl_gru"].append(kl(ex[ok], pg[ok]))
            out["kl_bayes_update"].append(kl(ex[ok], pb[ok]))
            out["dH_gru"].append(float((H(p0) - H(pg))[ok].mean()))
            out["dH_bayes_update"].append(float((H(p0) - H(pb))[ok].mean()))
            out["dH_exact"].append(float((H(e0) - H(ex))[ok].mean()))
        z, h = model.step(torch.as_tensor(build_step(d["vitals"][:, t], d["labs"], rt <= t, pol)), h)
    return {k: float(np.mean(v)) for k, v in out.items()}


def summarise(r):
    out = {}
    for s in ["bayes", "naive"]:
        e = r[f"eig_{s}"]
        out[s] = {"mean_eig": float(e.mean()), "frac_negative": float((e < -1e-4).mean()),
                  "mean_drift": float(r[f"drift_{s}"].mean()), "mean_realised": float(r["realised"].mean()),
                  "corr_realised": float(np.corrcoef(e, r["realised"])[0, 1])}
        if not np.isnan(r["true"]).all():
            out[s]["corr_true"] = float(np.corrcoef(e, r["true"])[0, 1])
            out[s]["mean_true"] = float(r["true"].mean())
            out[s]["mae_true"] = float(np.abs(e - r["true"]).mean())
    return out


def main():
    ap = add_device_arg(argparse.ArgumentParser())
    device = get_device(ap.parse_args().device)
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}

    sim = synthetic.get("hard")
    meta = meta_for(sim)
    m = SeqDx(sim.V, sim.L, sim.P, sim.K, head="softmax")
    m.load_state_dict(torch.load(ROOT / "synthetic/hard/models/softmax_s0.pt", map_location="cpu"))
    test = sim.sample(2000, 3)
    test = {k: v[:1000] for k, v in test.items()}
    r = collect(test, meta, m.to(device).eval(), sim)
    np.savez_compressed(OUT / "synthetic_hard.npz", **r)
    summary["synthetic_hard"] = summarise(r)
    summary["synthetic_hard"]["update_check"] = update_check(test, sim, m.cpu().eval())
    print("synthetic_hard", json.dumps(summary["synthetic_hard"], indent=1), flush=True)

    hidden = json.load(open(ROOT / "eicu/results.json"))["hidden"]
    em = E.META
    rs = []
    for seed in range(5):
        m = SeqDx(em["V"], em["L"], em["P"], em["K"], hidden=hidden, head="softmax")
        m.load_state_dict(torch.load(ROOT / f"eicu/models/softmax_h{hidden}_s{seed}.pt", map_location="cpu"))
        rs.append(collect(E.split(E.load(), 2), em, m.to(device).eval(), None, seed=seed))
    r = {k: np.concatenate([x[k] for x in rs]) for k in rs[0]}
    np.savez_compressed(OUT / "eicu.npz", **r)
    summary["eicu"] = summarise(r)
    print("eicu", json.dumps(summary["eicu"], indent=1))
    json.dump(summary, open(OUT / "summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()

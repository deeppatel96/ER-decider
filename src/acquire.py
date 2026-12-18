"""Sequential test-ordering policies and the episode simulator.

Protocol (assumptions stated in the report):
  * one decision per 30-min step; at most one panel ordered per step
  * a result is available immediately (no turnaround time)
  * a panel can be ordered only if available for the stay, not yet ordered, and affordable
    under the remaining budget (Medicare price, charged once per panel)
  * EIG policies order only when the best expected information gain exceeds `eps` nats
"""
from __future__ import annotations

import numpy as np
import torch

from src.data.common import build_step

FIXED_ORDER = ["CBC", "BMP", "Troponin", "Lactate", "BNP", "ABG"]   # a typical ED chest/sepsis workup


def _entropy_t(p):
    return -(p * p.clamp_min(1e-12).log()).sum(-1)


@torch.no_grad()
def model_eig(model, h_prev, vitals_t, labs, revealed, panel_of_lab, n_samples=32, scoring="bayes",
              return_drift=False):
    """Expected information gain of each panel under the model, plus per-diagnosis resolve.

    scoring="bayes" (default, consistent): draw k ~ p(k|h), x ~ p(x_panel | k, h) from the
        class-conditional head, update p(k | h, x) ∝ p(k|h) p(x | k, h) by Bayes' rule.
        E_x[p(k|h,x)] = p(k|h) exactly, so EIG >= 0 (up to Monte Carlo noise).
    scoring="naive" (ablation; generator + classifier as in Bingham & Arussy / EDDI):
        draw labs from the MDN head and re-run the GRU with the panel revealed.

    Returns eig [n,P] (nan for already-revealed panels), p_now [n,K], resolve [n,P,K]
    (one-vs-rest information gain: how well the panel separates diagnosis k from the rest).
    return_drift: also return drift [n,P] = total-variation distance between the average what-if
    belief E_x[p(.|h,x)] and the current belief p(.|h) (0 for a consistent scorer).
    """
    n, P = revealed.shape
    dev = next(model.parameters()).device
    x0 = torch.as_tensor(build_step(vitals_t, labs, revealed, panel_of_lab), device=dev)
    z0, _ = model.step(x0, h_prev)
    p0 = model.probs(z0)                                                    # [n,K]
    eig = np.full((n, P), np.nan, np.float32)
    resolve = np.zeros((n, P, p0.shape[1]), np.float32)
    drift = np.full((n, P), np.nan, np.float32)
    H0 = _entropy_t(p0)
    hb0 = _binary_entropy(p0)                                               # [n,K]
    if scoring == "bayes":
        mu, log_sd = model.cc_params(z0)                                    # [n,K,L]
        logp0 = p0.clamp_min(1e-9).log()
        for p in range(P):
            todo = ~revealed[:, p]
            if not todo.any():
                continue
            f = torch.as_tensor(panel_of_lab == p, device=dev)
            m, ls = mu[..., f], log_sd[..., f]                              # [n,K,F]
            k = torch.multinomial(p0.clamp_min(1e-9), n_samples, replacement=True)   # [n,S]
            idx = k[..., None].expand(-1, -1, m.shape[-1])
            x = m.gather(1, idx) + ls.exp().gather(1, idx) * torch.randn(n, n_samples, m.shape[-1], device=dev)
            ll = (-0.5 * ((x[:, :, None] - m[:, None]) / ls.exp()[:, None]) ** 2 - ls[:, None]).sum(-1)  # [n,S,K]
            post = torch.softmax(logp0[:, None] + ll, -1)
            e = (H0 - _entropy_t(post).mean(1)).cpu().numpy()
            r = (hb0 - _binary_entropy(post).mean(1)).cpu().numpy()
            eig[todo, p] = e[todo]
            resolve[todo, p] = r[todo]
            drift[todo, p] = (0.5 * (post.mean(1) - p0).abs().sum(-1)).cpu().numpy()[todo]
        return (eig, p0.cpu().numpy(), resolve) + ((drift,) if return_drift else ())

    samples = model.sample_labs(z0, n_samples).cpu().numpy()                # [n,S,L]
    hp = None if h_prev is None else h_prev.repeat_interleave(n_samples, 1)
    for p in range(P):
        todo = ~revealed[:, p]
        if not todo.any():
            continue
        feats = panel_of_lab == p
        rev2 = np.repeat(revealed, n_samples, 0).copy()
        rev2[:, p] = True
        labs_s = np.repeat(labs, n_samples, 0).copy()
        labs_s[:, feats] = samples.reshape(-1, samples.shape[-1])[:, feats]
        x = torch.as_tensor(build_step(np.repeat(vitals_t, n_samples, 0), labs_s, rev2, panel_of_lab), device=dev)
        z, _ = model.step(x, hp)
        ps = model.probs(z).reshape(n, n_samples, -1)
        e = (H0 - _entropy_t(ps).mean(1)).cpu().numpy()
        r = (hb0 - _binary_entropy(ps).mean(1)).cpu().numpy()
        eig[todo, p] = e[todo]
        resolve[todo, p] = r[todo]
        drift[todo, p] = (0.5 * (ps.mean(1) - p0).abs().sum(-1)).cpu().numpy()[todo]
    return (eig, p0.cpu().numpy(), resolve) + ((drift,) if return_drift else ())


def _binary_entropy(p):
    q = p.clamp(1e-6, 1 - 1e-6)          # 1 - 1e-12 rounds to 1.0 in float32 -> 0 * log(0) = nan
    return -(q * q.log() + (1 - q) * (1 - q).log())


@torch.no_grad()
def run_episodes(d: dict, meta: dict, model, policy: str, budget: float, n_samples: int = 32,
                 eps: float = 0.01, seed: int = 0, sim=None, keep_eig: bool = False):
    """Simulate the sequential ordering loop for every stay in d.

    policy: none | random | cheapest | fixed | eig | eig_cost | eig_cost_naive (ablation)
            | oracle_eig_cost (needs sim)
            | clinician (replays d["clin_reveal_t"], real data)
    Returns probs [n,T,K] (model posterior after each step), reveal_t [n,P], spent [n], and the
    exact Bayes posterior under the same orders when `sim` (the synthetic module) is given.
    """
    rng = np.random.default_rng(seed)
    dev = next(model.parameters()).device
    pol, cost, names = meta["panel_of_lab"], meta["panel_cost"], meta["panel_names"]
    n, T, _ = d["vitals"].shape
    P = len(cost)
    revealed = np.zeros((n, P), bool)
    reveal_t = np.full((n, P), T)
    spent = np.zeros(n)
    probs = np.zeros((n, T, meta["K"]), np.float32)
    bayes = np.zeros_like(probs) if sim is not None else None
    vl = sim.vital_loglik_cum(d["vitals"]) if sim is not None else None
    eig_log = []
    fixed_rank = np.array([FIXED_ORDER.index(nm) if nm in FIXED_ORDER else 99 for nm in names])
    h = None
    for t in range(T):
        afford = (~revealed) & d["available"] & (spent[:, None] + cost[None] <= budget + 1e-9)
        choice = np.full(n, -1)
        if policy in ("eig", "eig_cost", "eig_cost_naive"):
            scoring = "naive" if policy.endswith("naive") else "bayes"
            eig, _, _ = model_eig(model, h, d["vitals"][:, t], d["labs"], revealed, pol, n_samples, scoring)
            score = eig / cost if "cost" in policy else eig.copy()
            score[~afford | np.isnan(score)] = -np.inf
            best = score.argmax(1)
            ok = np.isfinite(score.max(1)) & (np.nan_to_num(eig[np.arange(n), best], nan=0) > eps)
            choice[ok] = best[ok]
            if keep_eig:
                eig_log.append((t, eig, revealed.copy(), afford.copy()))
        elif policy == "oracle_eig_cost":
            teig = np.stack([sim.true_eig(vl[:, t], d["labs"], sim.lab_mask_from_panels(revealed), p, 48, rng)
                             for p in range(P)], 1)
            score = teig / cost
            score[~afford] = -np.inf
            best = score.argmax(1)
            ok = np.isfinite(score.max(1)) & (teig[np.arange(n), best] > eps)
            choice[ok] = best[ok]
        elif policy == "random":
            r = np.where(afford, rng.random((n, P)), -1)
            choice = np.where(afford.any(1), r.argmax(1), -1)
        elif policy == "cheapest":
            c = np.where(afford, cost[None], np.inf)
            choice = np.where(afford.any(1), c.argmin(1), -1)
        elif policy == "fixed":
            r = np.where(afford, fixed_rank[None], 999)
            choice = np.where(afford.any(1), r.argmin(1), -1)
        elif policy == "clinician":                  # replay real order times (ignores budget)
            due = (d["clin_reveal_t"] == t) & ~revealed
            revealed |= due
            reveal_t[due] = t
            spent += (due * cost[None]).sum(1)
        elif policy != "none":
            raise ValueError(policy)

        sel = choice >= 0
        revealed[sel, choice[sel]] = True
        reveal_t[sel, choice[sel]] = t
        spent[sel] += cost[choice[sel]]
        x = torch.as_tensor(build_step(d["vitals"][:, t], d["labs"], revealed, pol), device=dev)
        z, h = model.step(x, h)
        probs[:, t] = model.probs(z).cpu().numpy()
        if sim is not None:
            bayes[:, t] = sim.posterior(vl[:, t], d["labs"], sim.lab_mask_from_panels(revealed))
    return {"probs": probs, "reveal_t": reveal_t, "spent": spent, "bayes": bayes,
            "n_tests": (reveal_t < T).sum(1), "eig_log": eig_log}

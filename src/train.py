"""Train a SeqDx model (softmax or evidential head + lab generator) on a stay-format dataset."""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn.functional as F

from src.config import get_device
from src.data.common import build_pre_sequence, build_sequence, random_reveal_times, to_t
from src.models.seqdx import SeqDx, evidential_loss


def train_model(train: dict, val: dict, meta: dict, head: str, seed: int, epochs: int = 40,
                batch: int = 128, lr: float = 2e-3, hidden: int = 64, mdn_weight: float = 0.5,
                kl_anneal: int = 10, kl_max: float = 0.01, p_order: float = 0.6, verbose: bool = False,
                device: str | torch.device | None = None, clin_mix: float = 0.0, consistency: float = 0.0):
    """meta: {K, V, L, P, panel_of_lab}. Fresh random ordering each epoch (data augmentation over
    which tests were ordered when). Keeps the epoch with the best validation diagnosis NLL.
    clin_mix: share of stays per epoch that use the real clinician order times (real data only).
    device: see src.config.get_device (auto | cpu | mps | cuda). Returns the model on that device.
    consistency: weight of the belief-consistency loss. At each step where results arrive, the target is
        the Bayes-rule update of the belief just before them, p(k|h_pre) * prod_l q(x_l | k, h_pre),
        held fixed (stop-gradient); the loss is KL(target || belief after the results)."""
    dev = get_device(device) if not isinstance(device, torch.device) else device
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SeqDx(meta["V"], meta["L"], meta["P"], meta["K"], hidden=hidden, head=head).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    pol = meta["panel_of_lab"]
    n, T = len(train["y"]), train["vitals"].shape[1]

    vr = random_reveal_times(len(val["y"]), T, val["available"], p_order, np.random.default_rng(999))
    vx, _ = build_sequence(val, vr, pol)
    vx, vy = to_t(vx, val["y"], device=dev)
    best, best_state, hist = np.inf, None, []

    for ep in range(epochs):
        model.train()
        reveal = random_reveal_times(n, T, train["available"], p_order, rng)
        if clin_mix > 0 and "clin_reveal_t" in train:
            use = rng.random(n) < clin_mix
            reveal[use] = train["clin_reveal_t"][use]
        x, tgt = build_sequence(train, reveal, pol)
        x, tgt, y, labs = to_t(x, tgt, train["y"], train["labs"], device=dev)
        if consistency > 0:
            xp, new = to_t(*build_pre_sequence(train, reveal, pol), device=dev)
        perm = torch.randperm(n, device=dev)
        kl_w = kl_max * min(1.0, ep / kl_anneal)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            l_cons = torch.zeros((), device=dev)
            if consistency > 0:
                z, l_cons = _encode_with_consistency(model, x[idx], xp[idx], new[idx], labs[idx])
            else:
                z, _ = model.encode(x[idx])                           # [b,T,H]
            yb = y[idx].long()
            if head == "softmax":
                l_cls = F.cross_entropy(model.logits(z).reshape(-1, model.K), yb.repeat_interleave(T))
            else:
                oh = F.one_hot(yb, model.K).float()[:, None].expand(-1, T, -1)
                l_cls = evidential_loss(model.alpha(z), oh, kl_w)
            lab_seq = labs[idx][:, None].expand(-1, T, -1)
            l_mdn = model.mdn_nll(z, lab_seq, tgt[idx])
            l_cc = model.cc_nll(z, yb[:, None].expand(-1, T), lab_seq, tgt[idx])
            loss = l_cls + mdn_weight * (l_mdn + l_cc) + consistency * l_cons
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            z, _ = model.encode(vx)
            p = model.probs(z)
            nll = -torch.log(p.gather(-1, vy.long()[:, None, None].expand(-1, T, 1)).clamp_min(1e-9)).mean().item()
            acc = (p[:, -1].argmax(-1) == vy).float().mean().item()
        hist.append({"epoch": ep, "loss": loss.item(), "val_nll": nll, "val_acc_last": acc})
        if verbose:
            print(f"[{head} s{seed}] ep {ep:2d} loss {loss.item():.3f} val_nll {nll:.3f} acc@6h {acc:.3f}")
        if nll < best and ep >= kl_anneal // 2:
            best, best_state = nll, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    model.eval()
    return model, hist


def _encode_with_consistency(model, x, xp, new, labs):
    """Step-by-step encode (same result as model.encode) plus the belief-consistency loss."""
    h, zs, losses = None, [], []
    T = x.shape[1]
    for t in range(T):
        rows = new[:, t].sum(-1) > 0
        if rows.any():
            hp = None if h is None else h[:, rows]
            zp, _ = model.step(xp[rows, t], hp)
            with torch.no_grad():
                logp = model.probs(zp).clamp_min(1e-9).log()
                mu, log_sd = model.cc_params(zp)                      # [r,K,L]
                xl = labs[rows][:, None]
                ll = (-0.5 * ((xl - mu) / log_sd.exp()) ** 2 - log_sd) * new[rows, t][:, None]
                target = torch.softmax(logp + ll.sum(-1), -1)
        z, h = model.step(x[:, t], h)
        zs.append(z)
        if rows.any():
            logq = model.probs(z[rows]).clamp_min(1e-9).log()
            losses.append((target * (target.clamp_min(1e-9).log() - logq)).sum(-1))
    l = torch.cat(losses).mean() if losses else torch.zeros((), device=x.device)
    return torch.stack(zs, 1), l

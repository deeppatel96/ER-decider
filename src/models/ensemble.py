"""Deep ensemble of SeqDx models that plugs into the same acquisition code as one model.

probs      : average of members' class probabilities
cc_params  : per class and lab, the members' Gaussians are moment-matched into one Gaussian
             (still a valid density, so Bayes-rule EIG stays consistent)
model_mi   : model (epistemic) uncertainty = H(mean p) - mean H(p_m), the members' disagreement
Naive what-if scoring is not supported (no ensemble MDN sampler).
"""
from __future__ import annotations

import torch
from torch import nn


class Ensemble(nn.Module):
    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)
        self.K = members[0].K
        self.head = "ensemble"

    def step(self, x_t, h=None):
        h = h if h is not None else [None] * len(self.members)
        out = [m.step(x_t, hm) for m, hm in zip(self.members, h)]
        return torch.stack([z for z, _ in out]), [hm for _, hm in out]

    def encode(self, x, h0=None):
        out = [m.encode(x) for m in self.members]
        return torch.stack([z for z, _ in out]), [h for _, h in out]

    def member_probs(self, z):
        return torch.stack([m.probs(zm) for m, zm in zip(self.members, z)])

    def probs(self, z):
        return self.member_probs(z).mean(0)

    def model_mi(self, z):
        pm = self.member_probs(z)
        ent = lambda p: -(p * p.clamp_min(1e-12).log()).sum(-1)
        return ent(pm.mean(0)) - ent(pm).mean(0)

    def cc_params(self, z):
        mus, vars_ = [], []
        for m, zm in zip(self.members, z):
            mu, ls = m.cc_params(zm)
            mus.append(mu)
            vars_.append((2 * ls).exp())
        mu = torch.stack(mus)
        mean = mu.mean(0)
        var = (torch.stack(vars_) + mu ** 2).mean(0) - mean ** 2
        return mean, 0.5 * var.clamp_min(1e-6).log()

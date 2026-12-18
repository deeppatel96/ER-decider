"""Sequential diagnosis network: GRU encoder + diagnosis head + lab-result generator.

Input at step t: x_t = [vitals_t, revealed lab values (0 if hidden), panel-revealed mask].
Heads on the GRU state z_t:
  * diagnosis head: softmax (point estimate) or evidential (Dirichlet concentration alpha)
  * class-conditional lab head ("CC"): Gaussian p(labs | y=k, history up to t) for every class k.
    Combined with the diagnosis head by Bayes' rule this gives a *consistent* what-if model:
    p(x) = sum_k p(k|h) p(x|k,h) and p(k|h,x) ∝ p(k|h) p(x|k,h), so expected beliefs after a
    hypothetical result equal current beliefs and expected information gain is never negative.
  * MDN head (ablation, "naive" scoring): mixture of Gaussians p(labs | history) whose samples are
    fed back through the GRU; not guaranteed consistent with the diagnosis head.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SeqDx(nn.Module):
    def __init__(self, n_vitals: int, n_labs: int, n_panels: int, n_classes: int,
                 hidden: int = 64, layers: int = 2, head: str = "softmax", n_mix: int = 5,
                 dropout: float = 0.1):
        super().__init__()
        assert head in ("softmax", "evidential")
        self.head, self.K, self.L, self.M = head, n_classes, n_labs, n_mix
        self.n_in = n_vitals + n_labs + n_panels
        self.inp = nn.Sequential(nn.Linear(self.n_in, hidden), nn.ReLU())
        self.gru = nn.GRU(hidden, hidden, layers, batch_first=True, dropout=dropout)
        self.cls = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, n_classes))
        self.mdn = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, n_mix + 2 * n_mix * n_labs))
        self.cc = nn.Sequential(nn.Linear(hidden + n_classes, hidden), nn.ReLU(),
                                nn.Linear(hidden, 2 * n_labs))

    # ---- encoder -------------------------------------------------------------------------
    def encode(self, x: torch.Tensor, h0=None):
        """x [n,T,F] -> z [n,T,H], h [layers,n,H]."""
        return self.gru(self.inp(x), h0)

    def step(self, x_t: torch.Tensor, h=None):
        """One 30-min step. x_t [n,F] -> z_t [n,H], h."""
        z, h = self.gru(self.inp(x_t).unsqueeze(1), h)
        return z.squeeze(1), h

    # ---- diagnosis head -----------------------------------------------------------------
    def logits(self, z):
        return self.cls(z)

    def alpha(self, z):
        """Dirichlet concentration (evidential head only): alpha = 1 + evidence."""
        return F.softplus(self.cls(z)) + 1.0

    def probs(self, z):
        """Predictive class probabilities (Dirichlet mean for the evidential head)."""
        if self.head == "softmax":
            return torch.softmax(self.cls(z), -1)
        a = self.alpha(z)
        return a / a.sum(-1, keepdim=True)

    # ---- class-conditional lab head (consistent scoring) -----------------------------------
    def cc_params(self, z):
        """z [...,H] -> mean, log_sd of each lab for every class: [...,K,L] each."""
        K = self.K
        zk = z.unsqueeze(-2).expand(*z.shape[:-1], K, z.shape[-1])
        onehot = torch.eye(K, device=z.device).expand(*z.shape[:-1], K, K)
        out = self.cc(torch.cat([zk, onehot], -1))
        return out[..., :self.L], out[..., self.L:].clamp(-3, 2)

    def cc_nll(self, z, y, labs, mask):
        """-log p(labs[mask] | y, z), averaged over lab entries. z [...,H]; y [...] long."""
        mu, log_sd = self.cc_params(z)
        idx = y[..., None, None].expand(*y.shape, 1, self.L)
        mu, log_sd = mu.gather(-2, idx).squeeze(-2), log_sd.gather(-2, idx).squeeze(-2)
        ll = -0.5 * ((labs - mu) / log_sd.exp()) ** 2 - log_sd - 0.5 * math.log(2 * math.pi)
        return -(ll * mask).sum() / mask.sum().clamp(min=1)

    # ---- lab generator (MDN) ------------------------------------------------------------
    def mdn_params(self, z):
        out = self.mdn(z)
        M, L = self.M, self.L
        logit_pi = out[..., :M]
        mu = out[..., M:M + M * L].reshape(*z.shape[:-1], M, L)
        log_sd = out[..., M + M * L:].reshape(*z.shape[:-1], M, L).clamp(-4, 3)
        return logit_pi, mu, log_sd

    def mdn_nll(self, z, labs, mask):
        """-log p(labs[mask] | z) under the mixture, averaged over rows with any target.

        z [..., H]; labs [..., L]; mask [..., L] float (1 = lab is a training target here).
        """
        logit_pi, mu, log_sd = self.mdn_params(z)
        x = labs.unsqueeze(-2)                                         # [...,1,L]
        ll = (-0.5 * ((x - mu) / log_sd.exp()) ** 2 - log_sd - 0.5 * math.log(2 * math.pi))
        ll = (ll * mask.unsqueeze(-2)).sum(-1)                         # [...,M]
        ll = torch.logsumexp(torch.log_softmax(logit_pi, -1) + ll, -1)  # [...]
        has = (mask.sum(-1) > 0).float()
        return -(ll * has).sum() / has.sum().clamp(min=1)

    @torch.no_grad()
    def sample_labs(self, z, n_samples: int):
        """Draw lab vectors from p(labs | z): z [n,H] -> [n,S,L] (one mixture component per draw,
        so the panels within a draw are jointly consistent)."""
        logit_pi, mu, log_sd = self.mdn_params(z)
        comp = torch.distributions.Categorical(logits=logit_pi).sample((n_samples,)).T  # [n,S]
        idx = comp[..., None].expand(-1, -1, self.L)
        m = torch.gather(mu, 1, idx)
        s = torch.gather(log_sd.exp(), 1, idx)
        return m + s * torch.randn_like(m)


# ---- losses ---------------------------------------------------------------------------------
def evidential_loss(alpha: torch.Tensor, y_onehot: torch.Tensor, kl_weight: float) -> torch.Tensor:
    """Sensoy et al. (2018) evidential loss, digamma (Bayes risk of cross-entropy) form,
    plus KL(Dir(alpha_tilde) || Dir(1)) that shrinks evidence for the wrong classes."""
    S = alpha.sum(-1, keepdim=True)
    nll = (y_onehot * (torch.digamma(S) - torch.digamma(alpha))).sum(-1)
    a_t = y_onehot + (1 - y_onehot) * alpha                      # remove evidence of the true class
    S_t = a_t.sum(-1)
    K = alpha.shape[-1]
    kl = (torch.lgamma(S_t) - math.lgamma(K) - torch.lgamma(a_t).sum(-1)
          + ((a_t - 1) * (torch.digamma(a_t) - torch.digamma(S_t.unsqueeze(-1)))).sum(-1))
    return (nll + kl_weight * kl).mean()


def dirichlet_uncertainty(alpha: torch.Tensor):
    """Split total predictive entropy of a Dirichlet into expected entropy (aleatoric-like)
    and mutual information between y and p (model / epistemic). Returns (total, expected, mi)."""
    S = alpha.sum(-1, keepdim=True)
    p = alpha / S
    total = -(p * p.clamp_min(1e-12).log()).sum(-1)
    expected = (p * (torch.digamma(S + 1) - torch.digamma(alpha + 1))).sum(-1)
    return total, expected, total - expected

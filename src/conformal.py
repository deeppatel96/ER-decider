"""Split conformal prediction sets.

Default score (LAC, Sadinle et al. 2019): s(p, k) = 1 - p_k. The set for a new case is
{k : s(p, k) <= q} = {k : p_k >= 1 - q}, plus the top class so it is never empty. With n exchangeable
calibration cases and q the ceil((n+1)(1-alpha))/n empirical quantile, P(y in set) >= 1 - alpha.
"aps" (Romano et al. 2020; cumulative mass down to the true class) is kept for comparison.
"""
from __future__ import annotations

import numpy as np

SCORE = "lac"


def scores(p: np.ndarray, y: np.ndarray, kind: str = SCORE) -> np.ndarray:
    if kind == "lac":
        return 1 - p[np.arange(len(y)), y]
    order = np.argsort(-p, 1)
    cum = np.take_along_axis(p, order, 1).cumsum(1)
    rank = np.argmax(order == y[:, None], 1)
    return cum[np.arange(len(y)), rank]


def calibrate(s: np.ndarray, alpha: float = 0.1) -> float:
    n = len(s)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(s, level, method="higher"))


def sets(p: np.ndarray, q: float, kind: str = SCORE) -> np.ndarray:
    """Boolean [n,K]: class k is in the set. Always contains at least the top class."""
    if kind == "lac":
        out = (1 - p) <= q + 1e-12
    else:
        order = np.argsort(-p, 1)
        cum = np.take_along_axis(p, order, 1).cumsum(1)
        out = np.zeros_like(p, bool)
        np.put_along_axis(out, order, cum <= q + 1e-12, 1)
    out[np.arange(len(p)), p.argmax(1)] = True
    return out


def coverage_and_size(s: np.ndarray, y: np.ndarray):
    return float(s[np.arange(len(y)), y].mean()), float(s.sum(1).mean())

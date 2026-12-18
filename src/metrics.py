"""Evaluation metrics on class-probability arrays."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def ece(p: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    """Top-label expected calibration error."""
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    err = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            err += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(err)


def nll(p: np.ndarray, y: np.ndarray) -> float:
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-9, None)).mean())


def kl(p_true: np.ndarray, p_model: np.ndarray) -> float:
    """Mean KL(p_true || p_model): how far the model posterior is from the exact one."""
    pt = np.clip(p_true, 1e-12, None)
    return float((pt * (np.log(pt) - np.log(np.clip(p_model, 1e-12, None)))).sum(1).mean())


def summary(p: np.ndarray, y: np.ndarray, p_true: np.ndarray | None = None) -> dict:
    out = {"acc": float((p.argmax(1) == y).mean()),
           "macro_f1": float(f1_score(y, p.argmax(1), average="macro")),
           "nll": nll(p, y), "ece": ece(p, y),
           "brier": float(((p - np.eye(p.shape[1])[y]) ** 2).sum(1).mean())}
    present = np.unique(y)
    if len(present) == p.shape[1]:
        onehot = np.eye(p.shape[1])[y]
        out["macro_auroc"] = float(roc_auc_score(onehot, p, average="macro"))
        out["macro_auprc"] = float(average_precision_score(onehot, p, average="macro"))
    if p_true is not None:
        out["kl_to_bayes"] = kl(p_true, p)
    return out

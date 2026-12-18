"""Leakage checks. Run: python -m pytest tests/ -q   (or python tests/test_leakage.py)

1. Split leakage: train / val / test stays are disjoint (no identical stay in two splits).
2. Temporal leakage: the model's output at step t is unchanged when we alter
   (a) vitals after t, (b) lab values of panels not yet ordered by t.
3. EIG leakage: the information-gain scores at step t do not depend on the hidden true values of
   panels that have not been ordered (they must come from the generator's samples only).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.acquire import model_eig  # noqa: E402
from src.data import synthetic  # noqa: E402
from src.data.common import build_sequence, random_reveal_times  # noqa: E402
from src.models.seqdx import SeqDx  # noqa: E402

S = synthetic.get("easy")
SPLIT_SEEDS = {"train": 1, "val": 2, "test": 3}   # as in src/experiments/synthetic_core.py
N = {"train": 8000, "val": 2000, "test": 2000}


def _model(head="softmax"):
    torch.manual_seed(0)
    path = Path(__file__).resolve().parents[1] / "results" / "synthetic" / "easy" / "models" / f"{head}_s0.pt"
    m = SeqDx(S.V, S.L, S.P, S.K, head=head)
    if path.exists():
        m.load_state_dict(torch.load(path, map_location="cpu"))
    return m.eval()


def test_splits_disjoint():
    seeds = list(SPLIT_SEEDS.values())
    assert len(set(seeds)) == len(seeds), "splits reuse a random seed"
    rows = {k: S.sample(N[k], s) for k, s in SPLIT_SEEDS.items()}
    keys = {k: {r.tobytes() for r in np.concatenate([d["vitals"].reshape(len(d["y"]), -1), d["labs"]], 1)}
            for k, d in rows.items()}
    assert not keys["train"] & keys["val"]
    assert not keys["train"] & keys["test"]
    assert not keys["val"] & keys["test"]


def test_no_future_or_unordered_leakage():
    d = S.sample(64, 11)
    T = S.T_STEPS
    reveal = random_reveal_times(64, T, d["available"], 0.6, np.random.default_rng(0))
    x, _ = build_sequence(d, reveal, S.PANEL_OF_LAB)
    rng = np.random.default_rng(1)
    for head in ("softmax", "evidential"):
        m = _model(head)
        with torch.no_grad():
            base = m.probs(m.encode(torch.as_tensor(x))[0]).numpy()
        for t in [0, 3, 7]:
            d2 = {k: v.copy() for k, v in d.items()}
            d2["vitals"][:, t + 1:] += 5 * rng.standard_normal(d2["vitals"][:, t + 1:].shape)  # future vitals
            hidden = ~(reveal <= t)[:, S.PANEL_OF_LAB]                                            # unordered labs
            d2["labs"][hidden] += 5 * rng.standard_normal(hidden.sum())
            x2, _ = build_sequence(d2, reveal, S.PANEL_OF_LAB)
            with torch.no_grad():
                out = m.probs(m.encode(torch.as_tensor(x2))[0]).numpy()
            assert np.allclose(out[:, : t + 1], base[:, : t + 1], atol=1e-6), f"{head}: leak at t={t}"


def test_eig_uses_no_hidden_lab_values():
    d = S.sample(32, 12)
    m = _model("softmax")
    revealed = np.zeros((32, S.P), bool)
    revealed[:, 0] = True                                    # CBC ordered, everything else hidden
    labs2 = d["labs"].copy()
    labs2[:, S.PANEL_OF_LAB != 0] += 10.0                   # change only hidden values
    torch.manual_seed(5)
    e1, _, _ = model_eig(m, None, d["vitals"][:, 0], d["labs"], revealed, S.PANEL_OF_LAB, 16)
    torch.manual_seed(5)
    e2, _, _ = model_eig(m, None, d["vitals"][:, 0], labs2, revealed, S.PANEL_OF_LAB, 16)
    assert np.allclose(np.nan_to_num(e1), np.nan_to_num(e2), atol=1e-5)


if __name__ == "__main__":
    for f in (test_splits_disjoint, test_no_future_or_unordered_leakage, test_eig_uses_no_hidden_lab_values):
        f()
        print("PASS", f.__name__)

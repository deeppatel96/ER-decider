"""Shared matplotlib style for report figures (validated categorical order, recessive axes)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

FIG_DIR = Path(__file__).resolve().parents[1] / "results" / "figures"

# Categorical slots in fixed order (never cycled); text never wears series colors.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIVERGING = LinearSegmentedColormap.from_list(
    "bluegrayred", ["#1757ac", "#6aabf1", "#efefef", "#f28b8c", "#c22e30"])
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#f4f8fe"] + SEQ_BLUE)


def setup():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
        "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
        "ytick.color": TEXT2, "text.color": TEXT, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "lines.linewidth": 2, "legend.frameon": False,
        "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight",
    })


def save(fig, name: str):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"{name}.{ext}")
    plt.close(fig)
    return FIG_DIR / f"{name}.png"

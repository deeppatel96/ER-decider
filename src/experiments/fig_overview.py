"""Method overview schematic (Figure 1): timeline -> GRU -> EIG/$ ranking -> conformal stopping.

All numbers drawn here are illustrative, not results.
Run: python -m src.experiments.fig_overview
"""
from __future__ import annotations

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from src import viz

W, H = 7.5, 2.4               # figure size (in); axes data coords are inches
ACC = viz.SERIES[0]           # single accent for "ours"
FILL, EDGE, INNER = "#f4f4f4", "#c8c8c8", "#ffffff"
FS, FT = 7.5, 9               # body / title font sizes

Y0, Y1 = 0.42, 2.34           # box bottom / top
BOXES = [(0.04, 1.74), (1.98, 1.72), (3.92, 1.92), (6.06, 1.40)]  # (x, width)


def rbox(ax, x, y, w, h, fc=FILL, ec=EDGE, lw=0.8, r=0.06, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, zorder=z))


def arrow(ax, p, q, **kw):
    style = dict(arrowstyle="-|>", mutation_scale=9, lw=1.1, color=viz.TEXT2,
                 shrinkA=0, shrinkB=0, zorder=5)
    style.update(kw)
    ax.add_patch(FancyArrowPatch(p, q, **style))


def title(ax, i, text):
    x, w = BOXES[i]
    ax.text(x + w / 2, Y1 - 0.1, text, ha="center", va="top", fontsize=FT, weight="bold")


def timeline(ax):
    x, w = BOXES[0]
    title(ax, 0, "1. Patient timeline")
    lx = x + 0.1                      # row labels
    t0, t1 = x + 0.66, x + w - 0.16   # axis extent: 0 h .. 6 h
    dt = (t1 - t0) / 12
    rows = [("Vitals", list(range(12)), viz.TEXT2, "|"),
            ("BMP", [0, 6], ACC, "s"),
            ("CBC", [0], ACC, "s"),
            ("Troponin", [2, 8], ACC, "s")]
    ys = [1.88, 1.6, 1.32, 1.04]
    for (name, steps, c, m), yy in zip(rows, ys):
        ax.text(lx, yy, name, ha="left", va="center", fontsize=FS, color=viz.TEXT)
        ax.plot([t0, t1], [yy, yy], color=viz.GRID, lw=0.6, zorder=2)
        for s in steps:
            ax.plot(t0 + s * dt, yy, marker=m, ms=4.5 if m == "s" else 6,
                    mec=c, mfc=c, mew=1.0, ls="none", zorder=3)
    ya = 0.8
    ax.plot([t0, t1], [ya, ya], color=viz.TEXT2, lw=0.8, zorder=2)
    for s in range(13):
        ax.plot([t0 + s * dt] * 2, [ya, ya + (0.06 if s % 6 == 0 else 0.035)],
                color=viz.TEXT2, lw=0.7)
    for s, lab in [(0, "0 h"), (6, "3 h"), (12, "6 h")]:
        ax.text(t0 + s * dt, ya - 0.05, lab, ha="center", va="top", fontsize=FS, color=viz.TEXT2)
    ax.text(lx, ya, "30-min\nsteps", ha="left", va="center", fontsize=FS,
            color=viz.TEXT2, linespacing=0.95)


def gru(ax):
    x, w = BOXES[1]
    title(ax, 1, "2. Sequential GRU")
    ax.text(x + w / 2, 1.98, "[vitals, revealed labs, mask]", ha="center", va="center",
            fontsize=FS, color=viz.TEXT2)
    arrow(ax, (x + w / 2, 1.89), (x + w / 2, 1.78), mutation_scale=7, lw=0.9)
    rbox(ax, x + 0.2, 1.5, w - 0.4, 0.28, fc=INNER, ec=ACC, lw=1.1, r=0.05, z=3)
    ax.text(x + w / 2, 1.64, r"2-layer GRU $\rightarrow h_t$", ha="center", va="center",
            fontsize=FS, zorder=4)
    arrow(ax, (x + w / 2, 1.5), (x + w / 2, 1.39), mutation_scale=7, lw=0.9)
    # belief head: tiny horizontal bar chart
    ax.text(x + 0.1, 1.34, r"belief $\pi_t$", ha="left", va="center", fontsize=FS, weight="bold")
    names = ["ACS/cardiopulm.", "sepsis", "acute HF", "neuro", "renal/metab."]
    probs = [0.12, 0.31, 0.06, 0.04, 0.47]
    bx, bw, by, bh = x + 0.98, 0.62, 1.2, 0.12
    for k, (n, p) in enumerate(zip(names, probs)):
        yy = by - k * bh
        ax.text(bx - 0.04, yy, n, ha="right", va="center", fontsize=FS,
                color=viz.TEXT2)
        ax.add_patch(FancyBboxPatch((bx, yy - 0.04), bw * p / max(probs), 0.08,
                                    boxstyle="square,pad=0", fc=ACC, ec="none", zorder=3))
    ax.text(x + w / 2, 0.47, r"result head $q(x \mid y{=}k, h_t)$", ha="center",
            va="bottom", fontsize=FS)


def ranking(ax):
    x, w = BOXES[2]
    title(ax, 2, "3. Which test next?")
    cols = [x + 0.14, x + 1.3, x + w - 0.14]
    yh = 1.94
    for c, t, ha in zip(cols, ["panel", "price", "EIG / \\$"], ["left", "right", "right"]):
        ax.text(c, yh, t, ha=ha, va="center", fontsize=FS, color=viz.TEXT2)
    ax.plot([x + 0.1, x + w - 0.1], [yh - 0.1, yh - 0.1], color=EDGE, lw=0.7)
    rows = [("BMP", "$8.46", "0.031"), ("Troponin", "$12.47", "0.018"),
            ("CBC", "$7.77", "0.009"), ("ABG", "$26.07", "0.004")]
    for i, (p, c, e) in enumerate(rows):
        yy = yh - 0.27 - i * 0.215
        if i == 0:
            rbox(ax, x + 0.08, yy - 0.095, w - 0.16, 0.19, fc="#dceafb", ec=ACC, lw=0.9,
                 r=0.04, z=2)
        wt = "bold" if i == 0 else "normal"
        ax.text(cols[0], yy, f"{i + 1}. {p}", ha="left", va="center", fontsize=FS, weight=wt, zorder=4)
        ax.text(cols[1], yy, c.replace("$", "\\$"), ha="right", va="center", fontsize=FS,
                weight=wt, zorder=4)
        ax.text(cols[2], yy, e, ha="right", va="center", fontsize=FS, weight=wt, zorder=4)
    ax.text(x + w / 2, 0.69, "EIG via Bayes' rule:\nnever negative", ha="center", va="center",
            fontsize=FS, linespacing=1.0)
    ax.text(x + w - 0.1, 0.47, "illustrative", ha="right", va="bottom", fontsize=FS,
            style="italic", color=viz.TEXT2)


def stopping(ax):
    x, w = BOXES[3]
    title(ax, 3, "4. When to stop?")
    ax.text(x + w / 2, 1.97, "conformal set", ha="center", va="center", fontsize=FS,
            color=viz.TEXT2)
    for i, lab in enumerate(["renal / metabolic", "sepsis"]):
        yy = 1.71 - i * 0.27
        rbox(ax, x + 0.12, yy - 0.1, w - 0.24, 0.2, fc="#dceafb", ec=ACC, lw=0.9, r=0.09, z=2)
        ax.text(x + w / 2, yy, lab, ha="center", va="center", fontsize=FS, zorder=3)
    ax.text(x + 0.1, 1.1, "Stop when the set\nhas one diagnosis\n(threshold: split A).\n"
            "Report set calibrated\non split B.", ha="left", va="top", fontsize=FS,
            linespacing=1.1)


def main():
    viz.setup()
    plt = viz.plt
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    for x, w in BOXES:
        rbox(ax, x, Y0, w, Y1 - Y0)
    timeline(ax)
    gru(ax)
    ranking(ax)
    stopping(ax)
    ym = 1.5
    for (xa, wa), (xb, _) in zip(BOXES[:-1], BOXES[1:]):
        arrow(ax, (xa + wa + 0.02, ym), (xb - 0.02, ym))
    # feedback loop: box 3 bottom -> box 1 bottom
    x3 = BOXES[2][0] + BOXES[2][1] / 2
    x1 = BOXES[0][0] + BOXES[0][1] / 2
    yl = 0.16
    ax.plot([x3, x3, x1], [Y0 - 0.02, yl, yl], color=ACC, lw=1.1, zorder=5)
    arrow(ax, (x1, yl), (x1, Y0 - 0.02), color=ACC)
    ax.text((x1 + x3) / 2, yl + 0.04, "order panel, observe result", ha="center",
            va="bottom", fontsize=FS, color=viz.TEXT)
    print(viz.save(fig, "overview"))


if __name__ == "__main__":
    main()

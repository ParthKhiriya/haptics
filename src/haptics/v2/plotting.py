"""Figure style of the round-2 figures (same look and colour roles as analysis/step3_figures/make_figures.py)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

OURS, PRIOR, BASE, REAL = "#257de0", "#f47230", "#9c9c9c", "#191919"     # roles: ours, prior work, baselines, real
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
_FONTS = {f.name for f in font_manager.fontManager.ttflist}
STYLE = {
    "font.family": [f for f in ("Segoe UI", "DejaVu Sans") if f in _FONTS], "font.size": 10.5,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
    "legend.frameon": False, "legend.fontsize": 9.5, "lines.linewidth": 2.0, "savefig.facecolor": "white",
    "figure.facecolor": "white",
}


def role(method: str) -> str:
    if method.startswith(("B4", "B5")):
        return PRIOR
    return BASE if method.startswith("B") else OURS


def save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path.with_suffix('.png')}")


def spread(values, gap: float) -> list[float]:
    """Label positions close to ``values`` but at least ``gap`` apart (same order as the input)."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    pos = [values[i] for i in order]
    for _ in range(200):                                     # push close neighbours apart, evenly to both sides
        moved = False
        for a in range(len(pos) - 1):
            d = gap - (pos[a + 1] - pos[a])
            if d > 1e-9:
                pos[a], pos[a + 1], moved = pos[a] - d / 2, pos[a + 1] + d / 2, True
        if not moved:
            break
    out = [0.0] * len(values)
    for i, v in zip(order, pos):
        out[i] = v
    return out

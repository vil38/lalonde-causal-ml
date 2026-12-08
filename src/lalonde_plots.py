"""Shared plot style for report figures (colors validated for color-blind safety)."""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

# Colors taken from the template deck's own charts: maroon, teal, gold.
# Color-blind check: all three pairs are well separated. Gold is light on white,
# so keep legends and direct labels on every figure (the notebook does).
COL = {"NSW treated": "#7A1315", "NSW control": "#1F6F78", "CPS control": "#C9962C"}
MAROON = "#7A1315"   # deck accent for titles and rules
INK, GRAY, GRID = "#262626", "#5C6663", "#E4E1DD"


def set_style() -> None:
    mpl.rcParams.update({
        "text.parse_math": False,  # dollar signs in labels are not math
        "font.family": "serif",
        "font.serif": ["Georgia", "DejaVu Serif"],
        "axes.edgecolor": GRAY, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": GRAY, "ytick.color": GRAY,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 10, "legend.frameon": False, "legend.fontsize": 9,
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "lines.linewidth": 2,
    })


def dollars(ax, axis: str = "x") -> None:
    fmt = FuncFormatter(lambda v, _: f"${v:,.0f}")
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(fmt)


def save_fig(fig, name: str, root: Path) -> Path:
    out = Path(root) / "report" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.png"
    fig.savefig(path)
    return path

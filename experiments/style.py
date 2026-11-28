"""One visual system for every figure: poster tiles, report and demo.

Palette: a felt poker table on warm paper. Each solver keeps the same color
everywhere (poster, report, live demo) so viewers learn the legend once.
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

PAPER = "#F6F3EC"
INK = "#14202B"
MUTED = "#5C6670"
RULE = "#D9D3C7"
FELT = "#0F5B44"
GOLD = "#C8A24A"
CARD_RED = "#B8323A"

COLORS = {
    "cfr": "#2E5EAA",
    "cfr_plus": "#0F8A63",
    "dcfr": "#6E4AB0",
    "mccfr_es": "#E07B24",
    "mccfr_os": "#C23B3B",
    "qlearning": "#8A8F98",
}
LABELS = {
    "cfr": "CFR",
    "cfr_plus": "CFR+",
    "dcfr": "Discounted CFR",
    "mccfr_es": "MCCFR · external",
    "mccfr_os": "MCCFR · outcome",
    "qlearning": "Q-learning (self-play)",
}
LINESTYLES = {"qlearning": (0, (4, 2))}


def apply(scale: float = 1.0) -> None:
    """Set matplotlib defaults. scale > 1 for print-size poster figures."""
    mpl.rcParams.update({
        "font.family": "Inter",
        "font.size": 13 * scale,
        "axes.titlesize": 15 * scale,
        "axes.titleweight": "semibold",
        "axes.labelsize": 13 * scale,
        "axes.labelcolor": INK,
        "axes.edgecolor": MUTED,
        "axes.linewidth": 0.9,
        "axes.facecolor": PAPER,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": RULE,
        "grid.linewidth": 0.7,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 11 * scale,
        "ytick.labelsize": 11 * scale,
        "legend.frameon": False,
        "legend.fontsize": 11.5 * scale,
        "figure.facecolor": PAPER,
        "savefig.facecolor": PAPER,
        "savefig.dpi": 300,
        "lines.linewidth": 2.4,
        "text.color": INK,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Inter",
        "mathtext.it": "Inter:italic",
    })


def new_figure(w: float = 9, h: float = 5.2, scale: float = 1.0):
    apply(scale)
    return plt.subplots(figsize=(w, h), constrained_layout=True)

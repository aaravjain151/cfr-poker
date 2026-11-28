"""One visual system for every figure: poster tiles, report and demo.

Built on Aarav's Style Library (neutral-monochrome-palette, kit-case-study,
tracked-eyebrow-label, radius-and-shadow-scale): pure neutrals, depth from grey
wells and hairlines, Geist type, and ONE accent (card red) reserved for the
method the poster is about and for the bluff. Solvers are told apart by grey
value AND dash pattern, so every chart still reads in black-and-white print.
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

# neutral ramp (Style Library tokens)
WHITE = "#ffffff"
SURFACE = "#fafafa"
WELL = "#f5f5f5"
PLATE = "#f2f2f2"
HAIRLINE = "#e5e5e5"
INK = "#171717"
BODY = "#404040"
SECONDARY = "#525252"
MUTED = "#6b6b6b"          # shipped muted: passes on every light ground
FAINT = "#a3a3a3"          # lines only, never text
ACCENT = "#c62f36"         # card red: CFR+, the bluff, the one thing to look at
ACCENT_TINT = "#f6dcdd"
DARK_BAND = "#1c1c1c"

# kept for older call sites
PAPER, RULE, CARD_RED, GOLD, FELT = WHITE, HAIRLINE, ACCENT, FAINT, INK

COLORS = {
    "cfr_plus": ACCENT,
    "dcfr": INK,
    "cfr": MUTED,
    "mccfr_es": INK,
    "mccfr_os": MUTED,
    "qlearning": FAINT,
}
TEXT_COLORS = {**COLORS, "qlearning": MUTED}   # label text must pass contrast
LINESTYLES = {
    "mccfr_es": (0, (6, 3)),
    "mccfr_os": (0, (6, 3)),
    "qlearning": (0, (1.2, 2.4)),
}
WIDTHS = {"cfr_plus": 3.4, "dcfr": 2.6, "cfr": 2.6, "mccfr_es": 2.4, "mccfr_os": 2.4, "qlearning": 2.6}
LABELS = {
    "cfr": "CFR",
    "cfr_plus": "CFR+",
    "dcfr": "Discounted CFR",
    "mccfr_es": "MCCFR · external",
    "mccfr_os": "MCCFR · outcome",
    "qlearning": "Q-learning",
}


def apply(scale: float = 1.0) -> None:
    """Set matplotlib defaults. scale > 1 for print-size poster figures."""
    mpl.rcParams.update({
        "font.family": ["Geist", "DejaVu Sans"],   # fallback covers Greek and superscripts
        "font.size": 13 * scale,
        "axes.titlesize": 13 * scale,
        "axes.titleweight": "medium",
        "axes.titlelocation": "left",
        "axes.titlecolor": INK,
        "axes.labelsize": 12.5 * scale,
        "axes.labelcolor": SECONDARY,
        "axes.edgecolor": FAINT,
        "axes.linewidth": 0.8,
        "axes.facecolor": WHITE,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": HAIRLINE,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 11.5 * scale,
        "ytick.labelsize": 11.5 * scale,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.minor.size": 0,
        "ytick.minor.size": 0,
        "legend.frameon": False,
        "legend.fontsize": 11.5 * scale,
        "legend.labelcolor": BODY,
        "figure.facecolor": WHITE,
        "savefig.facecolor": WHITE,
        "savefig.dpi": 300,
        "lines.linewidth": 2.6,
        "lines.solid_capstyle": "round",
        "text.color": INK,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Geist",
        "mathtext.it": "Geist",
    })


def new_figure(w: float = 9, h: float = 5.2, scale: float = 1.0):
    apply(scale)
    return plt.subplots(figsize=(w, h), constrained_layout=True)


def line(ax, x, y, solver: str, **kw):
    return ax.plot(x, y, color=COLORS[solver], lw=WIDTHS[solver],
                   ls=LINESTYLES.get(solver, "-"), **kw)

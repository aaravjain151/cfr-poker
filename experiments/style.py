"""One visual system for every figure: poster tiles, report and demo.

Built on Aarav's Style Library (neutral-monochrome-palette, kit-case-study,
dark-band-alternation, annotation-marks): pure neutrals, depth from grey
wells and hairlines, Geist type, and ONE accent (card red) reserved for the
method the poster is about and for the bluff. Solvers are told apart by grey
value AND dash pattern, so every chart still reads in black-and-white print.

Call ``apply(scale, dark=...)`` before creating a figure; it also switches the
module-level colour constants, so figure code can stay theme-agnostic.
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, FancyArrowPatch

LIGHT = dict(BG="#ffffff", SURFACE="#fafafa", WELL="#f5f5f5", PLATE="#f2f2f2", HAIRLINE="#e5e5e5",
             INK="#171717", BODY="#404040", SECONDARY="#525252", MUTED="#6b6b6b", FAINT="#a3a3a3",
             ACCENT="#c62f36", ACCENT_TINT="#f6dcdd")
DARK = dict(BG="#1c1c1c", SURFACE="#232323", WELL="#262626", PLATE="#2a2a2a", HAIRLINE="#333333",
            INK="#ffffff", BODY="#d2d2d2", SECONDARY="#bdbdbd", MUTED="#a4a4a4", FAINT="#6b6b6b",
            ACCENT="#ef5a60", ACCENT_TINT="#4a2224")

# module-level tokens (switched by apply)
BG = SURFACE = WELL = PLATE = HAIRLINE = INK = BODY = SECONDARY = MUTED = FAINT = ACCENT = ACCENT_TINT = ""
WHITE = "#ffffff"
DARK_BAND = DARK["BG"]
COLORS: dict = {}
TEXT_COLORS: dict = {}
DARK_MODE = False

LINESTYLES = {
    "mccfr_es": (0, (6, 3)),
    "mccfr_os": (0, (6, 3)),
    "qlearning": (0, (1.2, 2.4)),
}
WIDTHS = {"cfr_plus": 3.6, "dcfr": 2.6, "cfr": 2.6, "mccfr_es": 2.4, "mccfr_os": 2.4, "qlearning": 2.8}
LABELS = {
    "cfr": "CFR",
    "cfr_plus": "CFR+",
    "dcfr": "Discounted CFR",
    "mccfr_es": "MCCFR · external",
    "mccfr_os": "MCCFR · outcome",
    "qlearning": "Q-learning",
}


def _set_tokens(dark: bool) -> None:
    global DARK_MODE, COLORS, TEXT_COLORS
    DARK_MODE = dark
    tok = DARK if dark else LIGHT
    globals().update(tok)
    COLORS = {"cfr_plus": tok["ACCENT"], "dcfr": tok["INK"], "cfr": tok["MUTED"],
              "mccfr_es": tok["INK"], "mccfr_os": tok["MUTED"], "qlearning": tok["FAINT"]}
    TEXT_COLORS = {**COLORS, "qlearning": tok["MUTED"]}


_set_tokens(False)
# kept for older call sites
PAPER, RULE, CARD_RED, GOLD, FELT = BG, HAIRLINE, ACCENT, FAINT, INK


def apply(scale: float = 1.0, dark: bool = False) -> None:
    """Set matplotlib defaults. scale > 1 for print-size poster figures."""
    _set_tokens(dark)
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
        "axes.facecolor": BG,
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
        "figure.facecolor": BG,
        "savefig.facecolor": BG,
        "savefig.dpi": 300,
        "lines.linewidth": 2.6,
        "lines.solid_capstyle": "round",
        "text.color": INK,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Geist",
        "mathtext.it": "Geist",
    })


def new_figure(w: float = 9, h: float = 5.2, scale: float = 1.0, dark: bool = False):
    apply(scale, dark)
    return plt.subplots(figsize=(w, h), constrained_layout=True)


def line(ax, x, y, solver: str, **kw):
    return ax.plot(x, y, color=COLORS[solver], lw=WIDTHS[solver], ls=LINESTYLES.get(solver, "-"), **kw)


# ---------------------------------------------------------------- annotation marks
# Hand-drawn marks on top of charts (Style Library: annotation-marks): round caps,
# open chevron heads, a slight wobble, one accent colour, an italic-serif note.
SKETCH = (1.2, 60, 1.6)   # (scale, length, randomness) for Artist.set_sketch_params


def note(ax, x, y, text, color=None, size=17, ha="left", va="center", coords="data", **kw):
    return ax.text(x, y, text, color=color or ACCENT, fontsize=size, ha=ha, va=va,
                   fontfamily="Instrument Serif", fontstyle="italic",
                   transform=ax.transData if coords == "data" else ax.transAxes, zorder=20, **kw)


def ring(ax, cx, cy, w, h, color=None, lw=2.4, coords="data", angle=-6):
    """A loose hand-drawn ellipse. In log axes pass coords='axes' (fractions)."""
    e = Ellipse((cx, cy), w, h, angle=angle, fill=False, ec=color or ACCENT, lw=lw,
                transform=ax.transData if coords == "data" else ax.transAxes, zorder=19, clip_on=False)
    e.set_sketch_params(*SKETCH)
    e.set_capstyle("round")
    ax.add_patch(e)
    return e


def arrow(ax, xy_from, xy_to, color=None, rad=-0.3, lw=2.2, coords="data"):
    """A curved hand-drawn arrow with an open chevron head."""
    tr = ax.transData if coords == "data" else ax.transAxes
    a = FancyArrowPatch(xy_from, xy_to, transform=tr, connectionstyle=f"arc3,rad={rad}",
                        arrowstyle="-|>,head_length=9,head_width=5" if False else "->,head_length=0.9,head_width=0.5",
                        color=color or ACCENT, lw=lw, zorder=19, clip_on=False, mutation_scale=14)
    a.set_sketch_params(0.8, 40, 1.2)
    a.set_capstyle("round")
    ax.add_patch(a)
    return a


def bracket(ax, x, y0, y1, color=None, lw=2.2, coords="data", side=1.0):
    """A hand-drawn vertical bracket from y0 to y1 at x (data coords, log-safe)."""
    ys = np.geomspace(y0, y1, 30) if y0 > 0 and y1 > 0 else np.linspace(y0, y1, 30)
    l, = ax.plot([x] * len(ys), ys, color=color or ACCENT, lw=lw, zorder=19, clip_on=False, solid_capstyle="round")
    l.set_sketch_params(0.6, 30, 1.0)
    return l

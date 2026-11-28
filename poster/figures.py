"""Poster figures. Every figure is generated from experiment results (or, for
the worked example, from the exact Kuhn payoffs), never typed in by hand.

Usage: python poster/figures.py   (writes poster/figs/*.svg)
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))

import style as S  # noqa: E402

FIGS = ROOT / "poster" / "figs"
RESULTS = ROOT / "experiments" / "results"
plt.rcParams["svg.fonttype"] = "none"  # keep text as text: crisp in print


def save(fig, name: str, transparent: bool = False) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{name}.svg", transparent=transparent)
    fig.savefig(FIGS / f"{name}.png", dpi=200, transparent=transparent)
    plt.close(fig)


# ---------------------------------------------------------------- tile 4
def regret_example() -> None:
    """J facing a bet: values of fold/call under a 50/50 strategy, the
    resulting regrets, and the next strategy from regret matching."""
    v = {"Fold": -1.0, "Call": -2.0}          # J loses every showdown
    current = {"Fold": 0.5, "Call": 0.5}
    ev = sum(current[a] * v[a] for a in v)     # -1.5
    regret = {a: v[a] - ev for a in v}         # fold +0.5, call -0.5
    pos = {a: max(r, 0) for a, r in regret.items()}
    nxt = {a: pos[a] / sum(pos.values()) for a in v}

    S.apply(1.0)
    fig, axes = plt.subplots(1, 3, figsize=(6.4, 3.5), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.45, 1, 1]})
    m = lambda x: x.replace("-", "\u2212")
    panels = [
        ("Chips if I…", {**v, "50/50": ev}, [S.MUTED, S.CARD_RED, S.GOLD], "{:+.1f}"),
        ("Regret = action − mix", regret, [S.FELT, S.CARD_RED], "{:+.1f}"),
        ("Next strategy", nxt, [S.FELT, S.RULE], "{:.0%}"),
    ]
    for ax, (title, d, cols, fmt) in zip(axes, panels):
        acts, vals = list(d), list(d.values())
        bars = ax.bar(acts, vals, color=cols, width=0.64)
        ax.axhline(0, color=S.INK, lw=0.9)
        ax.set_title(title, fontsize=13, pad=8)
        ax.grid(False)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        span = max(map(abs, vals)) or 1
        for b, val in zip(bars, vals):
            off = 0.06 * span
            ax.text(b.get_x() + b.get_width() / 2, val + (off if val >= 0 else -off), m(fmt.format(val)),
                    ha="center", va="bottom" if val >= 0 else "top", fontsize=14, fontweight="bold", color=S.INK)
        lo, hi = min(0, *vals), max(0, *vals)
        ax.set_ylim(lo - 0.3 * span, hi + 0.3 * span)
        ax.tick_params(axis="x", labelsize=12.5, colors=S.INK, length=0)
    for a in axes:
        a.set_facecolor("none")
    fig.patch.set_alpha(0)
    save(fig, "regret_example", transparent=True)



# ---------------------------------------------------------------- data loaders
def load_convergence(game: str) -> dict[str, list[dict]]:
    """solver -> list of runs; each run is a list of checkpoint dicts."""
    runs: dict[tuple, list[dict]] = defaultdict(list)
    rows_in = []
    for path in sorted(RESULTS.glob(f"convergence_{game}*.csv")):
        with open(path) as fh:
            rows_in.extend(csv.DictReader(fh))
    for r in rows_in:
        if True:
            for k in ("iteration", "nodes"):
                r[k] = int(r[k])
            for k in ("seconds", "expl_avg", "value_avg"):
                r[k] = float(r[k])
            r["expl_current"] = float(r["expl_current"]) if r["expl_current"] else None
            runs[(r["solver"], r["seed"])].append(r)
    out: dict[str, list[list[dict]]] = defaultdict(list)
    for (solver, _), rows in sorted(runs.items()):
        out[solver].append(sorted(rows, key=lambda r: r["nodes"]))
    return out


def band(runs: list[list[dict]], xkey: str = "nodes", ykey: str = "expl_avg"):
    """Median and min/max across seeds, interpolated on a shared log grid."""
    if len(runs) == 1:
        xs = np.array([r[xkey] for r in runs[0]], float)
        ys = np.array([r[ykey] for r in runs[0]], float)
        return xs, ys, ys, ys
    lo_x = max(min(r[xkey] for r in run) for run in runs)
    hi_x = min(max(r[xkey] for r in run) for run in runs)
    grid = np.geomspace(lo_x, hi_x, 60)
    ys = np.array([np.exp(np.interp(np.log(grid), np.log([r[xkey] for r in run]),
                                    np.log([r[ykey] for r in run]))) for run in runs])
    return grid, np.median(ys, 0), ys.min(0), ys.max(0)


def direct_labels(ax, items, x_text, min_gap_frac=0.055, fontsize=13):
    """Right-edge labels, de-overlapped in log-y space. items: (y, text, color)."""
    lo, hi = (np.log10(v) for v in ax.get_ylim())
    gap = (hi - lo) * min_gap_frac
    items = sorted(items, key=lambda t: np.log10(t[0]))
    placed = []
    for y, text, col in items:
        ly = np.log10(y)
        if placed and ly < placed[-1] + gap:
            ly = placed[-1] + gap
        placed.append(ly)
        ax.annotate(text, xy=(1.0, 10 ** ly), xycoords=("axes fraction", "data"), xytext=(10, 0),
                    textcoords="offset points", va="center", ha="left", color=col,
                    fontsize=fontsize, fontweight="bold", annotation_clip=False)


ORDER = ["cfr_plus", "dcfr", "cfr", "mccfr_es", "mccfr_os", "qlearning"]


def fmt_e(v: float) -> str:
    """0.012 or 4.0×10⁻⁵ (superscripts read better than e-notation on a poster)."""
    if v >= 0.01:
        return f"{v:.3f}"
    m, e = f"{v:.1e}".split("e")
    return f"{m}×10" + str(int(e)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))


# ---------------------------------------------------------------- tile 8
def leduc_convergence(uniform: float = 2.3736111) -> dict:
    data = load_convergence("leduc")
    fig, ax = S.new_figure(10.2, 5.25, scale=1.25)
    labels, finals = [], {}
    for s in ORDER:
        if s not in data:
            continue
        x, mid, lo, hi = band(data[s])
        col = S.COLORS[s]
        if len(data[s]) > 1:
            ax.fill_between(x, lo, hi, color=col, alpha=0.18, lw=0)
        ax.plot(x, mid, color=col, lw=3, ls=S.LINESTYLES.get(s, "-"), solid_capstyle="round")
        ax.plot(x[-1], mid[-1], "o", color=col, ms=7)
        finals[s] = float(mid[-1])
        labels.append((mid[-1], f"{S.LABELS[s]}  {fmt_e(mid[-1])}", col))
    ax.axhline(uniform, color=S.MUTED, lw=1.2, ls=(0, (2, 3)))
    ax.text(0.99, uniform * 1.13, "random play: 2.37", ha="right", va="bottom",
            transform=ax.get_yaxis_transform(), color=S.MUTED, fontsize=12.5)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("game-tree nodes visited (compute)")
    ax.set_ylabel("exploitability (chips / hand)")
    ax.set_ylim(top=uniform * 1.6)
    direct_labels(ax, labels, 1.0, fontsize=13.5)
    fig.get_layout_engine().set(rect=(0, 0, 0.79, 1))
    save(fig, "leduc_convergence")
    return finals


# ---------------------------------------------------------------- tile 9
def kuhn_bluff(solver: str = "cfr") -> dict:
    d = json.loads((RESULTS / f"kuhn_trace_{solver}.json").read_text())
    fr = d["frames"]
    it = np.array([f["iteration"] for f in fr])
    j = np.array([f["bet_avg"]["J:"] for f in fr])
    k = np.array([f["bet_avg"]["K:"] for f in fr])
    qc = np.array([f["bet_avg"]["Q:pb"] for f in fr])
    e = np.array([f["exploitability"] for f in fr])
    ec = np.array([f["exploitability_current"] for f in fr])
    S.apply(1.25)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.2, 5.0), constrained_layout=True,
                                 gridspec_kw={"width_ratios": [1.55, 1]})
    a1.axhspan(0, 1 / 3, color=S.FELT, alpha=0.08, lw=0)
    a1.text(it[-1], 1 / 3 - 0.02, "equilibrium range for the bluff: 0 to 1/3", color=S.FELT,
            fontsize=11.5, va="top", ha="right")
    a1.plot(it, k, color=S.INK, lw=3, label="K: bet (value bet)")
    a1.plot(it, 3 * j, color=S.GOLD, lw=2.2, ls=(0, (4, 3)), label="3 × J bluff rate (theory: = K)")
    a1.plot(it, j, color=S.CARD_RED, lw=3.2, label="J: bet (bluff!)")
    a1.plot(it, qc, color=S.COLORS["cfr"], lw=2.2, alpha=0.85, label="Q: call after check-bet")
    a1.set_xscale("log"); a1.set_ylim(-0.02, 1.02)
    a1.set_xlabel("self-play iterations"); a1.set_ylabel("probability (average strategy)")
    a1.set_title("Player 1 learns to bluff", loc="left")
    a1.legend(loc="upper right", fontsize=11, borderaxespad=0.2, labelspacing=0.35)
    a2.plot(it, ec, color=S.MUTED, lw=1.4, alpha=0.8, label="this iteration's strategy")
    a2.plot(it, e, color=S.COLORS[solver], lw=3.2, label="average strategy")
    a2.set_xscale("log"); a2.set_yscale("log")
    a2.set_xlabel("self-play iterations"); a2.set_ylabel("exploitability")
    a2.set_title("…and becomes unbeatable", loc="left")
    a2.legend(loc="lower left", fontsize=11.5)
    save(fig, "kuhn_bluff")
    last = fr[-1]
    return {"j": float(j[-1]), "k": float(k[-1]), "ratio": float(k[-1] / j[-1]) if j[-1] > 0 else None,
            "expl": float(e[-1]), "value": float(last["value"]), "iters": int(it[-1])}


# ---------------------------------------------------------------- tile 10
def headtohead(game: str = "leduc") -> dict:
    d = json.loads((RESULTS / f"headtohead_{game}.json").read_text())
    names, M = d["names"], np.array(d["matrix"])
    S.apply(1.25)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.2, 5.1), constrained_layout=True,
                                 gridspec_kw={"width_ratios": [2.6, 1]})
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    cmap = LinearSegmentedColormap.from_list("felt", [S.CARD_RED, "#F3E9E4", S.PAPER, "#E2EEE8", S.FELT])
    lim = np.abs(M).max()
    a1.imshow(M, cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    for i in range(len(names)):
        for jx in range(len(names)):
            v = M[i, jx]
            txt = "·" if i == jx else (f"{v:+.2f}".replace("-", "−") if abs(v) >= 0.005 else "0")
            a1.text(jx, i, txt, ha="center", va="center", fontsize=11.5,
                    color="white" if abs(v) > 0.55 * lim else S.INK, fontweight="bold" if i == 0 else None)
    a1.set_xticks(range(len(names)), names, rotation=35, ha="right", fontsize=11.5)
    a1.set_yticks(range(len(names)), names, fontsize=12)
    a1.tick_params(length=0); a1.grid(False)
    for sp in a1.spines.values():
        sp.set_visible(False)
    a1.set_title("chips / hand won by row vs column (exact, both seats)", loc="left", fontsize=13.5)
    ex = d["exploitability"]
    vals = [ex[n] for n in names]
    cols = [S.FELT if v < 0.05 else (S.GOLD if v < 1 else S.CARD_RED) for v in vals]
    a2.barh(range(len(names)), vals, color=cols, height=0.62)
    a2.set_yticks(range(len(names)), [""] * len(names)); a2.invert_yaxis()
    a2.set_xscale("log"); a2.set_xlim(min(vals) / 3, max(vals) * 4)
    for i, v in enumerate(vals):
        a2.text(v * 1.15, i, fmt_e(v), va="center", fontsize=11.5, color=S.INK)
    a2.set_title("exploitability", loc="left", fontsize=13.5)
    a2.grid(axis="y", visible=False); a2.tick_params(axis="y", length=0)
    a2.set_ylim(len(names) - 0.5, -0.5)
    save(fig, "headtohead")
    return d


# ---------------------------------------------------------------- tile 11
def average_vs_current() -> None:
    data = load_convergence("leduc")
    fig, ax = S.new_figure(4.6, 4.6, scale=1.15)
    for s, lab in (("cfr", "CFR"), ("qlearning", "Q-learning")):
        run = data[s][0]
        x = [r["nodes"] for r in run]
        ax.plot(x, [r["expl_current"] for r in run], color=S.COLORS[s], lw=1.4, alpha=0.75,
                ls=(0, (2, 2)), label=f"{lab}: latest strategy")
        ax.plot(x, [r["expl_avg"] for r in run], color=S.COLORS[s], lw=3, label=f"{lab}: average")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("nodes visited"); ax.set_ylabel("exploitability")
    ax.legend(fontsize=10.5, loc="lower left")
    save(fig, "average_vs_current")


# ---------------------------------------------------------------- tile 3
def exploit_scale(game: str = "leduc") -> None:
    d = json.loads((RESULTS / f"headtohead_{game}.json").read_text())
    ex = d["exploitability"]
    items = sorted(ex.items(), key=lambda kv: -kv[1])
    S.apply(1.25)
    fig, ax = plt.subplots(figsize=(10.2, 3.9), constrained_layout=True)
    names = [n for n, _ in items]; vals = [v for _, v in items]
    learned = {"CFR+", "CFR", "MCCFR"}
    cols = [S.FELT if n in learned else (S.COLORS["qlearning"] if n == "Q-learning" else S.CARD_RED) for n in names]
    ax.barh(names, vals, color=cols, height=0.64)
    ax.invert_yaxis(); ax.set_xscale("log")
    ax.set_xlim(min(vals) / 4, max(vals) * 3.5)
    for i, v in enumerate(vals):
        ax.text(v * 1.12, i, fmt_e(v), va="center", fontsize=12.5, color=S.INK, fontweight="bold")
    ax.set_xlabel("exploitability on Leduc Hold'em · chips / hand, log scale · smaller is better")
    ax.grid(axis="y", visible=False); ax.tick_params(axis="y", length=0, labelsize=13, labelcolor=S.INK)
    save(fig, "exploit_scale")


if __name__ == "__main__":
    regret_example()
    print("wrote", sorted(p.name for p in FIGS.glob("*.svg")))

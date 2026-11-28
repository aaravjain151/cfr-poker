"""Poster figures. Every figure is generated from experiment results (or, for
the worked example, from the exact Kuhn payoffs), never typed in by hand.
Each function returns the numbers it plotted so build.py can quote them.

Usage: python poster/figures.py   (writes poster/figs/*.svg|png)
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
SCALE = 1.4                            # poster figures are viewed from ~1 m
ORDER = ["cfr_plus", "dcfr", "cfr", "mccfr_es", "mccfr_os", "qlearning"]


def save(fig, name: str, transparent: bool = False) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{name}.svg", transparent=transparent)
    fig.savefig(FIGS / f"{name}.png", dpi=200, transparent=transparent)
    plt.close(fig)


def sup(n) -> str:
    return str(n).translate(str.maketrans("-0123456789.", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹·"))


def fmt_e(v: float) -> str:
    """0.012 or 4.0×10⁻⁵ (superscripts read better than e-notation on a poster)."""
    if v >= 0.01:
        return f"{v:.3f}"
    m, e = f"{v:.1e}".split("e")
    return f"{m}$\\times10^{{{int(e)}}}$"


def fmt_plain(v: float) -> str:
    """Same as fmt_e but plain Unicode, for HTML text (browsers have the glyphs)."""
    if v >= 0.01:
        return f"{v:.3f}"
    m, e = f"{v:.1e}".split("e")
    return f"{m}×10{sup(int(e))}"


def minus(s: str) -> str:
    return s.replace("-", "−")


# ---------------------------------------------------------------- data loaders
def load_convergence(game: str) -> dict[str, list[list[dict]]]:
    """solver -> list of runs (one per seed); each run is a list of checkpoints."""
    runs: dict[tuple, list[dict]] = defaultdict(list)
    for path in sorted(RESULTS.glob(f"convergence_{game}*.csv")):
        with open(path) as fh:
            for r in csv.DictReader(fh):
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


def band(runs, xkey="nodes", ykey="expl_avg"):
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


def direct_labels(ax, items, min_gap_frac=0.06, fontsize=14):
    """Right-edge labels, de-overlapped in log-y space. items: (y, text, color)."""
    lo, hi = (np.log10(v) for v in ax.get_ylim())
    gap = (hi - lo) * min_gap_frac
    placed = []
    for y, text, col in sorted(items, key=lambda t: np.log10(t[0])):
        ly = np.log10(y)
        if placed and ly < placed[-1] + gap:
            ly = placed[-1] + gap
        placed.append(ly)
        ax.annotate(text, xy=(1.0, 10 ** ly), xycoords=("axes fraction", "data"), xytext=(12, 0),
                    textcoords="offset points", va="center", ha="left", color=col,
                    fontsize=fontsize, fontweight="medium", annotation_clip=False)


def powerlaw_slope(x, y, xmin):
    x, y = np.asarray(x, float), np.asarray(y, float)
    m = x >= xmin
    k, b = np.polyfit(np.log10(x[m]), np.log10(y[m]), 1)
    return float(k), float(b)


# ---------------------------------------------------------------- tile 3
def regret_example() -> None:
    """J facing a bet: values of fold/call under a 50/50 strategy, the
    resulting regrets, and the next strategy from regret matching."""
    v = {"Fold": -1.0, "Call": -2.0}          # J loses every showdown
    ev = 0.5 * v["Fold"] + 0.5 * v["Call"]     # -1.5
    regret = {a: v[a] - ev for a in v}         # fold +0.5, call -0.5
    pos = {a: max(r, 0) for a, r in regret.items()}
    nxt = {a: pos[a] / sum(pos.values()) for a in v}
    S.apply(1.0)
    fig, axes = plt.subplots(1, 3, figsize=(6.4, 3.4), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.45, 1, 1]})
    panels = [("Chips if I…", {**v, "50/50": ev}, [S.MUTED, S.INK, S.FAINT], "{:+.1f}"),
              ("Regret", regret, [S.INK, S.ACCENT], "{:+.1f}"),
              ("Next strategy", nxt, [S.INK, S.HAIRLINE], "{:.0%}")]
    for ax, (title, d, cols, fmt) in zip(axes, panels):
        acts, vals = list(d), list(d.values())
        bars = ax.bar(acts, vals, color=cols, width=0.62)
        ax.axhline(0, color=S.INK, lw=0.9)
        ax.set_title(title, fontsize=13, pad=8)
        ax.grid(False)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_visible(False)
        span = max(map(abs, vals)) or 1
        for b_, val in zip(bars, vals):
            off = 0.06 * span
            ax.text(b_.get_x() + b_.get_width() / 2, val + (off if val >= 0 else -off), minus(fmt.format(val)),
                    ha="center", va="bottom" if val >= 0 else "top", fontsize=13.5, fontweight="medium", color=S.INK)
        lo, hi = min(0, *vals), max(0, *vals)
        ax.set_ylim(lo - 0.3 * span, hi + 0.3 * span)
        ax.tick_params(axis="x", labelsize=12, colors=S.SECONDARY)
        ax.set_facecolor("none")
    fig.patch.set_alpha(0)
    save(fig, "regret_example", transparent=True)


# ---------------------------------------------------------------- tile 6
def leduc_convergence(uniform: float = 2.373611111111111) -> dict:
    data = load_convergence("leduc")
    fig, ax = S.new_figure(10.2, 5.3, scale=SCALE)
    labels, finals = [], {}
    for s in ORDER:
        if s not in data:
            continue
        x, mid, lo, hi = band(data[s])
        if len(data[s]) > 1:
            ax.fill_between(x, lo, hi, color=S.COLORS[s], alpha=0.13, lw=0)
        S.line(ax, x, mid, s)
        ax.plot(x[-1], mid[-1], "o", color=S.COLORS[s], ms=6.5)
        finals[s] = float(mid[-1])
        labels.append((mid[-1], f"{S.LABELS[s]}  {fmt_e(mid[-1])}", S.TEXT_COLORS[s]))
    ax.axhline(uniform, color=S.FAINT, lw=1.1, ls=(0, (1.5, 2.5)))
    ax.text(0.99, uniform * 1.14, "random play: 2.37", ha="right", va="bottom",
            transform=ax.get_yaxis_transform(), color=S.MUTED, fontsize=12.5)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("compute: game-tree nodes visited")
    ax.set_ylabel("exploitability (chips / hand)")
    ax.set_ylim(top=uniform * 1.7)
    direct_labels(ax, labels, fontsize=14)
    fig.get_layout_engine().set(rect=(0, 0, 0.78, 1))
    save(fig, "leduc_convergence")
    return finals


# ---------------------------------------------------------------- tile 7
def kuhn_bluff(solver: str = "cfr") -> dict:
    d = json.loads((RESULTS / f"kuhn_trace_{solver}.json").read_text())
    fr = d["frames"]
    it = np.array([f["iteration"] for f in fr])
    j = np.array([f["bet_avg"]["J:"] for f in fr])
    k = np.array([f["bet_avg"]["K:"] for f in fr])
    qc = np.array([f["bet_avg"]["Q:pb"] for f in fr])
    e = np.array([f["exploitability"] for f in fr])
    ec = np.array([f["exploitability_current"] for f in fr])
    S.apply(SCALE)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.2, 5.0), constrained_layout=True,
                                 gridspec_kw={"width_ratios": [1.6, 1]})
    a1.axhspan(0, 1 / 3, color=S.WELL, lw=0, zorder=0)
    a1.text(it[-1], 1 / 3 - 0.025, "any bluff rate from 0 to ⅓ is optimal", color=S.MUTED,
            fontsize=12, va="top", ha="right")
    a1.plot(it, 3 * j, color=S.FAINT, lw=2.2, ls=(0, (5, 3)), label="3 × bluff rate")
    a1.plot(it, k, color=S.INK, lw=3, label="K: bet (value)")
    a1.plot(it, qc, color=S.MUTED, lw=2.2, label="Q: call after check, bet")
    a1.plot(it, j, color=S.ACCENT, lw=3.6, label="J: bet (the bluff)")
    a1.set_xscale("log"); a1.set_ylim(-0.02, 1.02)
    a1.set_xlabel("self-play iterations"); a1.set_ylabel("probability (average strategy)")
    a1.set_title("Player 1 (first to act) learns to bluff")
    a1.legend(loc="upper right", fontsize=11.5, borderaxespad=0.2, labelspacing=0.35, handlelength=1.8)
    a2.plot(it, ec, color=S.FAINT, lw=1.3, label="latest strategy")
    a2.plot(it, e, color=S.ACCENT, lw=3.4, label="average strategy")
    a2.set_xscale("log"); a2.set_yscale("log")
    a2.set_xlabel("self-play iterations"); a2.set_ylabel("exploitability")
    a2.set_title("Exploitability")
    a2.legend(loc="lower left", fontsize=11.5)
    save(fig, "kuhn_bluff")
    return {"j": float(j[-1]), "k": float(k[-1]), "q_call": float(qc[-1]),
            "ratio": float(k[-1] / j[-1]) if j[-1] > 0 else None,
            "expl": float(e[-1]), "value": float(fr[-1]["value"]), "iters": int(it[-1])}


# ---------------------------------------------------------------- tile 8
def _cell_color(v: float, lim: float):
    from matplotlib.colors import to_rgb
    t = min(abs(v) / lim, 1.0) ** 0.8
    end = np.array(to_rgb(S.INK if v > 0 else S.ACCENT))
    return tuple((1 - t) * np.ones(3) + t * end)


def headtohead(game: str = "leduc") -> dict:
    d = json.loads((RESULTS / f"headtohead_{game}.json").read_text())
    names, M = d["names"], np.array(d["matrix"])
    n = len(names)
    S.apply(SCALE)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.2, 5.3), constrained_layout=True,
                                 gridspec_kw={"width_ratios": [2.7, 1]})
    lim = np.abs(M).max()
    img = np.array([[_cell_color(M[i, j], lim) if i != j else (1, 1, 1) for j in range(n)] for i in range(n)])
    a1.imshow(img, aspect="auto")
    for i in range(n):
        for jx in range(n):
            v = M[i, jx]
            if i == jx:
                txt = "·"
            elif abs(v) < 5e-4:
                txt = "0"
            elif abs(v) < 0.005:
                txt = minus(f"{v:+.3f}")
            else:
                txt = minus(f"{v:+.2f}")
            dark = abs(v) / lim > 0.45
            a1.text(jx, i, txt, ha="center", va="center", fontsize=11.5,
                    color="white" if dark else S.INK, fontweight="medium" if i == 0 else "normal")
    a1.set_xticks(range(n), names, rotation=35, ha="right", fontsize=11.5)
    a1.set_yticks(range(n), names, fontsize=12)
    a1.grid(False)
    for sp in a1.spines.values():
        sp.set_visible(False)
    a1.set_title("chips / hand, row vs column (exact, both seats)", fontsize=13)
    ex = d["exploitability"]
    vals = [ex[nm] for nm in names]
    cols = [S.ACCENT if nm == "CFR+" else (S.INK if v < 0.05 else (S.FAINT if nm == "Q-learning" else S.HAIRLINE))
            for nm, v in zip(names, vals)]
    a2.barh(range(n), vals, color=cols, height=0.6, edgecolor=[S.FAINT if c == S.HAIRLINE else c for c in cols], lw=0.8)
    a2.set_yticks(range(n), [""] * n)
    a2.set_xscale("log"); a2.set_xlim(min(vals) / 3, max(vals) * 6)
    for i, v in enumerate(vals):
        a2.text(v * 1.18, i, fmt_e(v), va="center", fontsize=11.5, color=S.INK)
    a2.set_title("exploitability", fontsize=13)
    a2.grid(axis="y", visible=False)
    a2.set_ylim(n - 0.5, -0.5)
    save(fig, "headtohead")
    return d


# ---------------------------------------------------------------- tile 9
def rates() -> dict:
    """Measured convergence rates (iterations) and the wall-clock view."""
    data = load_convergence("leduc")
    S.apply(SCALE)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.2, 4.9), constrained_layout=True)
    slopes = {}
    for s in ["cfr_plus", "dcfr", "cfr"]:
        run = data[s][0]
        it = [r["iteration"] for r in run]
        y = [r["expl_avg"] for r in run]
        k, b = powerlaw_slope(it, y, 100)
        slopes[s] = k
        S.line(a1, it, y, s, label=f"{'DCFR' if s == 'dcfr' else S.LABELS[s]}  {minus(f'{k:.1f}')}")
    ref = np.geomspace(3, 3000, 10)
    a1.plot(ref, 2.0 / np.sqrt(ref), color=S.FAINT, lw=1.6, ls=(0, (1, 2)), label="1/√T  −0.5")
    a1.set_xscale("log"); a1.set_yscale("log")
    a1.set_xlabel("iterations T (log)"); a1.set_ylabel("exploitability")
    a1.set_title("Measured rate")
    a1.legend(loc="lower left", fontsize=11.5, handlelength=1.4, title="log-log slope", title_fontsize=11.5, alignment="left")
    es = data["mccfr_es"]
    x, mid, _, _ = band(es)
    k_es, _ = powerlaw_slope(x, mid, 1e5)
    slopes["mccfr_es_nodes"] = k_es
    labels = []
    for s in ORDER:
        if s not in data:
            continue
        xs, m, lo, hi = band(data[s], "seconds", "expl_avg")
        S.line(a2, xs, m, s)
        labels.append((m[-1], S.LABELS[s], S.TEXT_COLORS[s]))
    a2.set_xscale("log"); a2.set_yscale("log")
    a2.set_xlabel("training seconds (pure Python, 1 core)"); a2.set_ylabel("exploitability")
    a2.set_title("Wall clock")
    direct_labels(a2, labels, fontsize=11.5, min_gap_frac=0.075)
    fig.get_layout_engine().set(rect=(0, 0, 0.85, 1))
    save(fig, "rates")
    return slopes


# ---------------------------------------------------------------- tile 10
def ablations() -> dict:
    ab = json.loads((RESULTS / "ablations.json").read_text())
    data = load_convergence("leduc")
    by = defaultdict(list)
    for r in ab:
        by[(r["study"], r["label"])].append(r)
    S.apply(1.25)
    fig, axs = plt.subplots(2, 2, figsize=(10.2, 6.0), constrained_layout=True)
    out = {}

    ax = axs[0, 0]   # (a) update scheme
    for lab, col, ls in (("alternating", S.INK, "-"), ("simultaneous", S.MUTED, (0, (5, 3)))):
        run = by[("update_scheme", lab)][0]["points"]
        ax.plot([p["nodes"] for p in run], [p["expl"] for p in run], color=col, ls=ls, lw=2.6, label=lab)
        out[f"cfr_{lab}"] = run[-1]["expl"]
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_title("a · Vanilla CFR update scheme"); ax.set_xlabel("nodes visited"); ax.legend(loc="lower left")

    ax = axs[0, 1]   # (b) outcome-sampling exploration
    eps = sorted({float(l.split("= ")[1]) for (st, l) in by if st == "os_epsilon"})
    meds, los, his = [], [], []
    for e_ in eps:
        finals = [r["points"][-1]["expl"] for r in by[("os_epsilon", f"ε = {e_}")]]
        meds.append(float(np.median(finals))); los.append(min(finals)); his.append(max(finals))
    ax.vlines(eps, los, his, color=S.FAINT, lw=3)
    ax.plot(eps, meds, "o-", color=S.INK, lw=1.6, ms=8)
    best = eps[int(np.argmin(meds))]
    ax.plot([best], [min(meds)], "o", color=S.ACCENT, ms=10, zorder=5)
    ax.set_yscale("log"); ax.set_xticks(eps)
    ax.set_title("b · Outcome sampling exploration ε"); ax.set_xlabel("ε   (median and range, 3 seeds)")
    out["os_eps"] = dict(zip(map(str, eps), meds))
    out["os_eps_best"] = best

    ax = axs[1, 0]   # (c) latest vs average
    for s in ("cfr_plus", "cfr", "qlearning"):
        run = data[s][0]
        x = [r["nodes"] for r in run]
        ax.plot(x, [r["expl_avg"] for r in run], color=S.COLORS[s], lw=2.8, label=f"{S.LABELS[s]}")
        ax.plot(x, [r["expl_current"] for r in run], color=S.COLORS[s], lw=1.2, ls=(0, (1.5, 1.5)))
        out[f"{s}_latest"] = run[-1]["expl_current"]
        out[f"{s}_average"] = run[-1]["expl_avg"]
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_title("c · Average (solid) vs latest (dotted)"); ax.set_xlabel("nodes visited")
    ax.legend(loc="lower left", fontsize=10.5)

    ax = axs[1, 1]   # (d) hyperparameters
    rows = []
    for st, prefix, col in (("cfr_plus_delay", "CFR+ ", S.ACCENT), ("dcfr_alpha", "DCFR ", S.INK)):
        group = [(lab, rs) for (s_, lab), rs in by.items() if s_ == st]
        for lab, rs in sorted(group, key=lambda g: float(g[0].split("= ")[1])):
            rows.append((prefix + lab, rs[0]["points"][-1]["expl"], col))
    ys = np.arange(len(rows))
    lo_x = min(r[1] for r in rows) / 2
    ax.hlines(ys, lo_x, [r[1] for r in rows], color=S.HAIRLINE, lw=2)
    ax.scatter([r[1] for r in rows], ys, color=[r[2] for r in rows], s=70, zorder=3)
    for y_, r in zip(ys, rows):
        ax.text(r[1] * 1.3, y_, fmt_e(r[1]), va="center", fontsize=11, color=S.INK)
    ax.set_yticks(ys, [r[0] for r in rows]); ax.invert_yaxis()
    ax.set_xscale("log"); ax.set_xlim(lo_x, max(r[1] for r in rows) * 8)
    ax.grid(axis="y", visible=False)
    ax.set_title("d · Hyperparameters"); ax.set_xlabel("exploitability")
    out["hyper"] = {r[0]: r[1] for r in rows}
    for a in axs.flat:
        a.title.set_fontsize(12.5)
    save(fig, "ablations")
    return out


if __name__ == "__main__":
    regret_example()
    print(leduc_convergence())
    print(kuhn_bluff())
    headtohead()
    print(rates())
    if (RESULTS / "ablations.json").exists():
        print(ablations())

"""Figures and tables for the final paper (AAAI two-column format).

Every number comes from experiments/results/*. Writes vector PDFs to paper/figs/
and LaTeX table bodies / macros to paper/generated/.

Usage: python paper/figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "poster"))
sys.path.insert(0, str(ROOT / "experiments"))
import figures as F  # noqa: E402  (shared loaders: load_convergence, band, powerlaw_slope)

RES = ROOT / "experiments" / "results"
FIGS = ROOT / "paper" / "figs"
GEN = ROOT / "paper" / "generated"
FIGS.mkdir(parents=True, exist_ok=True)
GEN.mkdir(parents=True, exist_ok=True)

COL_W, FULL_W = 3.3, 7.0          # AAAI column / text width (inches)
RED = "#b8282f"
STYLE = {  # grey value + dash so the figures survive black-and-white printing
    "cfr_plus": dict(color=RED, ls="-", lw=1.6, label="CFR+"),
    "dcfr": dict(color="#111111", ls="-", lw=1.2, label="Discounted CFR"),
    "cfr": dict(color="#777777", ls="-", lw=1.2, label="CFR"),
    "mccfr_es": dict(color="#111111", ls=(0, (4, 2)), lw=1.1, label="MCCFR (external)"),
    "mccfr_os": dict(color="#777777", ls=(0, (4, 2)), lw=1.1, label="MCCFR (outcome)"),
    "qlearning": dict(color="#999999", ls=(0, (1, 1.5)), lw=1.3, label="Q-learning"),
}
SHORT = {"cfr_plus": "CFR+", "dcfr": "DCFR", "cfr": "CFR", "mccfr_es": "MCCFR-ES", "mccfr_os": "MCCFR-OS", "qlearning": "Q-learning"}
ORDER = ["cfr_plus", "dcfr", "cfr", "mccfr_es", "mccfr_os", "qlearning"]


def setup() -> None:
    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9,
        "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 9, "xtick.labelsize": 9,
        "ytick.labelsize": 9, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42, "axes.grid": True,
        "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "axes.titlelocation": "left",
    })


def save(fig, name: str) -> None:
    fig.savefig(FIGS / f"{name}.pdf")
    plt.close(fig)


def sci(v: float, digits: int = 1) -> str:
    """LaTeX scientific notation, e.g. 4.0\\times10^{-5}."""
    if v == 0:
        return "0"
    e = int(np.floor(np.log10(abs(v))))
    if -2 <= e <= 1:
        return f"{v:.{max(0, 2 - e)}f}" if e < 0 else f"{v:.2f}"
    m = v / 10 ** e
    return f"{m:.{digits}f}\\times10^{{{e}}}"


# ------------------------------------------------------------------ figures
def fig_convergence(conv) -> dict:
    fig, ax = plt.subplots(figsize=(COL_W, 3.0))
    finals = {}
    for s in ORDER:
        runs = conv[s]
        x, med, lo, hi = F.band(runs)
        st = STYLE[s]
        ax.plot(x, med, color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"])
        if len(runs) > 1:
            ax.fill_between(x, lo, hi, color=st["color"], alpha=0.12, lw=0)
        finals[s] = [run[-1]["expl_avg"] for run in runs]
    ax.axhline(F.load_convergence and 2.3736, color="#bbbbbb", lw=0.6, ls=":")
    ax.text(1.3e2, 3.6, "uniform random (2.37)", color="#555555")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("game-tree nodes visited"); ax.set_ylabel("exploitability (chips/hand)")
    ax.set_ylim(1e-5, 12)
    ax.legend(loc="lower left", ncol=1, handlelength=2.2, borderaxespad=0.2, labelspacing=0.25)
    save(fig, "convergence")
    return finals


def fig_kuhn() -> dict:
    tr = json.loads((RES / "kuhn_trace_cfr.json").read_text())["frames"]
    it = [f["iteration"] for f in tr]
    j = [f["bet_avg"]["J:"] for f in tr]
    k = [f["bet_avg"]["K:"] for f in tr]
    q = [f["bet_avg"]["Q:pb"] for f in tr]
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL_W, 2.3), gridspec_kw={"width_ratios": [1.5, 1]})
    a.axhspan(0, 1 / 3, color="#f3d6d8", lw=0)
    a.plot(it, j, color=RED, lw=1.3, label=r"$P_1$ bets J ($\alpha$)")
    a.plot(it, k, color="#111111", lw=1.1, label=r"$P_1$ bets K")
    a.plot(it[it.index(next(t for t in it if t >= 30)):], [3 * x for x, t in zip(j, it) if t >= 30], color="#111111", lw=0.7, ls=":", label=r"$3\alpha$ (theory)")
    a.plot(it, q, color="#777777", lw=1.0, ls=(0, (4, 2)), label=r"$P_1$ calls Q")
    a.set_xscale("log"); a.set_ylim(0, 1.02); a.set_yticks([0, 0.25, 0.5, 0.75, 1]); a.set_xlabel("iteration"); a.set_ylabel("probability")
    a.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), handlelength=1.8, borderaxespad=0.3)
    a.set_title("(a) average strategy")
    ex = [f["exploitability"] for f in tr]; exc = [f["exploitability_current"] for f in tr]
    b.plot(it, exc, color="#999999", lw=0.6, label="latest")
    b.plot(it, ex, color=RED, lw=1.2, label="average")
    b.set_xscale("log"); b.set_yscale("log"); b.set_xlabel("iteration"); b.set_ylabel("exploitability")
    b.legend(loc="lower left"); b.set_title("(b) average vs latest")
    fig.tight_layout(w_pad=1.0)
    save(fig, "kuhn")
    last = tr[-1]
    return {"j": last["bet_avg"]["J:"], "k": last["bet_avg"]["K:"], "q": last["bet_avg"]["Q:pb"],
            "value": last["value"], "expl": last["exploitability"], "iters": last["iteration"]}


def fig_rates(conv) -> dict:
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULL_W, 2.6))
    slopes = {}
    for s in ["cfr_plus", "dcfr", "cfr", "qlearning"]:
        run = conv[s][0]
        x = np.array([r["iteration"] for r in run], float); y = np.array([r["expl_avg"] for r in run])
        st = STYLE[s]
        if s != "qlearning":
            m = (x >= 100) & (x <= 2800)
            slopes[s] = float(np.polyfit(np.log(x[m]), np.log(y[m]), 1)[0])
            a.plot(x, y, color=st["color"], ls=st["ls"], lw=st["lw"], label=f"{st['label']} (slope {slopes[s]:.2f})".replace("-", "−"))
    t = np.geomspace(1, 3000, 50)
    a.plot(t, 2.0 / np.sqrt(t), color="#bbbbbb", lw=0.8, ls=":", label=r"$O(1/\sqrt{T})$ bound shape")
    a.axvspan(100, 2800, color="#f2f2f2", lw=0, zorder=0)
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("iteration $T$"); a.set_ylabel("exploitability")
    a.set_title("(a) per-iteration rate (fit window shaded)")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.36), ncol=2, columnspacing=1.2, handlelength=2.0)
    us = {}
    for s in ORDER:
        runs = conv[s]
        x, med, lo, hi = F.band(runs, xkey="seconds")
        st = STYLE[s]
        b.plot(x, med, color=st["color"], ls=st["ls"], lw=st["lw"], label=st["label"])
        us[s] = [1e6 * run[-1]["seconds"] / run[-1]["nodes"] for run in runs]
    b.set_xscale("log"); b.set_yscale("log"); b.set_xlabel("wall-clock seconds (pure Python, 1 core)")
    b.set_title("(b) the same race in seconds"); b.set_ylim(1e-5, 6)
    fig.tight_layout(w_pad=1.5)
    save(fig, "rates")
    # external sampling, per-node slope beyond 1e5 nodes (median curve)
    x, med, _, _ = F.band(conv["mccfr_es"])
    m = x >= 1e5
    slopes["mccfr_es_nodes"] = float(np.polyfit(np.log(x[m]), np.log(med[m]), 1)[0])
    return {"slopes": slopes, "us": us}


def fig_ablations() -> dict:
    ab = json.loads((RES / "ablations.json").read_text())
    by = {}
    for r in ab:
        by.setdefault(r["study"], {}).setdefault(r["label"], []).append(r)
    fig, axs = plt.subplots(2, 2, figsize=(FULL_W, 4.2))
    axs = axs.ravel()
    out = {}
    # (a) update scheme
    a = axs[0]
    for lab, col, ls in [("alternating", RED, "-"), ("simultaneous", "#111111", (0, (4, 2)))]:
        r = by["update_scheme"][lab][0]["points"]
        a.plot([p["nodes"] for p in r], [p["expl"] for p in r], color=col, ls=ls, lw=1.1, label=lab)
        out[f"upd_{lab}"] = r[-1]["expl"]
    a.set_xscale("log"); a.set_yscale("log"); a.set_title("(a) CFR update scheme"); a.set_xlabel("nodes"); a.legend(loc="lower left")
    # (b) outcome-sampling epsilon
    b = axs[1]
    eps = sorted(by["os_epsilon"], key=lambda s: float(s.split("=")[1]))
    xs, meds, los, his = [], [], [], []
    for lab in eps:
        vals = [r["points"][-1]["expl"] for r in by["os_epsilon"][lab]]
        xs.append(float(lab.split("=")[1])); meds.append(np.median(vals)); los.append(min(vals)); his.append(max(vals))
    b.errorbar(xs, meds, yerr=[np.subtract(meds, los), np.subtract(his, meds)], fmt="o-", color="#111111", ms=3, lw=0.9, capsize=2)
    b.set_yscale("log"); b.set_xticks(xs); b.set_yticks([0.1, 0.2, 0.3], ["0.1", "0.2", "0.3"]); b.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); b.set_title(r"(b) outcome sampling $\varepsilon$"); b.set_xlabel(r"$\varepsilon$ (median, range of 3 seeds)")
    out["eps"] = {x: (m, lo, hi) for x, m, lo, hi in zip(xs, meds, los, his)}
    # (c) average vs latest
    c = axs[2]
    conv = F.load_convergence("leduc")
    for s, col in [("cfr", "#777777"), ("cfr_plus", RED)]:
        run = conv[s][0]
        c.plot([r["nodes"] for r in run], [r["expl_avg"] for r in run], color=col, lw=1.1, label=f"{STYLE[s]['label']} average")
        c.plot([r["nodes"] for r in run], [r["expl_current"] for r in run], color=col, lw=0.8, ls=":", label=f"{STYLE[s]['label']} latest")
    c.set_xscale("log"); c.set_yscale("log"); c.set_title("(c) average vs latest"); c.set_xlabel("nodes"); c.legend(loc="upper center", bbox_to_anchor=(0.5, -0.36), ncol=2, columnspacing=1.2)
    # (d) hyper-parameters
    d = axs[3]
    rows = []
    for study, name in [("cfr_plus_delay", "CFR+"), ("dcfr_alpha", "DCFR")]:
        for lab, rs in by[study].items():
            rows.append((f"{name} {lab}", rs[0]["points"][-1]["expl"]))
    labels, vals = zip(*rows)
    d.barh(range(len(rows)), vals, color=["#777777" if l.startswith("CFR+") else "#111111" for l in labels], height=0.6)
    d.set_yticks(range(len(rows)), labels); d.invert_yaxis(); d.set_xscale("log"); d.grid(axis="y", visible=False)
    d.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); d.set_xticks([1e-4, 1e-3], ["$10^{-4}$", "$10^{-3}$"])
    d.set_title("(d) hyper-parameters"); d.set_xlabel("final exploitability")
    out["hyper"] = dict(rows)
    fig.tight_layout(w_pad=1.5, h_pad=1.2)
    save(fig, "ablations")
    out["budgets"] = {st: by[st][next(iter(by[st]))][0]["points"][-1]["nodes"] for st in by}
    return out


def fig_holdem() -> dict:
    pf = json.loads((RES / "pushfold.json").read_text())
    pub = {float(k): v for k, v in pf["published"]["pct_by_stack"].items()}
    st = pf["stacks"]
    fig, ax = plt.subplots(figsize=(COL_W, 2.5))
    xs = [s["stack_bb"] for s in st]
    ax.plot(xs, [s["sb_shove_pct"] for s in st], color=RED, lw=1.3, label="SB shoves (ours)")
    ax.plot(xs, [s["bb_call_pct"] for s in st], color="#111111", lw=1.1, label="BB calls (ours)")
    px = sorted(pub)
    ax.plot(px, [pub[x]["sb_push_pct"] for x in px], "o", mfc="none", mec=RED, ms=4, mew=0.9, label="published Nash charts")
    ax.plot(px, [pub[x]["bb_call_pct"] for x in px], "o", mfc="none", mec="#111111", ms=4, mew=0.9)
    ax.set_xlabel("effective stack (big blinds)"); ax.set_ylabel("% of starting hands")
    ax.legend(loc="upper right")
    save(fig, "pushfold")
    gaps = [max(abs(s["sb_shove_pct"] - pub[s["stack_bb"]]["sb_push_pct"]), abs(s["bb_call_pct"] - pub[s["stack_bb"]]["bb_call_pct"]))
            for s in st if s["stack_bb"] in pub and s["stack_bb"] >= 10]
    return {"stacks": st, "pub": pub, "gap": max(gaps), "equity": pf["equity_table"]}


# ------------------------------------------------------------------ tables / macros
def main() -> None:
    setup()
    conv = F.load_convergence("leduc")
    finals = fig_convergence(conv)
    kuhn = fig_kuhn()
    rates = fig_rates(conv)
    abl = fig_ablations()
    hold = fig_holdem()
    h2h = json.loads((RES / "headtohead_leduc.json").read_text())
    fh = json.loads((RES / "flop_holdem.json").read_text())
    kconv = F.load_convergence("kuhn")

    cost = {s: np.mean([run[-1]["nodes"] / run[-1]["iteration"] for run in conv[s]]) for s in ORDER}
    med = {s: float(np.median(finals[s])) for s in ORDER}

    # Table: final exploitability on Leduc
    rows = []
    for s in ORDER:
        v = finals[s]
        rng = f"$[{sci(min(v))},\\,{sci(max(v))}]$" if len(v) > 1 else "--"
        us = rates["us"][s]
        rows.append(f"{SHORT[s]} & {len(v)} & ${sci(med[s])}$ & {rng} & {cost[s]:,.0f} & {np.median(us):.2f} \\\\")
    (GEN / "tab_final.tex").write_text("\n".join(rows) + "\n")

    # Table: head-to-head matrix (chips/hand, row vs column, both seats)
    names, M = h2h["names"], np.array(h2h["matrix"])
    short = {"CFR+": "CFR+", "CFR": "CFR", "MCCFR": "MCCFR-ES", "Q-learning": "Q-l.", "Rule-based": "Rule",
             "Always raise": "Raise", "Always call": "Call", "Random": "Rand."}
    head = " & ".join(short[n] for n in names)
    lines = [f" & {head} & Expl.\\\\ \\midrule"]
    for i, n in enumerate(names):
        cells = []
        for j in range(len(names)):
            v = M[i, j]
            cells.append("--" if i == j else (f"${v:+.3f}$" if abs(v) >= 0.0005 else "$\\pm$0.000"))
        lines.append(f"{short[n]} & " + " & ".join(cells) + f" & ${sci(h2h['exploitability'][n])}$\\\\")
    (GEN / "tab_h2h.tex").write_text("\n".join(lines) + "\n")

    ev = {e["opponent"]: e for e in h2h["exploit_vs_safety"]}
    ev_rows = [f"{o} & {ev[o]['nash_wins']:+.2f} & {ev[o]['best_response_wins']:+.2f} & {ev[o]['best_response_exploitability']:.2f}\\\\"
               for o in ["Rule-based", "Always call", "Always raise", "Random", "Q-learning"]]
    (GEN / "tab_exploit.tex").write_text("\n".join(ev_rows) + "\n")

    # Flop Hold'em table
    order = ["3x3", "8x8", "16x16", "16x16_linear", "169x8"]
    opp = ["random", "always_call", "always_raise", "rule_based"]
    vb = {(r["a"].split("@")[0].replace("cfr_", ""), r["b"]): r for r in fh["vs_baselines"]}
    fl = []
    for spec in order:
        cells = [f"{vb[(spec, o)]['bb_per_100']:+.1f}$\\pm${vb[(spec, o)]['ci95_bb100']:.1f}" for o in opp]
        nm = spec.replace("x", "$\\times$").replace("_linear", " lin.")
        info = fh["training"].get(f"cfr_{spec}", {}) if isinstance(fh["training"], dict) else {}
        n_inf = info.get("infosets") or info.get("n_infosets") or ""
        h = next((r for r in fh["ablation"] if r["a"].startswith(f"cfr_{spec}@") and r["b"].startswith("cfr_3x3@")), None)
        cells.append(f"{h['bb_per_100']:+.1f}$\\pm${h['ci95_bb100']:.1f}" if h else "--")
        fl.append(f"{nm} & " + " & ".join(cells) + "\\\\")
    (GEN / "tab_flop.tex").write_text("\n".join(fl) + "\n")

    # Table: 2x2 weighting ablation (regret floor x linear averaging)
    wt = {r["label"]: r for r in json.loads((RES / "weighting.json").read_text())}
    w_rows = []
    for lab in ["vanilla CFR", "linear averaging only", "regret floor only", "CFR+ (both)"]:
        r = wt[lab]
        w_rows.append(f"{'yes' if r['floor'] else 'no'} & {'linear' if r['linear'] else 'uniform'} & "
                      f"${sci(r['points'][-1]['expl'])}$ & {(lambda x: f'{x:.0f}' if x >= 10 else f'{x:.2f}')(wt['vanilla CFR']['points'][-1]['expl'] / r['points'][-1]['expl'])}$\\times$\\\\")
    (GEN / "tab_weighting.tex").write_text("\n".join(w_rows) + "\n")
    wexp = {lab: r["points"][-1]["expl"] for lab, r in wt.items()}

    # Push/fold table
    pf_rows = []
    for s in hold["stacks"]:
        p = hold["pub"].get(s["stack_bb"])
        pubs = f"{p['sb_push_pct']:.1f} / {p['bb_call_pct']:.1f}" if p else "--"
        pf_rows.append(f"{s['stack_bb']:g} & {s['iterations']} & ${sci(s['exploitability'])}$ & {s['sb_shove_pct']:.1f} / {s['bb_call_pct']:.1f} & {pubs}\\\\")
    (GEN / "tab_pushfold.tex").write_text("\n".join(pf_rows) + "\n")

    # Macros for numbers quoted in the text
    sl = rates["slopes"]
    eps = abl["eps"]
    s10 = next(s for s in hold["stacks"] if s["stack_bb"] == 10)
    flop_rb = vb[("16x16", "rule_based")]
    mac = {
        "ExplCFRplus": sci(med["cfr_plus"]), "ExplDCFR": sci(med["dcfr"]), "ExplCFR": sci(med["cfr"]),
        "ExplES": sci(med["mccfr_es"]), "ExplOS": sci(med["mccfr_os"]), "ExplQL": f"{med['qlearning']:.2f}",
        "RatioCFRplus": f"{med['cfr'] / med['cfr_plus']:.0f}", "RatioDCFR": f"{med['cfr'] / med['dcfr']:.0f}",
        "SlopeCFRplus": f"{sl['cfr_plus']:.2f}", "SlopeDCFR": f"{sl['dcfr']:.2f}", "SlopeCFR": f"{sl['cfr']:.2f}",
        "SlopeES": f"{sl['mccfr_es_nodes']:.2f}",
        "KuhnJ": f"{kuhn['j']:.3f}", "KuhnK": f"{kuhn['k']:.3f}", "KuhnQ": f"{kuhn['q']:.3f}",
        "KuhnRatio": f"{kuhn['k'] / kuhn['j']:.2f}", "KuhnValue": f"{kuhn['value']:.5f}", "KuhnExpl": sci(kuhn["expl"]),
        "KuhnIters": f"{kuhn['iters']:,}",
        "UpdAlt": sci(abl["upd_alternating"]), "UpdSim": sci(abl["upd_simultaneous"]),
        "UpdRatio": f"{abl['upd_simultaneous'] / abl['upd_alternating']:.1f}",
        "EpsWorst": f"{eps[0.1][0] / min(v[0] for v in eps.values()):.1f}",
        "PFShove": f"{s10['sb_shove_pct']:.1f}", "PFCall": f"{s10['bb_call_pct']:.1f}", "PFExpl": sci(s10["exploitability"]),
        "PFGap": f"{hold['gap']:.1f}", "WLinOnly": sci(wexp["linear averaging only"]), "WFloorOnly": sci(wexp["regret floor only"]),
        "WBoth": sci(wexp["CFR+ (both)"]), "FlopRule": f"{flop_rb['bb_per_100']:.1f}", "FlopRuleCI": f"{flop_rb['ci95_bb100']:.1f}",
    }
    (GEN / "macros.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in mac.items()))
    print(json.dumps(mac, indent=1, ensure_ascii=False))
    print("budgets", abl["budgets"])
    print("kuhn finals", {s: (runs[0][-1]["iteration"], runs[0][-1]["value_avg"]) for s, runs in kconv.items()})


if __name__ == "__main__":
    main()

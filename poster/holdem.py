"""Tile 11: two simplified Texas Hold'em games (dark tile).

(a) push/fold at 10 bb: the small blind's shove chart over all 169 hands
(b) push/fold vs published Nash charts across stack depths
(c) limit Hold'em through the flop: bucketed MCCFR vs the baselines (bb/100, 95% CI)

Writes poster/figs/holdem.svg and poster/holdem_context.json (read by build.py).
Usage: python poster/holdem.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "poster"))
sys.path.insert(0, str(ROOT / "experiments"))

import figures as F  # noqa: E402
import style as S  # noqa: E402

RANKS = "AKQJT98765432"


def main() -> None:
    pf = json.loads((F.RESULTS / "pushfold.json").read_text())
    fh = json.loads((F.RESULTS / "flop_holdem.json").read_text())
    stacks = pf["stacks"]
    s10 = next(s for s in stacks if s["stack_bb"] == 10)
    pub = {float(k): v for k, v in pf["published"]["pct_by_stack"].items()}
    labels = pf["labels_grid"]
    grid = np.array(s10["sb_shove_grid"], float)

    S.apply(1.2, dark=True)
    fig = plt.figure(figsize=(10.2, 4.7), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1, 1.1])
    a, b, c = (fig.add_subplot(gs[0, i]) for i in range(3))

    # (a) 13x13 shove chart
    bg, acc = np.array(to_rgb(S.BG)), np.array(to_rgb(S.ACCENT))
    img = np.array([[bg + (acc - bg) * grid[i, j] for j in range(13)] for i in range(13)])
    a.imshow(img, aspect="equal")
    for i in range(13):
        for j in range(13):
            a.text(j, i, labels[i][j], ha="center", va="center", fontsize=7.4,
                   color="#ffffff" if grid[i, j] > 0.5 else S.MUTED)
    a.set_xticks(range(13), list(RANKS), fontsize=9.5); a.set_yticks(range(13), list(RANKS), fontsize=9.5)
    a.xaxis.tick_top(); a.grid(False)
    for sp in a.spines.values():
        sp.set_visible(False)
    a.set_title("a · Push/fold: small blind shoves at 10 bb", fontsize=12.5, pad=22)

    # (b) vs published charts
    xs = [s["stack_bb"] for s in stacks]
    b.plot(xs, [s["sb_shove_pct"] for s in stacks], color=S.ACCENT, lw=2.8, label="small blind shoves (ours)")
    b.plot(xs, [s["bb_call_pct"] for s in stacks], color=S.INK, lw=2.4, label="big blind calls (ours)")
    px = sorted(pub)
    b.plot(px, [pub[x]["sb_push_pct"] for x in px], "o", mfc="none", mec=S.ACCENT, ms=7, mew=1.6, label="published Nash")
    b.plot(px, [pub[x]["bb_call_pct"] for x in px], "o", mfc="none", mec=S.INK, ms=7, mew=1.6)
    b.set_xlabel("stack (big blinds)"); b.set_ylabel("% of hands")
    b.set_ylim(15, 80)
    b.legend(loc="upper right", fontsize=9.5, handlelength=1.4)
    b.set_title("b · Matches published charts", fontsize=12.5)

    # (c) limit Hold'em vs baselines
    main_spec = "16x16"
    rows = [r for r in fh["vs_baselines"] if r["a"].startswith(f"cfr_{main_spec}@")]
    order = ["random", "always_raise", "always_call", "rule_based"]
    names = {"random": "Random", "always_raise": "Always raise", "always_call": "Always call", "rule_based": "Rule-based"}
    rows = sorted(rows, key=lambda r: order.index(r["b"]))
    v = [r["bb_per_100"] for r in rows]
    e = [r["ci95_bb100"] for r in rows]
    cols = [S.ACCENT if r["b"] == "rule_based" else S.MUTED for r in rows]
    c.barh(range(len(rows)), v, xerr=e, color=cols, height=0.58, error_kw={"ecolor": S.INK, "lw": 1.2, "capsize": 3})
    c.set_yticks(range(len(rows)), [names[r["b"]] for r in rows], fontsize=11)
    c.invert_yaxis(); c.grid(axis="y", visible=False)
    for i, (val, err) in enumerate(zip(v, e)):
        c.text(val + err + 2, i, f"+{val:.1f}", va="center", fontsize=11, color=S.INK)
    c.set_xlim(0, max(v) * 1.3)
    c.set_xlabel("bb / 100 hands (95% CI)")
    c.set_title("c · Limit Hold'em, to the flop", fontsize=12.5)

    rb = next(r for r in rows if r["b"] == "rule_based")
    pub10 = pub[10.0]
    gaps = [max(abs(s["sb_shove_pct"] - pub[s["stack_bb"]]["sb_push_pct"]), abs(s["bb_call_pct"] - pub[s["stack_bb"]]["bb_call_pct"]))
            for s in stacks if s["stack_bb"] in pub and s["stack_bb"] >= 10]
    gap_txt = f"{max(gaps):.1f}"
    S.note(b, 0.06, 0.12, f"within {gap_txt} points at 10–20 bb", size=14, coords="axes")
    F.save(fig, "holdem")
    specs = [r for r in fh["vs_baselines"] if r["b"] == "rule_based" and not r["a"].startswith(f"cfr_{main_spec}@")]
    others = sorted(r["bb_per_100"] for r in specs)
    st5 = next(s for s in stacks if s["stack_bb"] == 5)
    ctx = {
        "big": f"{s10['sb_shove_pct']:.0f}%",
        "title": "of hands the small blind should shove at 10 big blinds",
        "lede": (f"Texas Hold'em, two simplified versions. <b>Push/fold:</b> all 169 starting-hand classes, Monte Carlo "
                 f"all-in equities (±0.0005), CFR+ to under 10<sup>−4</sup> bb exploitability; published Nash charts say "
                 f"{pub10['sb_push_pct']:.1f}%. <b>Limit, to the flop:</b> bucketed MCCFR beats a hand-strength player by "
                 f"<b>+{rb['bb_per_100']:.1f} ± {rb['ci95_bb100']:.1f}</b> big blinds per 100 hands."),
        "note": ("Push/fold: heads-up, no ante, the small blind restricted to all-in or fold; class-vs-class equities with card "
                 f"removal; at 5 bb our big blind calls {st5['bb_call_pct']:.0f}% vs {pub[5.0]['bb_call_pct']:.0f}% published. "
                 "Limit: betting on preflop and flop only, turn and river checked down; 16×16 E[HS] buckets, the best of "
                 f"{len(specs) + 1} abstractions tried (others +{others[0]:.1f} to +{others[-1]:.1f}); 4M MCCFR iterations; "
                 "200k duplicate hands per matchup. Win rates, not an exploitability bound."),
        "talk": (f"Restrict the small blind to all-in or fold at 10 big blinds, a standard short-stack simplification, and "
                 f"my CFR+ code shoves {s10['sb_shove_pct']:.0f}% of hands, within {gap_txt} points of published Nash charts. "
                 f"In limit Hold'em to the flop it beats a hand-strength player by about {rb['bb_per_100']:.0f} big blinds "
                 f"per 100 hands."),
        "validation": (f"My push/fold solution matches published Nash charts to within {max(gaps):.1f} percentage points "
                       f"at 10 to 20 big blinds; for example {s10['sb_shove_pct']:.1f}% versus "
                       f"{pub10['sb_push_pct']:.1f}% shoves at 10 big blinds. It's worse at 5 big blinds: my big blind calls "
                       f"{st5['bb_call_pct']:.0f}% versus {pub[5.0]['bb_call_pct']:.0f}% published."),
        "numbers": {"shove_pct": s10["sb_shove_pct"], "call_pct": s10["bb_call_pct"],
                    "exploitability": s10["exploitability"], "pub_shove": pub10["sb_push_pct"],
                    "pub_call": pub10["bb_call_pct"], "limit_vs_rule_bb100": rb["bb_per_100"],
                    "limit_vs_rule_ci": rb["ci95_bb100"]},
    }
    (ROOT / "poster" / "holdem_context.json").write_text(json.dumps(ctx, indent=1, ensure_ascii=False))
    print(json.dumps(ctx["numbers"], indent=1))


if __name__ == "__main__":
    main()

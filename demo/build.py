"""Inject real experiment results into the live demo page.

Usage: python demo/build.py  -> demo/index.html (self-contained, data inlined)
                               and site/ (standalone page + video, deployed to Vercel)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "poster"))
sys.path.insert(0, str(ROOT / "experiments"))

import figures as F  # noqa: E402  (reuses the loaders / seed banding)
import style as S  # noqa: E402

TRACE_SOLVERS = ["cfr", "cfr_plus", "mccfr_es", "qlearning"]
RACE_ORDER = ["cfr_plus", "dcfr", "cfr", "mccfr_es", "mccfr_os", "qlearning"]


def thin(frames, keep=90):
    if len(frames) <= keep:
        return frames
    idx = np.unique(np.linspace(0, len(frames) - 1, keep).astype(int))
    return [frames[i] for i in idx]


def r4(x):
    return float(f"{x:.5g}")


def main() -> None:
    kuhn = {}
    for s in TRACE_SOLVERS:
        p = F.RESULTS / f"kuhn_trace_{s}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        frames = []
        for f in d["frames"]:
            frames.append({
                "iteration": f["iteration"], "exploitability": r4(f["exploitability"]),
                "exploitability_current": r4(f["exploitability_current"]), "value": r4(f["value"]),
                "bet_avg": {k: round(v, 4) for k, v in f["bet_avg"].items()},
                "bet_current": {k: round(v, 4) for k, v in f["bet_current"].items()},
            })
        kuhn[s] = {"label": S.LABELS[s].replace(" (self-play)", ""), "frames": frames}

    conv = F.load_convergence("leduc")
    leduc = []
    for s in RACE_ORDER:
        if s not in conv:
            continue
        x, mid, lo, hi = F.band(conv[s], "nodes", "expl_avg")
        _, secs, _, _ = F.band(conv[s], "nodes", "seconds")
        pts = [{"nodes": r4(a), "seconds": r4(max(b, 1e-3)), "mid": r4(c), "lo": r4(d), "hi": r4(e)}
               for a, b, c, d, e in zip(x, secs, mid, lo, hi)]
        leduc.append({"solver": s, "label": S.LABELS[s].replace(" (self-play)", ""),
                      "seeds": len(conv[s]), "points": pts})

    h = json.loads((F.RESULTS / "headtohead_leduc.json").read_text())
    nash = h["names"].index("CFR+")
    wins = {n: h["matrix"][nash][j] for j, n in enumerate(h["names"]) if j != nash}
    best = max(wins, key=wins.get)
    note = (f"Chips per hand for the row strategy against the column strategy on Leduc, computed exactly and "
            f"averaged over both seats. <b>No strategy can beat CFR+ by more than "
            f"{h['exploitability']['CFR+']:.5f} chips a hand</b>; it wins most against {best} "
            f"(+{wins[best]:.2f} per hand). Exploitability: CFR+ {F.fmt_plain(h['exploitability']['CFR+'])}, "
            f"Q-learning {h['exploitability']['Q-learning']:.2f}, rule-based {h['exploitability']['Rule-based']:.2f}.")
    pf_path = F.RESULTS / "pushfold.json"
    holdem = None
    if pf_path.exists():
        pf = json.loads(pf_path.read_text())
        pub = pf["published"]["pct_by_stack"]
        holdem = {"labels": pf["labels_grid"], "stacks": [
            {"stack": st["stack_bb"], "shove": [[round(v, 3) for v in row] for row in st["sb_shove_grid"]],
             "call": [[round(v, 3) for v in row] for row in st["bb_call_grid"]],
             "shove_pct": st["sb_shove_pct"], "call_pct": st["bb_call_pct"],
             "pub": pub.get(str(int(st["stack_bb"])) if float(st["stack_bb"]).is_integer() else "x")}
            for st in pf["stacks"]]}
    data = {"kuhn": kuhn, "leduc": leduc, "holdem": holdem,
            "h2h": {"names": h["names"], "matrix": [[r4(v) for v in row] for row in h["matrix"]], "note": note}}
    html = (ROOT / "demo" / "template.html").read_text().replace("/*__DATA__*/null", json.dumps(data, separators=(",", ":")))
    out = ROOT / "demo" / "index.html"
    out.write_text(html)
    print(f"wrote {out} ({len(html) / 1024:.0f} KB)")
    write_site(html)


SKELETON = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="description" content="Live demo: counterfactual regret minimization learns to bluff in Kuhn poker, races on Leduc Hold'em, and solves push/fold Texas Hold'em.">
<meta property="og:title" content="Teaching a Computer to Bluff">
<meta property="og:description" content="CFR, CFR+, Discounted CFR and Monte Carlo CFR on Kuhn, Leduc and simplified Texas Hold'em. CS 5100, Northeastern.">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect x='5' y='2' width='22' height='28' rx='4' fill='%23fff' stroke='%23171717' stroke-width='2'/%3E%3Cpath d='M16 9c-3 4-6 6-6 9a3 3 0 0 0 5 2l-1 4h4l-1-4a3 3 0 0 0 5-2c0-3-3-5-6-9z' fill='%23b8282f'/%3E%3C/svg%3E">
<style>html{-webkit-text-size-adjust:100%}img,video{max-width:100%}[hidden]{display:none!important}</style>
</head>
<body>
"""


def write_site(html: str) -> None:
    """Standalone static site for hosting (Vercel serves site/ as-is; see vercel.json)."""
    import shutil
    site = ROOT / "site"
    site.mkdir(exist_ok=True)
    (site / "index.html").write_text(SKELETON + html + "\n</body>\n</html>\n")
    shutil.copy2(ROOT / "demo" / "bluff_loop.mp4", site / "bluff_loop.mp4")
    if (ROOT / "paper" / "paper.pdf").exists():
        shutil.copy2(ROOT / "paper" / "paper.pdf", site / "paper.pdf")
    print(f"wrote {site / 'index.html'} + bluff_loop.mp4 + paper.pdf")


if __name__ == "__main__":
    main()

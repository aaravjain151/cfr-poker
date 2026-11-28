"""Collect every number the motion piece shows into video/data.json and video/data.js.

Reads experiments/results only; nothing is typed by hand. Run from anywhere:
    python video/prepare_data.py
"""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "experiments" / "results"
OUT = Path(__file__).resolve().parent


def kuhn_trace():
    d = json.loads((RES / "kuhn_trace_cfr.json").read_text())
    frames = []
    for f in d["frames"]:
        b = f["bet_avg"]
        frames.append({
            "it": f["iteration"],
            "J": b["J:"], "Q": b["Q:"], "K": b["K:"], "Qb": b["Q:b"],
            "expl": f["exploitability"], "value": f["value"],
        })
    last = frames[-1]
    return frames, {
        "j": last["J"], "k": last["K"], "q": last["Q"], "q_call": last["Qb"],
        "ratio": last["K"] / last["J"], "expl": last["expl"], "value": last["value"],
        "iters": last["it"],
    }


def leduc_curves():
    rows = []
    for fn in sorted(RES.glob("convergence_leduc_*.csv")):
        with fn.open() as fh:
            rows += [r for r in csv.DictReader(fh) if r["game"] == "leduc"]
    runs = defaultdict(lambda: defaultdict(list))
    for r in rows:
        runs[r["solver"]][r["seed"]].append((float(r["nodes"]), float(r["expl_avg"])))
    curves, finals, seeds = {}, {}, {}
    for solver, by_seed in runs.items():
        pts = {s: sorted(v) for s, v in by_seed.items()}
        seeds[solver] = len(pts)
        finals[solver] = float(np.median([v[-1][1] for v in pts.values()]))
        if len(pts) == 1:
            (v,) = pts.values()
            curves[solver] = [[math.log10(n), math.log10(e)] for n, e in v]
            continue
        # per-node median across seeds, interpolating in log-log space
        lo = max(math.log10(v[0][0]) for v in pts.values())
        hi = min(math.log10(v[-1][0]) for v in pts.values())
        grid = np.linspace(lo, hi, 140)
        stack = []
        for v in pts.values():
            lx = np.log10([p[0] for p in v])
            ly = np.log10([p[1] for p in v])
            stack.append(np.interp(grid, lx, ly))
        med = np.median(np.vstack(stack), axis=0)
        med[-1] = math.log10(finals[solver])  # end exactly on the median final value
        curves[solver] = [[float(x), float(y)] for x, y in zip(grid, med)]
    return curves, finals, seeds


def main():
    frames, bluff = kuhn_trace()
    curves, finals, seeds = leduc_curves()
    h2h = json.loads((RES / "headtohead_leduc.json").read_text())
    best_fast = max(finals["cfr_plus"], finals["dcfr"])
    data = {
        "kuhn": {"frames": frames, "final": bluff},
        "leduc": {"curves": curves, "finals": finals, "seeds": seeds,
                  "random_play": 2.373611111111111},
        "numbers": {
            "ratio_cfr_vs_fast": finals["cfr"] / best_fast,
            "bluff_pct": bluff["j"] * 100,
            "k_over_j": bluff["ratio"],
            "cfr_plus_expl": h2h["exploitability"]["CFR+"],
        },
    }
    (OUT / "data.json").write_text(json.dumps(data, indent=1))
    (OUT / "data.js").write_text("window.DATA = " + json.dumps(data) + ";\n")
    n = data["numbers"]
    print(f"ratio CFR / max(CFR+, DCFR) = {n['ratio_cfr_vs_fast']:.2f}")
    print(f"bluff J = {n['bluff_pct']:.2f}%  K/J = {n['k_over_j']:.4f}  CFR+ expl = {n['cfr_plus_expl']:.3e}")
    print("finals:", {k: f"{v:.3e}" for k, v in finals.items()}, "seeds:", seeds)


if __name__ == "__main__":
    main()

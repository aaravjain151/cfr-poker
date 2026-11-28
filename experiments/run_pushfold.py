"""Heads-up push/fold Hold'em: solve with CFR+ at several stack depths.

For each stack S (bb) runs CFR+ until the AVERAGE policy's exact
exploitability is below --target (default 1e-4 bb/hand), checking every
--check-every iterations (evaluation time is excluded from the training clock).
Saves per stack: iterations, seconds, exploitability, SB game value, SB shove
and BB call probabilities per class (13x13 grids + label grid) and the
combo-weighted % of hands shoved / called.

For 10 bb it also records exploitability vs iteration (log-spaced checkpoints)
for CFR+ and vanilla CFR.

Published heads-up Nash push/fold numbers (no ante, HoldemResources calculator,
via PokerStrategy) are stored next to ours for comparison.

Usage:
    python experiments/run_pushfold.py                   # all stacks + 10 bb curves
    python experiments/run_pushfold.py --stacks 10 --no-curves

Writes experiments/results/pushfold.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cfrpoker.algorithms import get_solver  # noqa: E402
from cfrpoker.eval import best_response, expected_values, exploitability  # noqa: E402
from cfrpoker.policy import TabularPolicy  # noqa: E402
from cfrpoker.games.pushfold import (  # noqa: E402
    CLASS_LABELS, COMBOS, RANKS, PushFoldHoldem, combo_weighted_pct, label_grid,
    label_to_class, load_equity_table, strategy_probs, to_grid,
)

OUT = ROOT / "experiments" / "results" / "pushfold.json"
STACKS = [5, 7, 7.5, 8, 10, 12, 12.5, 13, 15, 20]   # every published stack, plus two midpoints

# ---------------------------------------------------------------------------
# Published reference (no ante, 0% future-game edge). Source tables computed
# with the HoldemResources ICM/Nash calculator, reproduced by PokerStrategy.
# Percentages are combo-weighted (share of the 1326 starting hands).
# ---------------------------------------------------------------------------
PUBLISHED_URL = "https://www.pokerstrategy.com/strategy/sit-and-go/1779/"
PUBLISHED_PCT = {   # stack: (SB push %, BB call %), no ante
    5: (74.1, 68.6), 7: (66.2, 50.8), 8: (62.6, 48.4), 10: (56.6, 38.5), 12: (51.4, 33.0),
    13: (49.0, 31.8), 15: (45.7, 28.4), 20: (40.9, 21.7),
}
PUBLISHED_RANGES_10BB = {
    "sb_push": "22+, Kx+, Q2s+, Q7o+, J3s+, J8o+, T5s+, T8o+, 95s+, 97o+, 85s+, 87o, 74s+, 64s+, 53s+",
    "bb_call": "22+, Ax+, K2s+, K6o+, Q6s+, Q8o+, J8s+, J9o+, T9s",
}


def parse_range(text: str) -> set[int]:
    """Expand PokerStrategy-style range notation into class indices.

    '22+' all pairs >= 22; 'Kx+' every hand containing a K or better card;
    'Q7o+' Q7o..QJo; 'J3s+' J3s..JTs; '87o' one class.
    """
    order = RANKS[::-1]                       # '23456789TJQKA', ascending
    out: set[int] = set()
    for tok in (t.strip() for t in text.split(",")):
        plus = tok.endswith("+")
        tok = tok.rstrip("+")
        if len(tok) == 2 and tok[0] == tok[1]:                       # pairs
            lo = order.index(tok[0])
            ranks = order[lo:] if plus else tok[0]
            out |= {label_to_class(r * 2) for r in ranks}
        elif tok[1] == "x":                                          # any hand with this card or better
            lo = order.index(tok[0])
            out |= {i for i, lab in enumerate(CLASS_LABELS) if order.index(lab[0]) >= lo}
        else:
            hi, kick, kind = tok[0], tok[1], tok[2]
            kicks = order[order.index(kick):order.index(hi)] if plus else kick
            out |= {label_to_class(hi + k + kind) for k in kicks}
    return out


def published_policy(game: PushFoldHoldem) -> TabularPolicy:
    """The published 10 bb ranges as a pure TabularPolicy in our game."""
    pol = TabularPolicy(game)
    push, call = (parse_range(PUBLISHED_RANGES_10BB[k]) for k in ("sb_push", "bb_call"))
    for i, lab in enumerate(CLASS_LABELS):
        pol.probs[f"SB:{lab}"] = np.array([0.0, 1.0]) if i in push else np.array([1.0, 0.0])
        pol.probs[f"BB:{lab}:shove"] = np.array([0.0, 1.0]) if i in call else np.array([1.0, 0.0])
    return pol


def published_comparison(game: PushFoldHoldem, sb: np.ndarray, bb: np.ndarray) -> dict:
    pol = published_policy(game)
    v0, v1 = expected_values(game, pol)
    res = {"published_policy_in_our_game": {
        "exploitability": exploitability(game, pol),
        "sb_value_bb": v0,
        "sb_best_response_gain": best_response(game, pol, 0)[0] - v0,
        "bb_best_response_gain": best_response(game, pol, 1)[0] - v1,
    }}
    for key, ours in (("sb_push", sb), ("bb_call", bb)):
        pub = parse_range(PUBLISHED_RANGES_10BB[key])
        pub_vec = np.array([1.0 if i in pub else 0.0 for i in range(169)])
        ours_in = ours > 0.5
        res[key] = {
            "published_range": PUBLISHED_RANGES_10BB[key],
            "published_pct_from_range": round(combo_weighted_pct(pub_vec), 2),
            "ours_pct": round(combo_weighted_pct(ours), 2),
            "only_ours": [CLASS_LABELS[i] for i in range(169) if ours_in[i] and i not in pub],
            "only_published": [CLASS_LABELS[i] for i in range(169) if not ours_in[i] and i in pub],
            "our_prob_on_disagreements": {CLASS_LABELS[i]: round(float(ours[i]), 4) for i in range(169)
                                          if ours_in[i] != (i in pub)},
        }
    return res


# ---------------------------------------------------------------------------
def solve_stack(stack: float, target: float, check_every: int, max_iters: int) -> dict:
    game = PushFoldHoldem(stack)
    solver = get_solver("cfr_plus")(game)
    train, expl, trace = 0.0, float("inf"), []
    while solver.iterations < max_iters:
        t0 = time.perf_counter()
        solver.run(check_every)
        train += time.perf_counter() - t0
        expl = exploitability(game, solver.average_policy())
        trace.append([solver.iterations, expl])
        if expl < target:
            break
    avg = solver.average_policy()
    sb, bb = strategy_probs(avg)
    mixed = {CLASS_LABELS[i]: {"sb_shove": round(float(sb[i]), 4)} for i in range(169) if 0.01 < sb[i] < 0.99}
    for i in range(169):
        if 0.01 < bb[i] < 0.99:
            mixed.setdefault(CLASS_LABELS[i], {})["bb_call"] = round(float(bb[i]), 4)
    row = {
        "stack_bb": stack,
        "solver": "cfr_plus (alternating updates, linear averaging, delay 0)",
        "iterations": solver.iterations,
        "seconds": round(train, 2),
        "exploitability": expl,
        "exploitability_current_policy": exploitability(game, solver.current_policy()),
        "sb_value_bb": expected_values(game, avg)[0],
        "sb_shove_pct": round(combo_weighted_pct(sb), 3),
        "bb_call_pct": round(combo_weighted_pct(bb), 3),
        "sb_shove_grid": np.round(to_grid(sb), 5).tolist(),
        "bb_call_grid": np.round(to_grid(bb), 5).tolist(),
        "mixed_classes": mixed,
        "check_trace": trace,
    }
    if stack == 10:
        row["published_comparison_10bb"] = published_comparison(game, sb, bb)
    return row


def curve(solver_name: str, stack: float, max_iters: int, points: int) -> dict:
    game = PushFoldHoldem(stack)
    solver = get_solver(solver_name)(game)
    checkpoints = np.unique(np.geomspace(1, max_iters, points).astype(int))
    rows, train = [], 0.0
    for c in checkpoints:
        t0 = time.perf_counter()
        solver.run(int(c) - solver.iterations)
        train += time.perf_counter() - t0
        rows.append({"iteration": int(c), "nodes": solver.nodes_touched, "seconds": round(train, 3),
                     "expl_avg": exploitability(game, solver.average_policy()),
                     "expl_current": exploitability(game, solver.current_policy())})
    return {"solver": solver_name, "stack_bb": stack, "points": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stacks", nargs="+", type=float, default=STACKS)
    ap.add_argument("--target", type=float, default=1e-4, help="exploitability target (bb/hand)")
    ap.add_argument("--check-every", type=int, default=10)
    ap.add_argument("--max-iters", type=int, default=5000)
    ap.add_argument("--curve-iters", type=int, default=2000)
    ap.add_argument("--curve-points", type=int, default=30)
    ap.add_argument("--no-curves", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    table = load_equity_table()
    t0 = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        curve_jobs = [] if args.no_curves else [
            pool.submit(curve, name, 10.0, args.curve_iters, args.curve_points) for name in ("cfr", "cfr_plus")]
        stack_jobs = [pool.submit(solve_stack, float(s), args.target, args.check_every, args.max_iters)
                      for s in args.stacks]
        stacks = []
        for job in stack_jobs:
            r = job.result()
            stacks.append(r)
            print(f"{r['stack_bb']:>5g} bb: {r['iterations']:>4} its {r['seconds']:7.1f}s  "
                  f"expl {r['exploitability']:.2e}  SB value {r['sb_value_bb']:+.5f}  "
                  f"SB shove {r['sb_shove_pct']:.1f}%  BB call {r['bb_call_pct']:.1f}%", flush=True)
        curves = [j.result() for j in curve_jobs]

    out = {
        "game": "pushfold (heads-up NLHE shove/fold, SB 0.5 / BB 1, no ante, 169 hand classes)",
        "units": "bb per hand; exploitability = NashConv / 2; percentages combo-weighted over 1326 hands",
        "target_exploitability": args.target,
        "equity_table": {"path": "data/holdem_equity_169.npz", "method": str(table["method"]),
                         "exact_check": [str(x) for x in table["exact_check"]]},
        "labels_grid": label_grid(),
        "class_combos_grid": to_grid(COMBOS).astype(int).tolist(),
        "stacks": stacks,
        "curves_10bb": curves,
        "published": {"source": PUBLISHED_URL,
                      "note": "No ante, 0% future-game edge; computed with the HoldemResources calculator. "
                              "The article notes results can differ by ~0.5% or one hand between programs.",
                      "pct_by_stack": {str(k): {"sb_push_pct": v[0], "bb_call_pct": v[1]}
                                       for k, v in PUBLISHED_PCT.items()}},
        "wall_seconds": round(time.perf_counter() - t0, 1),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

"""Trace how a solver's Kuhn strategy evolves: the data behind 'watch it learn
to bluff' (poster tile + live demo).

For each log-spaced checkpoint we save, for all 12 Kuhn infosets, the BET
probability (action 1 = bet/call) under the average AND current policies, plus
exploitability and game value. Output: experiments/results/kuhn_trace_<solver>.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cfrpoker.algorithms import get_solver  # noqa: E402
from cfrpoker.eval import expected_values, exploitability  # noqa: E402
from cfrpoker.games import load_game  # noqa: E402


def trace(solver_name: str, iterations: int, points: int, seed: int = 0) -> dict:
    game = load_game("kuhn")
    solver = get_solver(solver_name)(game, seed=seed)
    checkpoints = sorted(set(np.unique(np.geomspace(1, iterations, points).astype(int)).tolist()))
    keys = list(solver.tree.infoset_keys)
    frames = []
    for target in checkpoints:
        while solver.iterations < target:
            solver.iterate()
        avg, cur = solver.average_policy(), solver.current_policy()
        frames.append({
            "iteration": solver.iterations,
            "exploitability": exploitability(game, avg),
            "exploitability_current": exploitability(game, cur),
            "value": expected_values(game, avg)[0],
            "bet_avg": {k: float(avg.probs[k][1]) for k in keys},
            "bet_current": {k: float(cur.probs[k][1]) for k in keys},
        })
    return {"solver": solver_name, "game": "kuhn", "infosets": keys, "frames": frames}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--solvers", nargs="+", default=["cfr", "cfr_plus", "mccfr_es", "qlearning"])
    ap.add_argument("--iterations", type=int, default=20000)
    ap.add_argument("--points", type=int, default=120)
    args = ap.parse_args()
    out_dir = ROOT / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    for s in args.solvers:
        data = trace(s, args.iterations, args.points)
        (out_dir / f"kuhn_trace_{s}.json").write_text(json.dumps(data))
        last = data["frames"][-1]
        print(f"{s:10s} iter {last['iteration']:>6}: exploitability {last['exploitability']:.5f}, "
              f"value {last['value']:+.5f}, J-bluff {last['bet_avg']['J:']:.3f}, "
              f"K-bet {last['bet_avg']['K:']:.3f}")


if __name__ == "__main__":
    main()

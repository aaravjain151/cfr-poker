"""Which part of CFR+ matters? A 2x2 ablation on Leduc Hold'em.

CFR+ changes vanilla CFR in two ways: it floors cumulative regrets at zero
(regret matching+) and it weights iteration t's strategy by t in the average
(linear averaging). This script crosses the two choices, with alternating
updates and the same 5e7-node budget as the main comparison:

    floor  averaging   name
    no     uniform     vanilla CFR
    no     linear      CFR + linear averaging
    yes    uniform     regret matching+ with uniform averaging
    yes    linear      CFR+

Output: experiments/results/weighting.json
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cfrpoker.algorithms._full_traversal import FullTraversalSolver  # noqa: E402
from cfrpoker.eval import exploitability  # noqa: E402
from cfrpoker.games import load_game  # noqa: E402


class WeightingSolver(FullTraversalSolver):
    """Vanilla-CFR walk with an optional regret floor and optional linear averaging."""

    name = "weighting"

    def __init__(self, game, seed: int = 0, floor: bool = False, linear: bool = False):
        super().__init__(game, seed, alternating=True)
        self.floor, self.linear = floor, linear

    def _accumulate(self, player, t, inst_regret, reach_strategy):
        w = t if self.linear else 1
        for i in self.player_infosets[player]:
            R = self.regret_sum[i] + self._arr(inst_regret[i])
            self.regret_sum[i] = np.maximum(R, 0.0) if self.floor else R
            self.strategy_sum[i] += w * self._arr(reach_strategy[i])


VARIANTS = [
    ("vanilla CFR", False, False),
    ("linear averaging only", False, True),
    ("regret floor only", True, False),
    ("CFR+ (both)", True, True),
]


def curve(job: tuple) -> dict:
    label, floor, linear, budget, points = job
    game = load_game("leduc")
    solver = WeightingSolver(game, floor=floor, linear=linear)
    pts, t_train = [], 0.0
    for target in np.unique(np.geomspace(2e4, budget, points).astype(np.int64)):
        t0 = time.perf_counter()
        while solver.nodes_touched < target:
            solver.iterate()
        t_train += time.perf_counter() - t0
        pts.append({"nodes": int(solver.nodes_touched), "iteration": solver.iterations,
                    "seconds": round(t_train, 3), "expl": exploitability(game, solver.average_policy())})
    return {"label": label, "floor": floor, "linear": linear, "points": pts}


def main() -> None:
    jobs = [(label, floor, linear, 5e7, 24) for label, floor, linear in VARIANTS]
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        for r in pool.map(curve, jobs):
            results.append(r)
            print(f"[{time.time() - t0:5.0f}s] {r['label']:24s} {r['points'][-1]['expl']:.2e}", flush=True)
    out = ROOT / "experiments" / "results" / "weighting.json"
    out.write_text(json.dumps(results))
    print("wrote", out)


if __name__ == "__main__":
    main()

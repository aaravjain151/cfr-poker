"""Ablation studies on Leduc Hold'em (the "bunch of analysis").

1. Update scheme: vanilla CFR with alternating vs simultaneous updates.
2. Outcome-sampling exploration epsilon in {0.1, 0.3, 0.6, 0.9} (3 seeds each).
3. CFR+ averaging delay d in {0, 50, 200}.
4. Discounted CFR alpha in {1.0, 1.5, 3.0} (beta=0, gamma=2).

Every run gets a fixed budget in nodes touched; exploitability of the average
policy is evaluated exactly at log-spaced checkpoints.

Output: experiments/results/ablations.json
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

from cfrpoker.algorithms.cfr import CFRSolver  # noqa: E402
from cfrpoker.algorithms.cfr_plus import CFRPlusSolver  # noqa: E402
from cfrpoker.algorithms.dcfr import DCFRSolver  # noqa: E402
from cfrpoker.algorithms.mccfr import OutcomeSamplingMCCFR  # noqa: E402
from cfrpoker.eval import exploitability  # noqa: E402
from cfrpoker.games import load_game  # noqa: E402

CLASSES = {"cfr": CFRSolver, "cfr_plus": CFRPlusSolver, "dcfr": DCFRSolver, "mccfr_os": OutcomeSamplingMCCFR}


def curve(job: tuple) -> dict:
    study, label, cls_name, kwargs, seed, budget, points = job
    game = load_game("leduc")
    solver = CLASSES[cls_name](game, seed=seed, **kwargs)
    pts, t_train = [], 0.0
    for target in np.unique(np.geomspace(2e4, budget, points).astype(np.int64)):
        t0 = time.perf_counter()
        while solver.nodes_touched < target:
            solver.iterate()
        t_train += time.perf_counter() - t0
        pts.append({"nodes": int(solver.nodes_touched), "iteration": solver.iterations,
                    "seconds": round(t_train, 3), "expl": exploitability(game, solver.average_policy())})
    return {"study": study, "label": label, "seed": seed, "kwargs": kwargs, "points": pts}


def main() -> None:
    jobs = []
    jobs += [("update_scheme", "alternating", "cfr", {"alternating": True}, 0, 5e7, 24),
             ("update_scheme", "simultaneous", "cfr", {"alternating": False}, 0, 5e7, 24)]
    for eps in (0.1, 0.3, 0.6, 0.9):
        for seed in (0, 1, 2):
            jobs.append(("os_epsilon", f"ε = {eps}", "mccfr_os", {"epsilon": eps}, seed, 2e7, 16))
    for d in (0, 50, 200):
        jobs.append(("cfr_plus_delay", f"d = {d}", "cfr_plus", {"delay": d}, 0, 2e7, 16))
    for a in (1.0, 1.5, 3.0):
        jobs.append(("dcfr_alpha", f"α = {a}", "dcfr", {"alpha": a, "beta": 0.0, "gamma": 2.0}, 0, 2e7, 16))
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        for r in pool.map(curve, jobs):
            results.append(r)
            print(f"[{time.time() - t0:5.0f}s] {r['study']:15s} {r['label']:14s} seed {r['seed']}: "
                  f"{r['points'][-1]['expl']:.2e}", flush=True)
    out = ROOT / "experiments" / "results" / "ablations.json"
    out.write_text(json.dumps(results))
    print("wrote", out)


if __name__ == "__main__":
    main()

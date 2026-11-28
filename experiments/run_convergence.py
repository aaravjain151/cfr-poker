"""Convergence experiments: exploitability vs compute for every solver.

All solvers get the SAME budget measured in game-tree nodes touched, the
fairest cost measure across full-traversal and sampling methods (wall-clock
seconds are recorded too). Exploitability of the average policy is evaluated
exactly at log-spaced checkpoints; evaluation time is excluded from the
training clock.

Usage:
    python experiments/run_convergence.py --game leduc --budget 4e7 \
        --solvers cfr cfr_plus dcfr mccfr_es mccfr_os qlearning --seeds 0 1 2 3 4

Writes experiments/results/convergence_<game>.csv (one row per checkpoint).
Deterministic solvers (cfr, cfr_plus, dcfr) run with seed 0 only.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cfrpoker.algorithms import get_solver  # noqa: E402
from cfrpoker.eval import expected_values, exploitability  # noqa: E402
from cfrpoker.games import load_game  # noqa: E402

DETERMINISTIC = {"cfr", "cfr_plus", "dcfr"}
TRACK_CURRENT = {"cfr", "cfr_plus", "dcfr", "qlearning"}
FIELDS = ["game", "solver", "seed", "iteration", "nodes", "seconds",
          "expl_avg", "expl_current", "value_avg"]


def run_one(game_name: str, solver_name: str, seed: int, budget: float,
            max_seconds: float, points: int) -> list[dict]:
    game = load_game(game_name)
    solver = get_solver(solver_name)(game, seed=seed)
    checkpoints = np.unique(np.geomspace(100, budget, points).astype(np.int64))
    rows, k, train_time = [], 0, 0.0
    while k < len(checkpoints):
        t0 = time.perf_counter()
        while solver.nodes_touched < checkpoints[k]:
            solver.iterate()
        train_time += time.perf_counter() - t0
        while k < len(checkpoints) and solver.nodes_touched >= checkpoints[k]:
            k += 1
        avg = solver.average_policy()
        row = {
            "game": game_name, "solver": solver_name, "seed": seed,
            "iteration": solver.iterations, "nodes": solver.nodes_touched,
            "seconds": round(train_time, 4),
            "expl_avg": exploitability(game, avg),
            "expl_current": (exploitability(game, solver.current_policy())
                             if solver_name in TRACK_CURRENT else ""),
            "value_avg": expected_values(game, avg)[0],
        }
        rows.append(row)
        if train_time > max_seconds:
            break
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="kuhn")
    ap.add_argument("--solvers", nargs="+",
                    default=["cfr", "cfr_plus", "dcfr", "mccfr_es", "mccfr_os", "qlearning"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--budget", type=float, default=1e7, help="nodes touched per run")
    ap.add_argument("--max-seconds", type=float, default=900, help="training time cap per run")
    ap.add_argument("--points", type=int, default=40, help="log-spaced checkpoints")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--tag", default="", help="suffix so separate batches don't overwrite each other")
    args = ap.parse_args()

    jobs = [(s, seed) for s in args.solvers
            for seed in ([0] if s in DETERMINISTIC else args.seeds)]
    out = ROOT / "experiments" / "results" / f"convergence_{args.game}{'_' + args.tag if args.tag else ''}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_one, args.game, s, seed, args.budget,
                               args.max_seconds, args.points): (s, seed)
                   for s, seed in jobs}
        for f in as_completed(futures):
            s, seed = futures[f]
            r = f.result()
            rows.extend(r)
            last = r[-1]
            print(f"[{time.time() - t0:6.0f}s] {s:10s} seed {seed}: "
                  f"{last['iteration']:>8} iters, {last['nodes']:.2e} nodes, "
                  f"{last['seconds']:7.1f}s, exploitability {last['expl_avg']:.5f}", flush=True)
    rows.sort(key=lambda r: (r["solver"], r["seed"], r["nodes"]))
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()

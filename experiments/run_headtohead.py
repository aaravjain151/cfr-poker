"""Head-to-head matchups and the exploit-vs-safety comparison.

Trains each solver once (fixed budget), then computes EXACT chips/hand for
every pair of strategies, averaged over both seats (no sampling noise).

Also: for every fixed baseline, the best-response strategy that exploits it
maximally, and how exploitable that best response is itself. This is the
"Nash is safe, exploitation is risky" story.

Output: experiments/results/headtohead_<game>.json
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
from cfrpoker.algorithms.baselines import BASELINES  # noqa: E402
from cfrpoker.eval import best_response, exploitability, matchup_matrix  # noqa: E402
from cfrpoker.games import load_game  # noqa: E402
from cfrpoker.policy import TabularPolicy, enumerate_infosets  # noqa: E402

BUDGET = 5e7  # nodes touched: the SAME budget as the convergence race, so numbers agree across tiles
TRAIN = ["cfr_plus", "cfr", "mccfr_es", "qlearning"]
NAMES = {"cfr_plus": "CFR+", "cfr": "CFR", "mccfr_es": "MCCFR", "qlearning": "Q-learning",
         "rule_based": "Rule-based", "always_raise": "Always raise", "always_call": "Always call",
         "random": "Random"}


def best_response_policy(game, opponent: TabularPolicy) -> TabularPolicy:
    """A full strategy (both seats) that best-responds to ``opponent``."""
    infosets = enumerate_infosets(game)
    pol = TabularPolicy.uniform(game)
    for seat in (0, 1):
        _, actions = best_response(game, opponent, seat)
        for key, a in actions.items():
            legal = infosets[key].actions
            pol.probs[key] = np.array([1.0 if x == a else 0.0 for x in legal])
    return pol


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="leduc")
    args = ap.parse_args()
    game = load_game(args.game)

    policies: dict[str, TabularPolicy] = {}
    expl: dict[str, float] = {}
    trained = {}
    for s in TRAIN:
        solver = get_solver(s)(game, seed=0)
        while solver.nodes_touched < BUDGET:
            solver.iterate()
        policies[NAMES[s]] = solver.average_policy()
        trained[s] = {"iterations": solver.iterations, "nodes": solver.nodes_touched}
        print(f"trained {s}: {solver.iterations} iterations, {solver.nodes_touched:.2e} nodes", flush=True)
    for b in ["rule_based", "always_raise", "always_call", "random"]:
        policies[NAMES[b]] = BASELINES[b](game)
    for n, p in policies.items():
        expl[n] = exploitability(game, p)

    names, matrix = matchup_matrix(game, policies)

    exploit = []
    nash = policies["CFR+"]
    for b in ["Rule-based", "Always raise", "Always call", "Random", "Q-learning"]:
        br = best_response_policy(game, policies[b])
        exploit.append({
            "opponent": b,
            "nash_wins": float(matrix[names.index("CFR+")][names.index(b)]),
            "best_response_wins": float(_vs(game, br, policies[b])),
            "best_response_exploitability": float(exploitability(game, br)),
            "nash_exploitability": float(expl["CFR+"]),
        })
    out = {"game": args.game, "names": names, "matrix": np.asarray(matrix).tolist(),
           "exploitability": expl, "train": trained, "exploit_vs_safety": exploit}
    path = ROOT / "experiments" / "results" / f"headtohead_{args.game}.json"
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("exploitability", "exploit_vs_safety")}, indent=1))


def _vs(game, a, b) -> float:
    from cfrpoker.eval import exact_matchup
    return exact_matchup(game, a, b)


if __name__ == "__main__":
    main()

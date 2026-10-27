# cfr-poker

Counterfactual regret minimization (CFR, CFR+, Monte Carlo CFR) for Kuhn poker and
Leduc Hold'em. This is a CS 5100 (Foundations of AI, Northeastern, Fall 2026) final project.

**Status:** the game engines and exact exploitability evaluation are done and validated.
The solvers are next.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m pytest -q
python scripts/inspect_game.py leduc
```

## What is verified
| Check | Result |
|---|---|
| Kuhn equilibrium (α = 0, 1/6, 1/3): game value | −1/18 |
| Kuhn equilibrium: exploitability | 0 |
| Uniform-policy exploitability, Kuhn / Leduc | 0.458333 / 2.373611 (matches OpenSpiel) |
| Random policies, full game-tree lockstep vs OpenSpiel | identical rules, payoffs, exploitability |
| Information sets, Kuhn / Leduc (suit-isomorphic) | 12 / 288 |

See `skills.md` for architecture, conventions and the roadmap.

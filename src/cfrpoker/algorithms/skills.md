# skills.md — algorithms/

## Purpose
The project's core work: the CFR family and the baselines. Nothing here is
implemented yet; this file is the contract each solver should follow.

## Solver contract
```python
class Solver:
    def __init__(self, game: Game, seed: int = 0): ...
    def iterate(self) -> None: ...          # one iteration (both players)
    def average_policy(self) -> TabularPolicy: ...
    nodes_touched: int                      # cumulative, for cost-fair plots
```
Store per-infoset arrays keyed by `game.infoset_key(state)`:
`regret_sum[key]`, `strategy_sum[key]` (length = len(legal_actions)).

## Planned files
- `cfr.py`: vanilla CFR. Full traversal, regret matching, average weighted by own reach.
- `cfr_plus.py`: regret floor at 0 after each update, alternating updates,
  average weighted by iteration t.
- `mccfr.py`: external sampling and outcome sampling (importance-weighted).
- `qlearning.py`: self-play tabular Q-learning baseline (no equilibrium guarantee).
- `baselines.py`: random, always-call, hand-strength rule player.

## Correctness checklist per solver
- [ ] Kuhn exploitability → < 1e-3 within the expected iteration budget
- [ ] Kuhn average policy: `K:b` calls with prob ≈ 1, `J:b` folds with prob ≈ 1
- [ ] Kuhn value under the average policy ≈ −1/18
- [ ] Leduc exploitability decreases on a log-log plot
- [ ] Sampling methods: report the mean ± std over ≥ 5 seeds

## Pitfalls
- Counterfactual value uses the opponent's and chance's reach, NOT your own.
- Regret matching with all non-positive regrets → play uniform.
- Measure the AVERAGE policy, not the current one (except as an extra CFR+ curve).
- Outcome sampling needs exploration ε (≈ 0.6 in Lanctot et al.) for the sampling policy.

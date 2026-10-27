# skills.md — eval/

## Purpose
Exact (non-sampled) evaluation of tabular strategy profiles. This code is the
ground truth for every result in the report, so treat it as **critical**.

## API
- `expected_values(game, policy) -> (v0, v1)`: payoff when both players follow `policy`.
- `best_response(game, policy, i) -> (value, {infoset: action})`: player i's
  best deterministic counter-strategy.
- `nash_conv(game, policy)`: Σ_i (BR value_i − value_i).
- `exploitability(game, policy)`: NashConv / 2. Same definition as OpenSpiel.

## How the best response works
Forward pass: group player i's histories by infoset, recording each history's
counterfactual reach (chance × opponent). Then a memoized recursion: at an
i-node, take the action maximizing Σ_h reach(h)·v(h·a) over the WHOLE
infoset. Picking per-history would "see" the opponent's card and overstate
exploitability.

## Validation (must stay green)
- Kuhn equilibrium family (α ∈ {0, 1/6, 1/3}) → value −1/18, exploitability 0.
- Uniform policy → 0.4583333 (Kuhn), 2.3736111 (Leduc), matching OpenSpiel.
- Random Dirichlet policies → exact match with OpenSpiel exploitability.

## Performance
Leduc uniform exploitability takes about 0.2 s. During CFR runs, evaluate every
k iterations (e.g. on a log-spaced schedule) rather than every iteration.

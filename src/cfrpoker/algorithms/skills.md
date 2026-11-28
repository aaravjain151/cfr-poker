# skills.md — algorithms/

## Purpose
The project's core work: the CFR family and the baselines, all written from
scratch on top of `base.Solver` and the compiled tree in `../tree.py`.

## Solver contract (base.py)
```python
class Solver:
    def __init__(self, game, seed=0)   # self.tree, self.rng (seeded), tables below
    def _iterate(self, t)              # implement: one iteration, t = 1, 2, ...
    regret_sum[i], strategy_sum[i]     # per infoset id, aligned with tree.infoset_actions[i]
    nodes_touched                      # +1 per node visited (chance, decision, terminal)
    average_policy() / current_policy()
```
Look solvers up by name: `get_solver("cfr_plus")` (see `__init__.py`).

## Files
| file | class / name | notes |
|---|---|---|
| `_full_traversal.py` | `FullTraversalSolver` | shared walk: regret r^t(I,a) with chance×opponent reach, strategy s^t with own reach; alternating or simultaneous |
| `cfr.py` | `CFRSolver` "cfr" | R += r, S += s; `alternating=True` default (as OpenSpiel) |
| `cfr_plus.py` | `CFRPlusSolver` "cfr_plus" | floor regrets at 0 per infoset after each player's walk; average weight max(t−d,0) |
| `dcfr.py` | `DCFRSolver` "dcfr" | α=1.5, β=0, γ=2; discount after adding r^t; S *= (t/(t+1))^γ |
| `mccfr.py` | `ExternalSamplingMCCFR` "mccfr_es", `OutcomeSamplingMCCFR` "mccfr_os" | plain-float tables; ε=0.6 for OS |
| `qlearning.py` | `QLearningSolver` "qlearning" | independent self-play, ε-greedy; current = greedy, average = reach-weighted ε-greedy |
| `baselines.py` | `BASELINES` | random, always_call, always_raise, rule_based (rules in docstring) |

## Measured performance (Leduc, average policy)
- CFR+ 2.6e-4 @1k its, 7.9e-6 @10k · DCFR 1.7e-4 / 7.6e-6 · CFR 1.2e-2 / 2.0e-3
- MCCFR-ES 0.012 @1e6 its (45 nodes/it) · MCCFR-OS 0.12 @1e6 its (16 nodes/it)
- Q-learning plateaus ~0.62 (1e6 hands)

## Correctness checklist per solver (all ✓ as of 2026-11-27)
- [x] Kuhn exploitability → near 0; value ≈ −1/18; `K:b` calls, `J:b` folds
- [x] Deterministic solvers match OpenSpiel iterate-for-iterate (tests/test_cfr.py)
- [x] Sampling solvers reproducible per seed; ≥2× threshold margin over seeds 0..4

## Pitfalls (learned the hard way)
- Alternating updates: after player 0's walk, update ITS regrets and strategy BEFORE
  player 1's walk. CFR+ flooring and DCFR discounting are per infoset after a walk,
  never per history during it.
- Prune a subtree only when BOTH players' reach is 0; pruning on opponent reach
  alone silently drops own-reach contributions to the average strategy.
- DCFR: OpenSpiel adds t^γ·s^t; we multiply S by (t/(t+1))^γ. Identical after
  normalization and overflow-free. LCFR = DCFR(1,1,1), a free cross-check.
- MCCFR averaging: ES "simple" updates the OPPONENT's strategy_sum unweighted; OS
  updates the traverser's own nodes with π_i(h)/q(h). Mixing these up biases the
  average policy without failing anything obvious.
- Speed: for 2–3-action rows, Python float lists beat numpy several-fold; draw RNG
  uniforms in blocks (`rng.random(16384).tolist()` then `pop()`), ~10× cheaper than
  scalar `rng.random()` and still reproducible per seed.
- mccfr.py exposes regret_sum/strategy_sum as numpy COPIES: writing into them does nothing.

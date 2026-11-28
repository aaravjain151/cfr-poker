# skills.md — holdem/

## Purpose
"Flop Hold'em": real heads-up LIMIT Texas Hold'em (52 cards, standard hand
ranking) truncated to two betting rounds. Preflop and flop are bet normally;
the turn and river are dealt with NO betting (check-down to showdown). Too big
for the compiled-tree solvers, so it has its own sampled solver and a card
abstraction. This package does NOT use the `Game` interface for Hold'em itself
(the full tree has ~10^14 deals); `mccfr_sampled.GameSampler` lets the same
solver also run on Kuhn/Leduc for validation.

## Rules (flop_holdem.py)
- SB = player 0 posts 1, BB = player 1 posts 2. Preflop raises of 2, SB first;
  flop bets/raises of 4, BB first. Max 4 bets per round, the BB blind counting
  as the first preflop bet (raises to 4, 6, 8).
- FOLD = 0, CALL = 1 (check/call), RAISE = 2 (bet/raise), as in Leduc. FOLD is
  legal only when facing a bet. A round closes on a check/call once both players
  have acted in it (BB gets its option after an SB limp).
- Betting tree: 204 nodes, 78 decision nodes (8 preflop, 70 flop); max pot 48.

## Abstraction (abstraction.py) — the data that makes it fit
- Preflop: equity vs ONE uniformly random hand (exact), 169 classes sorted and cut
  into K_pre equal-combo-mass buckets (K_pre = 169 is lossless).
- Flop: exact E[HS] = mean over all 1081 turn+river runouts of P(win)+P(tie)/2 vs
  all 990 opponent hands. Equal-frequency buckets over the UNCONDITIONAL
  (hole, flop) distribution. Flop infoset = (node, pre bucket, flop bucket).
- Table: `data/flop_holdem_tables.npz` (3.0 MB): uint16 E[HS] per (1755
  suit-isomorphic flops x 1326 combos). Built by `scripts/build_holdem_tables.py`
  in ~10 min on 2 cores (board-centric enumeration, ~0.35 s per flop).
- Lookup: raw flop -> (iso class, suit permutation); map hole cards with the same
  permutation. Any permutation that canonicalizes the flop gives the same E[HS].

## Files
| file | what |
|---|---|
| `cards.py` | card ids (4*rank+suit), 7-card evaluator (perfect-hash rank table + flush masks), combos, 169 classes, flop isomorphism |
| `abstraction.py` | `flop_ehs` (exact, one flop), `load_tables`, `lookup_ehs`, `make_abstraction(k_pre, k_flop)` |
| `flop_holdem.py` | `TREE` (card-free betting tree), `sample_raw_deals`, `FlopHoldem` (episodes, infoset ids, `describe_infoset`) |
| `mccfr_sampled.py` | `SampledMCCFR` (external sampling on sampled episodes; options `rm_plus`, `linear`), `GameSampler`, `tabular_average_policy` |
| `players.py` | `random`, `always_call`, `always_raise`, `rule_based`, `StrategyPlayer` |
| `simulate.py` | `duplicate_match(a, b, pairs, seed)` -> chips/hand, bb/100, 95% CI |

## Commands
```bash
python scripts/build_holdem_tables.py            # only if the npz is missing / format changed
python -m pytest -q tests/test_flop_holdem.py    # ~15 s
python experiments/run_flop_holdem.py            # full run -> experiments/results/flop_holdem.json
python experiments/run_flop_holdem.py --iters 20000 --pairs 3000 --curve-pairs 2000 --leduc-iters 1000 3000 --tag smoke
```

## Conventions
- Infoset ids are ints: `base[node] + b_pre` (preflop) or
  `base[node] + b_pre*K_flop + b_flop` (flop). Strategy arrays are
  (num_infosets, 3) float32, columns aligned with `TREE.actions[node]`, NaN = never averaged.
- 1 bb = 2 chips; bb/100 = 50 x chips/hand. Head-to-head is ALWAYS duplicate
  (same cards, seats swapped) and reported with a 95% CI.
- Players see raw features (hand class, exact E[HS]) and bucket them with their
  OWN abstraction, so strategies with different abstractions can play each other.

## Validation (must stay green)
- Evaluator ordering == phevaluator on 20k random 7-card hands.
- `flop_ehs` == brute-force enumeration (paired board); table lookup suit-invariant.
- Preflop equity: AA 0.8520, 72o 0.3458; within 1.3e-4 of the push/fold MC table.
- SampledMCCFR on Leduc is IDENTICAL to tree `ExternalSamplingMCCFR` for the
  same seed until the uniform buffers refill (same random stream), and its
  exploitability stays within ~1.1x of it afterwards (3 seeds).

## Dangerous areas
- Adding a betting option changes node ids and `base`: saved strategy files
  become invalid (they carry no tree hash). Retrain after any rules change.
- `canonical_flops()` order is pinned by the npz (`load_tables` asserts it).
- `flop_ehs`: hands that overlap the runout must get key 0 BEFORE the table
  lookup (duplicate cards can push the rank key past the table end).

## Lessons
- 2026-11-27: E[HS] board-centric: rank all 1176 hands once per runout, then fix
  card removal with row-wise ranks of the 49x49 hand matrix. Exact and ~0.35 s
  per flop; hole-centric enumeration would be ~1000x slower.
- 2026-11-27: Episode protocol methods as list `__getitem__` / closures instead
  of methods: ~2x faster per node. Flop Hold'em ES: ~48 nodes/iteration, ~40-70 us.
- 2026-11-27: Duplicate dealing halves the per-hand std (7.8 -> 3.9 chips):
  4x fewer hands for the same CI.
- 2026-11-27: With sampling, RM+ and linear averaging were both WORSE than plain
  RM + simple averaging on Leduc at 1e5 iterations (seed 0: 0.075 and 0.090 vs
  0.044); on Flop Hold'em 16x16 linear beat simple by only +0.46 ± 0.36 bb/100.
  Defaults stay plain RM + simple.
- 2026-11-27: Bucket-level "facts" can mislead about a specific hand: with 16
  preflop buckets the BB calls a raise with the weakest bucket 92%, but with
  lossless 169 classes it folds 72o 99.9%. Quote per-hand facts from 169x8.

## Measured (experiments/results/flop_holdem.json, 4M iterations each, seed 0)
- ~44-46 nodes/iteration for every abstraction; 40-70 us/iteration on a free core
  (500-830 s wall each while sharing 2 cores with another job).
- vs rule_based (bb/100, 95% CI, 100k duplicate pairs): 3x3 +2.5 ± 0.7, 8x8 +6.6 ± 0.7,
  16x16 +7.1 ± 0.6, 169x8 +5.6 ± 0.7. 16x16 vs 3x3 +3.4 ± 0.7; 16x16 vs 8x8 −0.05 ± 0.5.
- Leduc check, 1e5 its, mean of 3 seeds: sampled 0.0396 vs tree MCCFR-ES 0.0399.

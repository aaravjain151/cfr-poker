# skills.md — games/

## Purpose
Game engines behind the `Game` interface in `base.py`. Everything else in
the project sees games only through that interface.

## Files
- `base.py`: abstract `Game`, `CHANCE`/`TERMINAL` constants, and the contract (see docstring).
- `kuhn.py`: Kuhn poker. 3 cards, 12 infosets, value −1/18 for player 0.
- `leduc.py`: Leduc Hold'em, matching OpenSpiel `leduc_poker` rules. 288 rank-keyed infosets.
- `__init__.py`: `load_game(name)` registry.

## Rules for adding or changing a game
1. Subclass `Game`; states must be frozen dataclasses (hashable, immutable).
2. Chance nodes deal cards one at a time; `chance_outcomes` probs sum to 1.
3. `infoset_key` must include ONLY what the acting player can observe: own
   private card, public cards, full betting history. It must NOT include the
   opponent's card.
4. Same key ⇒ same acting player and same `legal_actions` (perfect recall).
5. Register the game in `GAMES` and add it to the parametrized tests.

## Leduc details that are easy to get wrong
- FOLD is illegal unless the last action in the current round was a raise.
- Raise size: 2 in round 1, 4 in round 2; max 2 raises per round.
- A round ends on `f`, or on `c` when at least 2 actions have been taken (`cc`, `rc`, `crc`, `rrc`, `crrc`).
- Player 0 acts first in BOTH rounds.
- Pair with the public card beats any non-pair; equal private ranks split.

## Lessons
- 2026-10-26: Leduc payoffs are computed by replaying the betting
  (`_contributions`), not by tracking a pot field. Fewer moving parts and
  impossible to desync from the history.
- 2026-11-28: Push/fold has 338 infosets but 142,975 nodes (two chance steps: SB class,
  then BB class given SB). ~0.15 s per CFR+ iteration, ~1.5 s per exploitability eval:
  evaluate every 10+ iterations. CFR+ reaches 1e-4 bb/hand in 120–170 iterations.
- 2026-11-28: At 1e-4 exploitability, boundary hands still show spurious mixing (84s at
  0.64 at 10 bb). Quote per-hand EV margins or solve to ~1e-5 before calling a hand
  "mixed"; at 10 bb only 43s (SB) and Q6s (BB) are truly indifferent.
- 2026-11-28: The published 10 bb ranges played inside our game are exploitable by only
  0.0010 bb/hand, so the remaining chart gap is model detail, not solver error.

# skills.md — cfr-poker (root)

Read this file and the skills.md in any folder you touch before changing code.

## Overview
CS 5100 final project (Fall 2026). Compute approximate Nash equilibria for
Kuhn poker and Leduc Hold'em with counterfactual regret minimization, then
compare the variants. The headline metric is **exploitability** (chips per hand
a best responder wins; 0 = Nash equilibrium).

Algorithms to implement (in `src/cfrpoker/algorithms/`), in this order:
1. Vanilla CFR (Zinkevich et al. 2008)
2. CFR+ (Tammelin 2014; Tammelin et al. 2015)
3. MCCFR, external sampling (Lanctot et al. 2009)
4. MCCFR, outcome sampling (Lanctot et al. 2009)
Baselines: self-play tabular Q-learning; random, always-call and rule-based players.
Stretch: Discounted CFR (Brown & Sandholm 2019), a larger Leduc variant.

Key dates: proposal Oct 26 · CFR on Kuhn by Nov 9 · CFR+ and Leduc by Nov 16 ·
MCCFR by Nov 23 · baselines and plots by Nov 30 · presentation Dec 3 ·
AAAI-format report Dec 15.

Course rule: algorithms are implemented here, from scratch. **No game-solving
libraries and no LLM in the loop.** OpenSpiel is a dev-only dependency, used only
in tests to cross-check numbers.

## Stack
Python ≥ 3.10, NumPy. pytest for tests. OpenSpiel (optional, dev only).

## Architecture
```
Game (games/base.py)  ← the only interface algorithms may use
   ├─ KuhnPoker        games/kuhn.py
   └─ LeducHoldem      games/leduc.py
TabularPolicy (policy.py)   infoset_key -> prob vector over legal actions
eval/best_response.py       expected_values, best_response, exploitability
algorithms/ (todo)          each solver produces an average TabularPolicy
```
Data flow for an experiment: `load_game(name)` → solver runs T iterations →
`solver.average_policy()` → `exploitability(game, policy)` logged every k iterations.

## Folder structure
```
src/cfrpoker/games/       game engines (skills.md inside)
src/cfrpoker/eval/        exact evaluation (skills.md inside)
src/cfrpoker/algorithms/  CFR family + baselines (skills.md inside)
src/cfrpoker/policy.py    TabularPolicy, enumerate_infosets
scripts/                  CLI entry points (inspect_game.py)
tests/                    pytest suite; must stay green
```
Planned: `experiments/` (run configs + results CSVs), `figures/`, `report/` (AAAI LaTeX).

## Commands
```bash
pip install -e ".[dev]"            # numpy, pytest, open_spiel
python -m pytest -q                # full suite (~1 s)
python scripts/inspect_game.py leduc   # infoset count, uniform exploitability
```

## Conventions
- Players are 0 and 1; `CHANCE = -1`, `TERMINAL = -2`.
- Actions are ints, always iterated in `game.legal_actions(state)` order.
  Probability vectors are aligned to that order.
- Kuhn actions: 0 = pass/fold, 1 = bet/call. Leduc: 0 = fold, 1 = call/check, 2 = raise
  (same ids as OpenSpiel).
- States are frozen dataclasses (hashable). Never mutate a state.
- Payoffs are net chips; `returns(s)[0] + returns(s)[1] == 0`.
- Exploitability = NashConv / 2 (same definition as OpenSpiel).

## Editing rules
- Algorithms depend only on the `Game` interface and `TabularPolicy`; never on
  `KuhnState`/`LeducState` internals.
- Any change to a game's rules or to `infoset_key` must keep
  `tests/test_openspiel_crosscheck.py` passing.
- Add a test with every new algorithm: it must drive Kuhn exploitability toward 0
  and recover the game value −1/18.
- Small steps: change → `python -m pytest -q` → commit.

## Dangerous areas
- `eval/best_response.py`: a silent bug here invalidates every plot. Don't
  edit it without rerunning the Kuhn closed-form and OpenSpiel tests.
- `infoset_key`: if two histories share a key but differ in legal actions,
  CFR breaks silently. `enumerate_infosets` asserts against this.
- Average strategy vs current strategy: **exploitability must be measured on the
  average policy** for vanilla CFR/MCCFR (the current iterate need not converge).
- Reach-probability weighting: regrets use the OPPONENT's (and chance's) reach;
  the average strategy uses the acting player's OWN reach.

## Debugging playbook
1. Exploitability stuck or rising → test on Kuhn first; compare the average
   policy at `K:b` (should always call) and `J:b` (should always fold).
2. Kuhn value ≠ −1/18 at convergence → regret sign or the reach used for
   counterfactual values is wrong.
3. Leduc disagrees with OpenSpiel but Kuhn is fine → check round transitions and
   raise sizes (2 then 4) in `games/leduc.py`.
4. Use `best_response(game, policy, i)` to see which deterministic deviation
   exploits a strategy, which tells you where to look.

## Recent lessons
- 2026-10-26: OpenSpiel's Leduc only allows FOLD when facing a raise, and player 0
  starts both rounds. Matching this gives uniform-policy exploitability
  2.373611111111111 (Kuhn: 0.4583333333333333). Both are pinned in tests.
- 2026-10-26: Leduc infosets are keyed by rank (suit isomorphism) → 288 infosets.
  Exploitability still matches OpenSpiel exactly for random policies.
- 2026-10-26: Tests that need OpenSpiel live in their own file. A module-level
  `importorskip` would otherwise silently skip unrelated tests.

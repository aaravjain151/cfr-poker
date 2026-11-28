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
tree.py                     compile_tree(game): flat index arrays built ONLY via the Game interface
TabularPolicy (policy.py)   infoset_key -> prob vector over legal actions
eval/best_response.py       expected_values, best_response, exploitability
eval/headtohead.py          exact chips/hand between two policies (seat-averaged)
algorithms/base.py          Solver: regret_sum, strategy_sum, nodes_touched, average_policy()
algorithms/*                CFR, CFR+, DCFR, MCCFR (ES, OS), Q-learning, fixed baselines
```
Data flow for an experiment: `load_game(name)` → solver runs T iterations →
`solver.average_policy()` → `exploitability(game, policy)` logged every k iterations.

## Folder structure
```
src/cfrpoker/games/       game engines (skills.md inside)
src/cfrpoker/eval/        exact evaluation (skills.md inside)
src/cfrpoker/algorithms/  CFR family + baselines (skills.md inside)
src/cfrpoker/policy.py    TabularPolicy, enumerate_infosets
src/cfrpoker/tree.py      compiled game tree (what solvers walk)
scripts/                  CLI entry points (inspect_game.py)
experiments/              run_convergence.py, run_strategy_trace.py, run_headtohead.py,
                          style.py (shared palette), results/ (CSV/JSON, git-ignored)
poster/                   template.html, figures.py, build.py, render.py -> out/ (12-tile PDF)
demo/                     template.html + build.py -> index.html (live companion page)
tests/                    pytest suite; must stay green (131 tests, ~30 s)
```
Planned: `report/` (AAAI LaTeX).

## Commands
```bash
pip install -e ".[dev]"            # numpy, pytest, open_spiel
python -m pytest -q                # full suite (~30 s)
python scripts/inspect_game.py leduc   # infoset count, uniform exploitability
python experiments/run_convergence.py --game leduc --budget 5e7 --tag full --solvers cfr cfr_plus dcfr
python experiments/run_convergence.py --game leduc --budget 5e7 --tag sampled --solvers mccfr_es mccfr_os qlearning
python experiments/run_strategy_trace.py   # Kuhn "learns to bluff" data
python experiments/run_headtohead.py --game leduc
python poster/build.py && python poster/render.py     # poster/out/poster_tiles.pdf
python demo/build.py                                  # demo/index.html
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
- Compute is compared in **nodes touched** (every chance, decision and terminal node a
  solver visits). One alternating full-traversal iteration on Leduc = 2 × 9,457 nodes.
- Head-to-head numbers are always averaged over both seats.
- One color per solver everywhere (experiments/style.py): poster, demo and report share it.

## Editing rules
- Algorithms depend only on the `Game` interface and `TabularPolicy`; never on
  `KuhnState`/`LeducState` internals.
- Any change to a game's rules or to `infoset_key` must keep
  `tests/test_openspiel_crosscheck.py` passing.
- Add a test with every new algorithm: it must drive Kuhn exploitability toward 0
  and recover the game value −1/18.
- Small steps: change → `python -m pytest -q` → commit.
- Commits are authored by Aarav Jain only: never add AI co-author or session
  trailers; commit messages describe the change only.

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
- 2026-11-27: Solvers walk `tree.py`'s compiled tree (no state objects, no infoset
  strings during training): Leduc CFR iteration ~8 ms vs OpenSpiel Python ~96 ms.
- 2026-11-27: CFR, CFR+, DCFR match OpenSpiel to ≤1.5e-13 exploitability and 1e-9
  per-infoset policy on Kuhn and Leduc. Suit-merged Leduc (288 infosets) gives the SAME
  iterates as OpenSpiel's 936 for deterministic solvers, but sampling solvers learn
  ~2× faster per iteration, so cross-check MCCFR learning curves on Kuhn only.
- 2026-11-27: Simultaneous-update CFR is ~8× worse than alternating at equal iterations
  (Kuhn, 1000 its: 7.3e-3 vs 9.4e-4). Always state the update scheme on plots.
- 2026-11-27: Exploitability eval costs ~15–20 Leduc CFR iterations; log on a
  geometric schedule and exclude eval time from the training clock.
- 2026-11-27: Self-play Q-learning plateaus (Kuhn avg ~0.13, Leduc ~0.62 after 1e6
  hands) and its greedy policy keeps cycling. That's the expected result, not a bug.
- 2026-11-27: matplotlib: call `style.apply()` BEFORE `plt.subplots()`, otherwise
  axes created first fall back to DejaVu Sans.

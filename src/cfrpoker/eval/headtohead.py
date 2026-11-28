"""Head-to-head evaluation of two tabular policies.

All numbers are chips per hand won by policy ``a`` against policy ``b``,
averaged over BOTH seats (a as player 0 vs b as player 1, and a as player 1
vs b as player 0). Seat averaging matters: Kuhn and Leduc are not symmetric
(the game value for player 0 is -1/18 in Kuhn), so a single-seat number mixes
skill with positional advantage. With seat averaging, a policy against itself
scores exactly 0 and ``exact_matchup(a, b) == -exact_matchup(b, a)``.

* ``exact_matchup``: exact expectation by a full walk of the compiled tree.
* ``simulate_matchup``: Monte Carlo estimate (sanity check), alternating seats.
* ``matchup_matrix``: exact row-vs-column matrix for a dict of policies.
"""

from __future__ import annotations

from bisect import bisect_right
from itertools import accumulate

import numpy as np

from ..games.base import CHANCE, TERMINAL, Game
from ..policy import TabularPolicy
from ..tree import GameTree, compile_tree


def _seat_tables(tree: GameTree, p0: TabularPolicy, p1: TabularPolicy) -> list[np.ndarray]:
    """Per-infoset prob vectors: p0's at player-0 infosets, p1's at player-1 ones."""
    tables = []
    for key, player, actions in zip(tree.infoset_keys, tree.infoset_player, tree.infoset_actions):
        probs = np.asarray((p0 if player == 0 else p1).probs[key], dtype=float)
        if probs.shape != (len(actions),):
            raise ValueError(f"policy at {key!r} has shape {probs.shape}, expected ({len(actions)},)")
        tables.append(probs)
    return tables


def _seat_value(tree: GameTree, tables: list[np.ndarray]) -> float:
    """Player-0 expected payoff when infoset i plays ``tables[i]``."""
    player, children, utility = tree.player, tree.children, tree.utility
    chance_probs, infoset = tree.chance_probs, tree.infoset

    def v(n: int) -> float:
        p = player[n]
        if p == TERMINAL:
            return utility[n]
        if p == CHANCE:
            return sum(pr * v(c) for pr, c in zip(chance_probs[n], children[n]))
        return sum(pr * v(c) for pr, c in zip(tables[infoset[n]], children[n]) if pr > 0)

    return float(v(0))


def seat_values(game: Game, a: TabularPolicy, b: TabularPolicy) -> tuple[float, float]:
    """(a's chips/hand as player 0 vs b, a's chips/hand as player 1 vs b)."""
    tree = compile_tree(game)
    as_p0 = _seat_value(tree, _seat_tables(tree, a, b))
    as_p1 = -_seat_value(tree, _seat_tables(tree, b, a))
    return as_p0, as_p1


def exact_matchup(game: Game, a: TabularPolicy, b: TabularPolicy) -> float:
    """Exact expected chips/hand for ``a`` against ``b``, averaged over seats."""
    as_p0, as_p1 = seat_values(game, a, b)
    return 0.5 * (as_p0 + as_p1)


def simulate_matchup(game: Game, a: TabularPolicy, b: TabularPolicy, hands: int,
                     rng: np.random.Generator | int | None = None) -> tuple[float, float]:
    """Monte Carlo estimate of ``exact_matchup``: ``hands`` sampled hands, with
    ``a`` in seat 0 on even hands and seat 1 on odd hands.

    Returns (mean chips/hand for ``a``, 95% CI half-width = 1.96 * s / sqrt(n)).
    Seat alternation is a stratified design, so the half-width (computed from
    the pooled sample std) is slightly conservative.
    """
    if hands < 2:
        raise ValueError("need at least 2 hands")
    rng = np.random.default_rng(rng)
    tree = compile_tree(game)
    seats = (_seat_tables(tree, a, b), _seat_tables(tree, b, a))
    cum_seats = [[np.cumsum(t).tolist() for t in tables] for tables in seats]
    chance_cum = [list(accumulate(p)) if p else [] for p in tree.chance_probs]
    player, children, utility, infoset = tree.player, tree.children, tree.utility, tree.infoset

    depth = _max_depth(tree)
    uniforms = rng.random((hands, depth)).tolist()
    payoffs = np.empty(hands)
    for h, row in enumerate(uniforms):
        seat = h % 2  # a sits in seat 0 on even hands
        cums = cum_seats[seat]
        n, k = 0, 0
        while player[n] != TERMINAL:
            cum = chance_cum[n] if player[n] == CHANCE else cums[infoset[n]]
            j = bisect_right(cum, row[k])
            k += 1
            kids = children[n]
            n = kids[j if j < len(kids) else len(kids) - 1]
        u0 = utility[n]
        payoffs[h] = u0 if seat == 0 else -u0
    mean = float(payoffs.mean())
    half = 1.96 * float(payoffs.std(ddof=1)) / np.sqrt(hands)
    return mean, half


def _max_depth(tree: GameTree) -> int:
    best, stack = 0, [(0, 1)]
    while stack:
        n, d = stack.pop()
        best = max(best, d)
        stack.extend((c, d + 1) for c in tree.children[n])
    return best


def matchup_matrix(game: Game, policies: dict[str, TabularPolicy]) -> tuple[list[str], np.ndarray]:
    """M[i, j] = exact chips/hand of policy i (row) vs policy j (column),
    seat-averaged. Antisymmetric with a zero diagonal."""
    names = list(policies)
    k = len(names)
    m = np.zeros((k, k))
    for i in range(k):
        for j in range(i + 1, k):
            m[i, j] = exact_matchup(game, policies[names[i]], policies[names[j]])
            m[j, i] = -m[i, j]
    return names, m


__all__ = ["exact_matchup", "seat_values", "simulate_matchup", "matchup_matrix"]

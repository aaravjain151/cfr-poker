"""Exact evaluation of tabular strategy profiles.

* ``expected_values``: payoff of each player when both follow ``policy``.
* ``best_response``: the opponent's best counter-strategy to a fixed policy.
* ``exploitability``: average best-response gain; 0 exactly at a Nash
  equilibrium. Matches OpenSpiel's ``exploitability`` (= NashConv / 2).

How the best response is computed
---------------------------------
The best responder (BR) cannot see hidden cards, so it must pick ONE action
per information set I, maximizing

    sum_{h in I} pi_{-br}(h) * v(h . a)

where pi_{-br}(h) is the probability that chance and the opponent reach h
(the "counterfactual reach"), and v is the BR player's value below h,
assuming BR also plays its best response further down the tree.

1. A forward pass records, for every BR infoset, each history in it with its
   counterfactual reach.
2. ``_value(h)`` is computed recursively with memoization. At a BR node it
   follows ``_best_action(I(h))``, which itself recurses into children, so
   decisions are resolved bottom-up. Perfect recall guarantees this
   recursion terminates and is consistent.
"""

from __future__ import annotations

import sys
from collections import defaultdict

import numpy as np

from ..games.base import CHANCE, TERMINAL, Game
from ..policy import TabularPolicy

sys.setrecursionlimit(10_000)


def expected_values(game: Game, policy: TabularPolicy) -> tuple[float, float]:
    """(value for player 0, value for player 1) when both play ``policy``."""

    def walk(s) -> float:  # player-0 value
        p = game.current_player(s)
        if p == TERMINAL:
            return game.returns(s)[0]
        if p == CHANCE:
            return sum(prob * walk(game.apply(s, o)) for o, prob in game.chance_outcomes(s))
        probs = policy.action_probs(s)
        return sum(pr * walk(game.apply(s, a))
                   for a, pr in zip(game.legal_actions(s), probs) if pr > 0)

    v0 = walk(game.initial_state())
    return v0, -v0


class _BestResponse:
    def __init__(self, game: Game, policy: TabularPolicy, br_player: int):
        self.game, self.policy, self.br = game, policy, br_player
        self.groups: dict[str, list[tuple[object, float]]] = defaultdict(list)
        self._values: dict[object, float] = {}
        self.actions: dict[str, int] = {}
        self._collect(game.initial_state(), 1.0)

    def _collect(self, s, reach: float) -> None:
        g = self.game
        p = g.current_player(s)
        if p == TERMINAL:
            return
        if p == CHANCE:
            for o, prob in g.chance_outcomes(s):
                self._collect(g.apply(s, o), reach * prob)
        elif p == self.br:
            self.groups[g.infoset_key(s)].append((s, reach))
            for a in g.legal_actions(s):
                self._collect(g.apply(s, a), reach)  # BR's own prob excluded
        else:
            for a, pr in zip(g.legal_actions(s), self.policy.action_probs(s)):
                if pr > 0:
                    self._collect(g.apply(s, a), reach * pr)

    def _best_action(self, key: str) -> int:
        if key not in self.actions:
            histories = self.groups[key]
            legal = self.game.legal_actions(histories[0][0])
            scores = [sum(r * self._value(self.game.apply(h, a)) for h, r in histories)
                      for a in legal]
            self.actions[key] = legal[int(np.argmax(scores))]
        return self.actions[key]

    def _value(self, s) -> float:
        if s in self._values:
            return self._values[s]
        g = self.game
        p = g.current_player(s)
        if p == TERMINAL:
            v = g.returns(s)[self.br]
        elif p == CHANCE:
            v = sum(prob * self._value(g.apply(s, o)) for o, prob in g.chance_outcomes(s))
        elif p == self.br:
            v = self._value(g.apply(s, self._best_action(g.infoset_key(s))))
        else:
            v = sum(pr * self._value(g.apply(s, a))
                    for a, pr in zip(g.legal_actions(s), self.policy.action_probs(s)) if pr > 0)
        self._values[s] = v
        return v

    def value(self) -> float:
        return self._value(self.game.initial_state())


def best_response(game: Game, policy: TabularPolicy, br_player: int) -> tuple[float, dict[str, int]]:
    """Best-response value for ``br_player`` against ``policy``, and the
    deterministic BR action chosen at each of its reachable infosets."""
    br = _BestResponse(game, policy, br_player)
    v = br.value()
    return v, dict(br.actions)


def nash_conv(game: Game, policy: TabularPolicy) -> float:
    """Sum over players of (best-response value - current value)."""
    values = expected_values(game, policy)
    return sum(best_response(game, policy, i)[0] - values[i] for i in range(2))


def exploitability(game: Game, policy: TabularPolicy) -> float:
    """NashConv / 2: average chips per hand a best responder gains."""
    return nash_conv(game, policy) / 2.0

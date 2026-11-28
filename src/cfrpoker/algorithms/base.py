"""Shared base class for every solver in the project.

A solver owns two tables, one row per information set (aligned with that
infoset's legal actions):

    regret_sum[I]     cumulative counterfactual regret  R^T(I, a)
    strategy_sum[I]   reach-weighted sum of strategies  (for the average policy)

Subclasses implement ``_iterate(t)`` (t = 1, 2, ...) and must add one to
``self.nodes_touched`` for every tree node they visit, so solvers can be
compared at equal compute. Everything else (regret matching, average and
current policies, the run loop) lives here.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from ..games.base import Game
from ..policy import TabularPolicy
from ..tree import GameTree, compile_tree


def regret_matching(regrets: np.ndarray) -> np.ndarray:
    """sigma(a) = R+(a) / sum_b R+(b); uniform when no action has positive regret."""
    positive = np.maximum(regrets, 0.0)
    total = positive.sum()
    if total > 0:
        return positive / total
    return np.full(len(regrets), 1.0 / len(regrets))


class Solver(ABC):
    """Base class: subclasses implement ``_iterate``."""

    name: str = "solver"

    def __init__(self, game: Game, seed: int = 0):
        self.game = game
        self.tree: GameTree = compile_tree(game)
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.regret_sum = [np.zeros(len(a)) for a in self.tree.infoset_actions]
        self.strategy_sum = [np.zeros(len(a)) for a in self.tree.infoset_actions]
        self.iterations = 0
        self.nodes_touched = 0

    # ---- to implement -------------------------------------------------------
    @abstractmethod
    def _iterate(self, t: int) -> None:
        """Run iteration ``t`` (1-indexed), updating regret_sum / strategy_sum."""

    # ---- shared machinery ---------------------------------------------------
    def iterate(self) -> None:
        self.iterations += 1
        self._iterate(self.iterations)

    def run(self, iterations: int) -> "Solver":
        for _ in range(iterations):
            self.iterate()
        return self

    def current_strategy(self, infoset: int) -> np.ndarray:
        return regret_matching(self.regret_sum[infoset])

    def average_strategy(self, infoset: int) -> np.ndarray:
        s = self.strategy_sum[infoset]
        total = s.sum()
        if total > 0:
            return s / total
        return np.full(len(s), 1.0 / len(s))

    def _policy(self, fn) -> TabularPolicy:
        pol = TabularPolicy(self.game)
        for i, key in enumerate(self.tree.infoset_keys):
            pol.probs[key] = fn(i)
        return pol

    def average_policy(self) -> TabularPolicy:
        """The policy whose exploitability converges to 0 (what we evaluate)."""
        return self._policy(self.average_strategy)

    def current_policy(self) -> TabularPolicy:
        return self._policy(self.current_strategy)

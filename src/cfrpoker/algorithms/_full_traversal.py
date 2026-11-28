"""Shared full-tree traversal for the deterministic CFR family (CFR, CFR+, DCFR).

All three algorithms do the SAME tree walk each iteration; they only differ in
how the per-iteration quantities it produces are folded into the cumulative
tables. This module does the walk; each solver file states its update rule.

Notation (Zinkevich et al. 2008)
--------------------------------
    sigma^t        current strategy profile on iteration t (regret matching)
    pi_i(h)        probability that player i's own actions lead to history h
    pi_-i(h)       probability that chance AND the opponent lead to h
                   (the "counterfactual reach")
    u_i(h)         expected utility of player i below h when everyone plays sigma^t
    I(h)           information set containing h

One walk computes, for every infoset I of each updated player i,

    instantaneous counterfactual regret
        r^t(I, a) = sum_{h in I} pi_-i(h) * ( u_i(h.a) - u_i(h) )            (1)

    own-reach-weighted strategy (the average-strategy contribution)
        s^t(I, a) = sum_{h in I} pi_i(h) * sigma^t(I, a)                       (2)

The solver then applies its own rule, e.g. vanilla CFR:
        R^t(I, a) = R^{t-1}(I, a) + r^t(I, a)
        S^t(I, a) = S^{t-1}(I, a) + s^t(I, a)
and the next strategy is regret matching on R^t:
        sigma^{t+1}(I, a) = R^t_+(I, a) / sum_b R^t_+(I, b)   (uniform if all <= 0)

Update schemes
--------------
* simultaneous: one walk with sigma^t updates both players.
* alternating (OpenSpiel's default, and CFR+'s): walk for player 0, apply its
  update, recompute player 0's strategy, then walk for player 1. Player 1's walk
  therefore already sees player 0's NEW strategy sigma_0^{t+1}.

The game is zero-sum, so the walk only carries player 0's value v = u_0(h);
player 1's value is -v.
"""

from __future__ import annotations

from abc import abstractmethod

import numpy as np

from ..games.base import CHANCE, TERMINAL, Game
from ..tree import GameTree
from .base import Solver, regret_matching


def traverse(tree: GameTree, sigma: list[list[float]], update: tuple[bool, bool],
             inst_regret: list[list[float]], reach_strategy: list[list[float]]) -> tuple[float, int]:
    """Walk the whole tree once under the frozen profile ``sigma``.

    For each player i with ``update[i]`` True, adds equation (1) into
    ``inst_regret`` and equation (2) into ``reach_strategy`` (both indexed by
    infoset, aligned with legal actions, assumed zero-initialized by the caller).

    Returns (player-0 value of the root, number of nodes visited).
    Subtrees that NEITHER player can reach (pi_0 = pi_1 = 0) are skipped, exactly
    like OpenSpiel: every quantity they would contribute is multiplied by 0.
    """
    player, infoset, children = tree.player, tree.infoset, tree.children
    chance_probs, utility = tree.chance_probs, tree.utility
    upd0, upd1 = update
    count = 0

    def walk(n: int, pi0: float, pi1: float, pc: float) -> float:
        nonlocal count
        count += 1
        p = player[n]
        if p == TERMINAL:
            return utility[n]
        if p == CHANCE:
            v = 0.0
            for c, q in zip(children[n], chance_probs[n]):
                v += q * walk(c, pi0, pi1, pc * q)
            return v
        if pi0 == 0.0 and pi1 == 0.0:      # unreachable for both players: prune
            return 0.0

        i = infoset[n]
        s = sigma[i]
        kids = children[n]
        # Recurse, extending the acting player's own reach by sigma(I, a).
        if p == 0:
            child_v = [walk(c, pi0 * s[k], pi1, pc) for k, c in enumerate(kids)]
        else:
            child_v = [walk(c, pi0, pi1 * s[k], pc) for k, c in enumerate(kids)]
        v = 0.0                             # u_0(h) = sum_a sigma(I, a) u_0(h.a)
        for k in range(len(kids)):
            v += s[k] * child_v[k]

        if p == 0 and upd0:
            cf, own = pc * pi1, pi0         # pi_-0(h) = chance * opponent reach
            r, ss = inst_regret[i], reach_strategy[i]
            for k in range(len(kids)):
                r[k] += cf * (child_v[k] - v)              # eq. (1)
                ss[k] += own * s[k]                        # eq. (2)
        elif p == 1 and upd1:
            cf, own = pc * pi0, pi1         # pi_-1(h) = chance * opponent reach
            r, ss = inst_regret[i], reach_strategy[i]
            for k in range(len(kids)):
                # player 1's utility is -u_0, so u_1(h.a) - u_1(h) = -(u_0(h.a) - u_0(h))
                r[k] += cf * ((-child_v[k]) - (-v))        # eq. (1)
                ss[k] += own * s[k]                        # eq. (2)
        return v

    root_value = walk(0, 1.0, 1.0, 1.0)
    return root_value, count


class FullTraversalSolver(Solver):
    """Base for deterministic full-traversal CFR variants.

    Subclasses implement ``_accumulate(player, t, inst_regret, reach_strategy)``,
    which folds one walk's equations (1)-(2) into ``self.regret_sum`` and
    ``self.strategy_sum`` for ``player``'s infosets only.
    """

    def __init__(self, game: Game, seed: int = 0, alternating: bool = True):
        super().__init__(game, seed)
        self.alternating = alternating
        tree = self.tree
        self.player_infosets = [
            [i for i in range(tree.num_infosets) if tree.infoset_player[i] == p] for p in (0, 1)
        ]
        # Cached current strategy sigma^t as plain Python lists (fast to index).
        self._sigma = [self.current_strategy(i).tolist() for i in range(tree.num_infosets)]

    # ---- the per-solver update rule ----------------------------------------
    @abstractmethod
    def _accumulate(self, player: int, t: int,
                    inst_regret: list[list[float]], reach_strategy: list[list[float]]) -> None:
        """Fold r^t and s^t into regret_sum / strategy_sum for ``player``."""

    # ---- iteration ------------------------------------------------------------
    def _walk(self, update: tuple[bool, bool]):
        n = self.tree.num_infosets
        acts = self.tree.infoset_actions
        inst_regret = [[0.0] * len(acts[i]) for i in range(n)]
        reach_strategy = [[0.0] * len(acts[i]) for i in range(n)]
        _, count = traverse(self.tree, self._sigma, update, inst_regret, reach_strategy)
        self.nodes_touched += count
        return inst_regret, reach_strategy

    def _refresh_sigma(self, player: int) -> None:
        """sigma^{t+1} = regret matching on the (just updated) cumulative regrets."""
        for i in self.player_infosets[player]:
            self._sigma[i] = regret_matching(self.regret_sum[i]).tolist()

    def _iterate(self, t: int) -> None:
        if self.alternating:
            for p in (0, 1):
                r, s = self._walk((p == 0, p == 1))
                self._accumulate(p, t, r, s)
                self._refresh_sigma(p)
        else:
            r, s = self._walk((True, True))
            for p in (0, 1):
                self._accumulate(p, t, r, s)
            for p in (0, 1):
                self._refresh_sigma(p)

    @staticmethod
    def _arr(x: list[float]) -> np.ndarray:
        return np.asarray(x, dtype=float)

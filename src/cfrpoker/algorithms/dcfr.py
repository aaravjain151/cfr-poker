"""Discounted CFR, DCFR_{alpha, beta, gamma} (Brown & Sandholm, AAAI 2019).

Same tree walk as vanilla CFR (``_full_traversal``), with alternating updates.
Early iterations are played against poor strategies, so DCFR discounts them.
After adding iteration t's regret r^t, the cumulative regrets are rescaled

    R^t(I, a) = R^{t-1}(I, a) + r^t(I, a)
    R^t(I, a) *= t^alpha / (t^alpha + 1)   if R^t(I, a) > 0
    R^t(I, a) *= t^beta  / (t^beta  + 1)   otherwise

and the average-strategy sum is rescaled after adding iteration t's strategy

    S^t(I, a) = ( S^{t-1}(I, a) + s^t(I, a) ) * ( t / (t + 1) )^gamma.

Unrolling the second line, iteration t's strategy ends up with weight
prod_{k=t..T} (k/(k+1))^gamma = (t / (T+1))^gamma, i.e. proportional to t^gamma.
OpenSpiel's ``discounted_cfr.DCFRSolver`` adds t^gamma * s^t instead; after
normalizing S per infoset the two are identical (ours never overflows).

Defaults alpha = 1.5, beta = 0, gamma = 2 are the paper's recommended setting:
positive regrets are only mildly discounted, negative regrets are halved every
iteration (so a bad action recovers quickly), and the average strategy is
weighted quadratically towards recent iterations. (alpha, beta, gamma) =
(1, 1, 1) is Linear CFR; (inf, -inf, 2) is close to CFR+ with quadratic averaging.
"""

from __future__ import annotations

import numpy as np

from ..games.base import Game
from ._full_traversal import FullTraversalSolver


class DCFRSolver(FullTraversalSolver):
    name = "dcfr"

    def __init__(self, game: Game, seed: int = 0,
                 alpha: float = 1.5, beta: float = 0.0, gamma: float = 2.0):
        super().__init__(game, seed, alternating=True)
        self.alpha, self.beta, self.gamma = alpha, beta, gamma

    def _accumulate(self, player, t, inst_regret, reach_strategy):
        pos = t ** self.alpha / (t ** self.alpha + 1.0)   # factor for positive regrets
        neg = t ** self.beta / (t ** self.beta + 1.0)     # factor for non-positive regrets
        avg = (t / (t + 1.0)) ** self.gamma               # factor for the strategy sum
        for i in self.player_infosets[player]:
            R = self.regret_sum[i] + self._arr(inst_regret[i])
            self.regret_sum[i] = np.where(R > 0, R * pos, R * neg)
            self.strategy_sum[i] = (self.strategy_sum[i] + self._arr(reach_strategy[i])) * avg

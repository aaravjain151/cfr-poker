"""Vanilla counterfactual regret minimization (Zinkevich et al., NIPS 2007/2008).

Each iteration t walks the full game tree under the current profile sigma^t and,
for every information set I of the updated player i, computes (see
``_full_traversal`` for the walk)

    r^t(I, a) = sum_{h in I} pi_-i(h) * ( u_i(h.a) - u_i(h) )     counterfactual regret
    s^t(I, a) = sum_{h in I} pi_i(h)  * sigma^t(I, a)             own-reach strategy

and accumulates them without any weighting:

    R^T(I, a) = sum_{t<=T} r^t(I, a)
    S^T(I, a) = sum_{t<=T} s^t(I, a)

The next strategy is regret matching on R^T,
    sigma^{T+1}(I, a) = max(R^T(I, a), 0) / sum_b max(R^T(I, b), 0)
(uniform if no action has positive regret), and the AVERAGE strategy
    sigma_bar^T(I, a) = S^T(I, a) / sum_b S^T(I, b)
is the one whose exploitability is O(1/sqrt(T)) and converges to a Nash
equilibrium in two-player zero-sum games.

``alternating=True`` (default, as in OpenSpiel's CFRSolver) updates player 0,
then player 1 using player 0's new strategy. ``alternating=False`` is the
simultaneous update of the original paper.
"""

from __future__ import annotations

from ..games.base import Game
from ._full_traversal import FullTraversalSolver


class CFRSolver(FullTraversalSolver):
    name = "cfr"

    def __init__(self, game: Game, seed: int = 0, alternating: bool = True):
        super().__init__(game, seed, alternating=alternating)

    def _accumulate(self, player, t, inst_regret, reach_strategy):
        for i in self.player_infosets[player]:
            self.regret_sum[i] += self._arr(inst_regret[i])      # R^t = R^{t-1} + r^t
            self.strategy_sum[i] += self._arr(reach_strategy[i])  # S^t = S^{t-1} + s^t

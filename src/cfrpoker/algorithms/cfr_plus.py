"""CFR+ (Tammelin 2014; Tammelin, Burch, Johanson & Bowling, IJCAI 2015).

Same tree walk as vanilla CFR (``_full_traversal``), with three changes:

1. Regret matching+ : cumulative regrets are floored at zero after EVERY update,
       Q^t(I, a) = max( Q^{t-1}(I, a) + r^t(I, a), 0 )
   so an action that becomes good again is picked up immediately instead of
   first having to pay back a large negative regret. The current strategy is
   still sigma^{t+1}(I, a) = Q^t(I, a) / sum_b Q^t(I, b) (uniform if all zero).
   The floor is applied per INFOSET after the whole walk, i.e. to the regret
   summed over all histories in I (as in OpenSpiel), never per history.

2. Alternating updates: player 0 is updated first, then player 1 is updated
   against player 0's new strategy. (CFR+ is not guaranteed to work well with
   simultaneous updates, so there is no flag for it here.)

3. Linear averaging with an optional delay d:
       S^T(I, a) = sum_{t<=T} w_t * s^t(I, a),   w_t = max(t - d, 0)
   (d = 0 gives w_t = t, the OpenSpiel default; Tammelin et al. 2015 use a
   small delay for large games.)

In practice the CURRENT strategy of CFR+ is often nearly as good as the average,
so it is worth plotting ``current_policy()`` as an extra curve.
"""

from __future__ import annotations

import numpy as np

from ..games.base import Game
from ._full_traversal import FullTraversalSolver


class CFRPlusSolver(FullTraversalSolver):
    name = "cfr_plus"

    def __init__(self, game: Game, seed: int = 0, delay: int = 0):
        super().__init__(game, seed, alternating=True)
        self.delay = delay

    def _accumulate(self, player, t, inst_regret, reach_strategy):
        w = max(t - self.delay, 0)                                  # w_t = max(t - d, 0)
        for i in self.player_infosets[player]:
            # Q^t = max(Q^{t-1} + r^t, 0)  (regret matching+)
            self.regret_sum[i] = np.maximum(self.regret_sum[i] + self._arr(inst_regret[i]), 0.0)
            if w:
                self.strategy_sum[i] += w * self._arr(reach_strategy[i])   # S^t += w_t s^t

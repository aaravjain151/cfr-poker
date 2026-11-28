"""Naive independent self-play tabular Q-learning (baseline, NO equilibrium guarantee).

Each player keeps its own Q table indexed by its information sets and treats
everything between two of its own decisions (the opponent's moves, chance) as
part of a stationary environment. That assumption is false in self-play: the
opponent keeps changing, so the "environment" is non-stationary and the
greedy policies typically cycle instead of converging to a Nash equilibrium.
This solver exists to show that contrast against the CFR family.

One ``_iterate`` = one batch of ``episodes_per_iter`` hands, each sampled from
the compiled tree: chance by its probabilities, each player epsilon-greedy
w.r.t. its own Q table (greedy ties broken uniformly at random).

Update rule (gamma = 1, no intermediate rewards)
------------------------------------------------
Let player i's decisions in one hand be (I_1, a_1), ..., (I_K, a_K) and let
r_i be its net chips at the terminal node. Then for k = 1..K, in this order,

    target_k = max_b Q_i(I_{k+1}, b)   if k < K   (i's NEXT decision infoset)
             = r_i                     if k = K
    Q_i(I_k, a_k) <- Q_i(I_k, a_k) + alpha * (target_k - Q_i(I_k, a_k))

Updating in forward order after the hand is identical to online Q-learning,
because Q_i(I_{k+1}, .) is read before (I_{k+1}, a_{k+1}) is itself updated,
and perfect recall makes I_1..I_K distinct.

Schedules (n = hands played before the current batch):
    epsilon_n = max(epsilon_min, epsilon / (1 + epsilon_decay * n))
    alpha_n   = max(alpha_min,   alpha   / (1 + alpha_decay   * n))
Decay 0 (the default) means constant epsilon / alpha.

Policies
--------
* ``current_policy()``: greedy w.r.t. Q (uniform over tied maxima).
* ``average_policy()``: time average of the epsilon-greedy BEHAVIOR policies,
  one snapshot per iteration (taken after the batch's updates), each weighted
  by the acting player's OWN reach probability under that snapshot -- the
  same weighting CFR uses for its average strategy, so the result is
  realization-equivalent to mixing uniformly over the per-iteration snapshots.
  Stored in ``strategy_sum``. ``regret_sum`` is unused.

``nodes_touched`` counts every node (chance, decision, terminal) on the
sampled paths. The per-iteration own-reach pass over infosets is NOT counted
(it is bookkeeping for evaluation, not learning).
"""

from __future__ import annotations

from bisect import bisect_right
from itertools import accumulate

import numpy as np

from ..games.base import CHANCE, TERMINAL, Game
from .base import Solver


class QLearningSolver(Solver):
    name = "qlearning"

    def __init__(
        self,
        game: Game,
        seed: int = 0,
        episodes_per_iter: int = 100,
        epsilon: float = 0.1,
        epsilon_decay: float = 0.0,
        epsilon_min: float = 0.0,
        alpha: float = 0.1,
        alpha_decay: float = 0.0,
        alpha_min: float = 0.0,
    ):
        super().__init__(game, seed)
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon must be in [0, 1]")
        self.episodes_per_iter = int(episodes_per_iter)
        self.epsilon0, self.epsilon_decay, self.epsilon_min = epsilon, epsilon_decay, epsilon_min
        self.alpha0, self.alpha_decay, self.alpha_min = alpha, alpha_decay, alpha_min
        self.episodes = 0  # hands played so far

        t = self.tree
        # Q tables as Python lists: much faster than tiny numpy arrays per step.
        self.q: list[list[float]] = [[0.0] * len(a) for a in t.infoset_actions]
        self._chance_cum = [list(accumulate(p)) if p else [] for p in t.chance_probs]
        self._max_path = self._longest_path()
        self._own_parent = self._own_parents()

    # ---- precomputation -----------------------------------------------------
    def _longest_path(self) -> int:
        t = self.tree
        depth, best, stack = 0, 0, [(0, 1)]
        while stack:
            n, depth = stack.pop()
            best = max(best, depth)
            stack.extend((c, depth + 1) for c in t.children[n])
        return best

    def _own_parents(self) -> list[tuple[int, int]]:
        """For each infoset I: (I', a') = the acting player's previous own
        decision on any path to I, or (-1, -1). Well defined by perfect recall."""
        t = self.tree
        parent: list[tuple[int, int] | None] = [None] * t.num_infosets
        stack = [(0, (-1, -1), (-1, -1))]
        while stack:
            n, last0, last1 = stack.pop()
            p = t.player[n]
            if p == TERMINAL:
                continue
            if p == CHANCE:
                stack.extend((c, last0, last1) for c in t.children[n])
                continue
            i = t.infoset[n]
            prev = last0 if p == 0 else last1
            assert parent[i] is None or parent[i] == prev, "perfect recall violated"
            parent[i] = prev
            for a, c in enumerate(t.children[n]):
                if p == 0:
                    stack.append((c, (i, a), last1))
                else:
                    stack.append((c, last0, (i, a)))
        # Infoset ids are assigned in preorder of first visit, so a parent's id
        # is always smaller than its child's (used by _accumulate_average).
        assert all(pi < i for i, (pi, _) in enumerate(parent))
        return parent  # type: ignore[return-value]

    # ---- schedules and strategies ------------------------------------------
    @property
    def epsilon(self) -> float:
        return max(self.epsilon_min, self.epsilon0 / (1.0 + self.epsilon_decay * self.episodes))

    @property
    def alpha(self) -> float:
        return max(self.alpha_min, self.alpha0 / (1.0 + self.alpha_decay * self.episodes))

    def q_values(self, key: str) -> np.ndarray:
        return np.array(self.q[self.tree.infoset_index(key)])

    def _greedy(self, infoset: int) -> np.ndarray:
        q = np.asarray(self.q[infoset])
        ties = q == q.max()
        return ties / ties.sum()

    def current_strategy(self, infoset: int) -> np.ndarray:
        """Greedy w.r.t. Q, uniform over tied maxima."""
        return self._greedy(infoset)

    def behavior_strategy(self, infoset: int, epsilon: float | None = None) -> np.ndarray:
        eps = self.epsilon if epsilon is None else epsilon
        m = len(self.q[infoset])
        return eps / m + (1.0 - eps) * self._greedy(infoset)

    # ---- training -----------------------------------------------------------
    def _iterate(self, t: int) -> None:
        tree = self.tree
        player, infoset, children, utility = tree.player, tree.infoset, tree.children, tree.utility
        chance_cum, Q = self._chance_cum, self.q
        eps, alpha = self.epsilon, self.alpha
        E, L = self.episodes_per_iter, self._max_path
        uniforms = self.rng.random((E, L)).tolist()  # one uniform per visited node
        touched = 0

        for row in uniforms:
            n, k = 0, 0
            trace0: list[tuple[int, int]] = []
            trace1: list[tuple[int, int]] = []
            while True:
                touched += 1
                p = player[n]
                if p == TERMINAL:
                    break
                x = row[k]
                k += 1
                kids = children[n]
                if p == CHANCE:
                    j = bisect_right(chance_cum[n], x)
                    n = kids[j if j < len(kids) else len(kids) - 1]
                    continue
                I = infoset[n]
                q = Q[I]
                m = len(q)
                if x < eps:  # explore: reuse x as a uniform over actions
                    a = int(x / eps * m)
                else:        # exploit: uniform over greedy ties
                    mx = max(q)
                    ties = [b for b in range(m) if q[b] == mx]
                    a = ties[int((x - eps) / (1.0 - eps) * len(ties))] if len(ties) > 1 else ties[0]
                if a >= m:
                    a = m - 1
                (trace0 if p == 0 else trace1).append((I, a))
                n = kids[a]

            r0 = utility[n]
            for trace, reward in ((trace0, r0), (trace1, -r0)):
                last = len(trace) - 1
                for j, (I, a) in enumerate(trace):
                    target = max(Q[trace[j + 1][0]]) if j < last else reward
                    Q[I][a] += alpha * (target - Q[I][a])

        self.nodes_touched += touched
        self.episodes += E
        self._accumulate_average()

    def _accumulate_average(self) -> None:
        """strategy_sum[I] += pi_own(I) * behavior(I) for the current snapshot."""
        # Pure Python on purpose: ~10x faster than numpy for 2-3 action rows.
        eps = self.epsilon
        n_inf = self.tree.num_infosets
        reach = [1.0] * n_inf
        behavior: list[list[float]] = [None] * n_inf  # type: ignore[list-item]
        for i, (pi, pa) in enumerate(self._own_parent):  # parents come first
            q = self.q[i]
            m = len(q)
            mx = max(q)
            n_ties = sum(1 for v in q if v == mx)
            explore, exploit = eps / m, (1.0 - eps) / n_ties
            b = [explore + exploit if v == mx else explore for v in q]
            behavior[i] = b
            if pi >= 0:
                reach[i] = reach[pi] * behavior[pi][pa]
            r = reach[i]
            row = self.strategy_sum[i]
            for j in range(m):
                row[j] += r * b[j]

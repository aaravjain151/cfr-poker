"""Players for Flop Hold'em head-to-head simulation.

Every player sees only what a real player would: its own seat, the public
betting node (full betting history) and its own cards' features from the deal
batch (hand class, exact flop E[HS]). A player turns those into its own
abstraction when needed, so strategies trained on DIFFERENT abstractions can
play each other.

Interface:
    player.prepare(deals)          once per deal batch (vectorized features)
    player.act(k, seat, node, u)   action at betting node ``node`` for deal k;
                                   u is a uniform in [0, 1) for mixed strategies

Baselines
---------
random        uniform over legal actions
always_call   check / call
always_raise  bet / raise when allowed, else call
rule_based    hand-strength rule with the SAME strength measure as the
              abstraction: preflop equity-vs-random percentile, flop E[HS]
              percentile (both combo/deal-weighted, unconditional).
              strength >= 0.70: raise (call at the cap); >= 0.30: check/call;
              below: check, or fold to a bet.
"""

from __future__ import annotations

import numpy as np

from .abstraction import make_abstraction
from .flop_holdem import CALL, FOLD, RAISE, TREE, FlopHoldem

_ACTIONS = TREE.actions
_ROUND = TREE.round


class Player:
    name = "player"

    def prepare(self, deals: dict) -> None:
        pass

    def act(self, k: int, seat: int, node: int, u: float) -> int:  # pragma: no cover
        raise NotImplementedError


class RandomPlayer(Player):
    name = "random"

    def act(self, k, seat, node, u):
        acts = _ACTIONS[node]
        return acts[min(int(u * len(acts)), len(acts) - 1)]


class AlwaysCall(Player):
    name = "always_call"

    def act(self, k, seat, node, u):
        return CALL


class AlwaysRaise(Player):
    name = "always_raise"

    def act(self, k, seat, node, u):
        return RAISE if RAISE in _ACTIONS[node] else CALL


class RuleBased(Player):
    name = "rule_based"

    def __init__(self, raise_at: float = 0.70, call_at: float = 0.30):
        self.raise_at, self.call_at = raise_at, call_at
        self._abs = make_abstraction(1, 1)   # only the percentile tables are used

    def prepare(self, deals):
        a, c = self._abs, deals["cards"]
        pre = np.stack([a.pre_percentile(c[:, 2 * p], c[:, 2 * p + 1]) for p in (0, 1)], axis=1)
        self._strength = (pre.tolist(), a.flop_percentile(deals["ehs"]).tolist())

    def act(self, k, seat, node, u):
        s = self._strength[_ROUND[node]][k][seat]
        acts = _ACTIONS[node]
        if s >= self.raise_at:
            return RAISE if RAISE in acts else CALL
        if s >= self.call_at or FOLD not in acts:
            return CALL
        return FOLD


class StrategyPlayer(Player):
    """Plays a trained average strategy (``SampledMCCFR.average_array`` output).

    Infosets the solver never averaged (NaN rows) are played uniformly; the
    fraction of such decisions is counted in ``unseen / decisions``.
    """

    def __init__(self, strategy: np.ndarray, k_pre: int, k_flop: int, name: str | None = None):
        self.game = FlopHoldem(k_pre, k_flop)
        assert strategy.shape[0] == self.game.num_infosets
        self.name = name or f"cfr_{k_pre}x{k_flop}"
        self.k_pre, self.k_flop = k_pre, k_flop
        rows = []
        for key in range(strategy.shape[0]):
            r = strategy[key]
            rows.append(None if np.isnan(r[0]) else [float(x) for x in r if not np.isnan(x)])
        self._rows = rows
        self._base = self.game.base
        self.unseen = 0
        self.decisions = 0

    def prepare(self, deals):
        a = self.game.abs
        self._pre = a.class_bucket[deals["cls"]].tolist()
        self._flop = a.flop_bucket(deals["ehs"]).tolist()

    def probs(self, node: int, b_pre: int, b_flop: int = 0):
        key = self.game.infoset_index(node, b_pre, b_flop)
        row = self._rows[key]
        n = len(_ACTIONS[node])
        return row if row is not None else [1.0 / n] * n

    def act(self, k, seat, node, u):
        self.decisions += 1
        if _ROUND[node] == 0:
            key = self._base[node] + self._pre[k][seat]
        else:
            key = self._base[node] + self._pre[k][seat] * self.k_flop + self._flop[k][seat]
        acts = _ACTIONS[node]
        row = self._rows[key]
        if row is None:
            self.unseen += 1
            return acts[min(int(u * len(acts)), len(acts) - 1)]
        c = 0.0
        for a, p in zip(acts, row):
            c += p
            if u < c:
                return a
        return acts[-1]


BASELINES = {"random": RandomPlayer, "always_call": AlwaysCall,
             "always_raise": AlwaysRaise, "rule_based": RuleBased}

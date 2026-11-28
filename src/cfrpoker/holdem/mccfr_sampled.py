"""External-sampling MCCFR for games whose chance is SAMPLED, not enumerated.

``algorithms/mccfr.py`` walks a compiled tree that contains every chance
outcome; that is impossible for Hold'em (~10^14 deals). Here the solver only
needs to be able to *sample* play:

Episode protocol (one sampled episode per traversal)
----------------------------------------------------
    game.new_episode(rng) -> ep
    ep.root()                -> state
    ep.player(s)             -> 0, 1, CHANCE or TERMINAL
    ep.actions(s)            -> legal actions (fixed order)
    ep.next(s, a)            -> child state
    ep.utility(s, i)         -> player i's payoff at a terminal
    ep.infoset(s)            -> hashable information-set key of the actor
    ep.sample_chance(s, u)   -> child state for a uniform draw u in [0, 1)

Flop Hold'em resolves all chance (the deal) inside ``new_episode`` and its
infoset keys are abstraction buckets (``flop_holdem.py``). ``GameSampler``
wraps any exact ``Game`` (Kuhn, Leduc) so the same solver can be checked
against the exact best-response evaluator; chance is then sampled at each
chance node it reaches.

Algorithm (Lanctot et al. 2009), one iteration = one traversal per player i,
each on a fresh episode:
    chance node     sample one outcome
    opponent node   sigma = RM(R[I]); S[I] += w_t * sigma  ("simple" averaging,
                    as in mccfr.py); sample a ~ sigma
    traverser node  explore every action; v = sum_a sigma(a) v(a);
                    R[I, a] += v(a) - v
With external sampling q(z) = pi_-i(z), so the importance weights cancel.
Sampling the deal once per episode (instead of at every chance node) is still
unbiased: the cards do not depend on the actions, so every explored branch
sees an exact sample of the true chance distribution.

Options: ``rm_plus=True`` floors regrets at 0 after each update
(regret-matching+); ``linear=True`` uses averaging weight w_t = t instead
of 1. Defaults are plain RM and simple averaging, identical to mccfr.py.

Tables are a dict key -> [R, S] (lists of floats), created on first visit.
``nodes_touched`` counts every node visited, as in the rest of the project.
"""

from __future__ import annotations

import sys

import numpy as np

from ..games.base import CHANCE, TERMINAL, Game
from ..policy import TabularPolicy

sys.setrecursionlimit(10_000)
_BLOCK = 1 << 14


class SampledMCCFR:
    name = "mccfr_sampled"

    def __init__(self, game, seed: int = 0, rm_plus: bool = False, linear: bool = False):
        self.game = game
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.rm_plus, self.linear = rm_plus, linear
        self.table: dict = {}
        self.iterations = 0
        self.nodes_touched = 0
        self._buf: list[float] = []

    # ---- training -------------------------------------------------------------
    def _uniforms(self, k: int = 256) -> None:
        if len(self._buf) < k:
            self._buf.extend(self.rng.random(_BLOCK).tolist())

    def iterate(self) -> None:
        self.iterations += 1
        w = float(self.iterations) if self.linear else 1.0
        for i in (0, 1):
            ep = self.game.new_episode(self.rng)
            self._uniforms()
            self._traverse_root(ep, i, w)

    def run(self, iterations: int) -> "SampledMCCFR":
        for _ in range(iterations):
            self.iterate()
        return self

    def _traverse_root(self, ep, i: int, w: float) -> float:
        player, actions, nxt = ep.player, ep.actions, ep.next
        utility, infoset, chance = ep.utility, ep.infoset, ep.sample_chance
        table, pop, rm_plus = self.table, self._buf.pop, self.rm_plus
        count = 0

        def walk(s) -> float:
            nonlocal count
            count += 1
            p = player(s)
            if p == TERMINAL:
                return utility(s, i)
            if p == CHANCE:
                return walk(chance(s, pop()))
            acts = actions(s)
            key = infoset(s)
            entry = table.get(key)
            if entry is None:
                entry = table[key] = ([0.0] * len(acts), [0.0] * len(acts))
            R = entry[0]
            pos = [x if x > 0.0 else 0.0 for x in R]
            tot = sum(pos)
            sigma = [x / tot for x in pos] if tot > 0.0 else [1.0 / len(acts)] * len(acts)
            if p != i:
                S = entry[1]
                for a, x in enumerate(sigma):
                    S[a] += w * x
                r, k, c, last = pop(), 0, sigma[0], len(acts) - 1
                while r >= c and k < last:
                    k += 1
                    c += sigma[k]
                return walk(nxt(s, acts[k]))
            vals = [walk(nxt(s, a)) for a in acts]
            v = 0.0
            for x, val in zip(sigma, vals):
                v += x * val
            for a, val in enumerate(vals):
                R[a] += val - v
            if rm_plus:
                for a in range(len(R)):
                    if R[a] < 0.0:
                        R[a] = 0.0
            return v

        v = walk(ep.root())
        self.nodes_touched += count
        return v

    # ---- strategies -----------------------------------------------------------
    def average_strategy(self, key, n_actions: int) -> np.ndarray:
        entry = self.table.get(key)
        if entry is not None:
            tot = sum(entry[1])
            if tot > 0.0:
                return np.array(entry[1]) / tot
        return np.full(n_actions, 1.0 / n_actions)

    def current_strategy(self, key, n_actions: int) -> np.ndarray:
        entry = self.table.get(key)
        if entry is not None:
            pos = np.maximum(entry[0], 0.0)
            if pos.sum() > 0.0:
                return pos / pos.sum()
        return np.full(n_actions, 1.0 / n_actions)

    def average_array(self, num_infosets: int, max_actions: int = 3) -> np.ndarray:
        """(num_infosets, max_actions) float32 average strategy, NaN if never averaged.

        Rows are aligned with the legal actions of the infoset (first len(acts)
        columns); for integer-keyed games only.
        """
        out = np.full((num_infosets, max_actions), np.nan, dtype=np.float32)
        for key, (_, S) in self.table.items():
            tot = sum(S)
            if tot > 0.0:
                out[key, :len(S)] = np.array(S) / tot
        return out

    def visit_weights(self, num_infosets: int) -> np.ndarray:
        """Total averaging weight sum_a S[I, a] per infoset (reach-proportional)."""
        out = np.zeros(num_infosets)
        for key, (_, S) in self.table.items():
            out[key] = sum(S)
        return out


# ---------------------------------------------------------------------------
# Exact games through the episode protocol
# ---------------------------------------------------------------------------
class GameSampler:
    """Wrap an exact ``Game`` so ``SampledMCCFR`` can train on it."""

    def __init__(self, game: Game):
        self.exact = game
        self.name = f"sampled_{game.name}"

    def new_episode(self, rng) -> "_GameEpisode":
        return _GameEpisode(self.exact)


class _GameEpisode:
    __slots__ = ("g",)

    def __init__(self, g: Game):
        self.g = g

    def root(self):
        return self.g.initial_state()

    def player(self, s):
        return self.g.current_player(s)

    def actions(self, s):
        return self.g.legal_actions(s)

    def next(self, s, a):
        return self.g.apply(s, a)

    def utility(self, s, i):
        return self.g.returns(s)[i]

    def infoset(self, s):
        return self.g.infoset_key(s)

    def sample_chance(self, s, u):
        outcomes = self.g.chance_outcomes(s)
        c = 0.0
        for o, p in outcomes:
            c += p
            if u < c:
                return self.g.apply(s, o)
        return self.g.apply(s, outcomes[-1][0])


def tabular_average_policy(solver: SampledMCCFR, game: Game) -> TabularPolicy:
    """Average policy over every infoset of an exact game (uniform where unseen)."""
    pol = TabularPolicy.uniform(game)
    for key, probs in pol.probs.items():
        pol.probs[key] = solver.average_strategy(key, len(probs))
    return pol

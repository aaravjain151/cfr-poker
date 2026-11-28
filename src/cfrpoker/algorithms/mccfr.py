"""Monte Carlo CFR (Lanctot, Waugh, Zinkevich & Bowling, NIPS 2009).

Vanilla CFR walks the whole tree every iteration. MCCFR instead samples a
part of the tree and uses importance-weighted *sampled counterfactual values*
that are unbiased estimates of the true ones, so the regrets still converge
(in expectation) while each iteration is far cheaper.

Notation (player i = the "traverser" whose regrets are updated):
    sigma^t(I, a)   current strategy, from regret matching on R^t(I, .)
    pi_i(h)         i's own reach probability of history h
    pi_-i(h)        reach of chance and the opponent (counterfactual reach)
    q(z)            probability that the sampling scheme produces terminal z
    u_i(z)          i's payoff at terminal z

Sampled counterfactual value of history h (Lanctot et al. 2009, Eq. 3):

    v~_i(sigma, h) = sum_{z in Z_sampled, h ⊑ z}  pi_-i(h) * pi(h, z) * u_i(z) / q(z)

and the sampled regret added at I for action a is
    r~(I, a) = v~_i(sigma_{I->a}, I) - v~_i(sigma, I).

Two sampling schemes are implemented:

* ExternalSamplingMCCFR  ("mccfr_es"): sample chance and the opponent, explore
  every action of the traverser. Because q(z) = pi_-i(z), the importance
  weights cancel and the sampled counterfactual value is just the expected
  payoff of the sampled subtree under the traverser's own strategy.
* OutcomeSamplingMCCFR   ("mccfr_os"): sample ONE terminal history per
  traversal, with epsilon-exploration at the traverser's nodes; values are
  divided by the sampling probability.

Both run over the compiled flat tree (``tree.py``) with plain Python floats:
for 2-3 actions, list arithmetic is several times faster than numpy. The
numpy ``regret_sum`` / ``strategy_sum`` tables of the base class are exposed
as read-only snapshots (see ``_FloatTables``).

Randomness: every draw comes from ``self.rng`` (a seeded numpy Generator).
Uniforms are drawn in blocks (``rng.random(k).tolist()``) and popped one at a
time, so runs are exactly reproducible per seed while costing ~30 ns per draw
instead of ~300 ns for a scalar ``rng.random()`` call.
"""

from __future__ import annotations

import numpy as np

from ..games.base import CHANCE, TERMINAL, Game
from .base import Solver

_BLOCK = 1 << 14  # uniforms drawn from self.rng per refill


def _cdf(probs) -> tuple[float, ...]:
    out, c = [], 0.0
    for p in probs:
        c += p
        out.append(c)
    out[-1] = 1.0  # guard against round-off: a draw in [0, 1) always lands
    return tuple(out)


class _FloatTables(Solver):
    """Base-class adapter: keep regret / strategy sums as lists of Python floats.

    ``Solver.__init__`` assigns ``self.regret_sum = [np.zeros(...)]``; the
    property setters below convert that to float lists. The getters return
    numpy COPIES (a snapshot for inspection or plotting; writing into them
    does not change the solver).
    """

    def __init__(self, game: Game, seed: int = 0):
        super().__init__(game, seed)
        t = self.tree
        self._uniform = [[1.0 / len(a)] * len(a) for a in t.infoset_actions]
        self._cdfs = [_cdf(p) if p else () for p in t.chance_probs]
        self._util = (list(t.utility), [-u for u in t.utility])  # u_0, u_1
        self._buf: list[float] = []  # pre-drawn uniforms, consumed with pop()

    # ---- numpy views for the base class / external code ---------------------
    @property
    def regret_sum(self):
        return [np.array(r) for r in self._R]

    @regret_sum.setter
    def regret_sum(self, tables):
        self._R = [[float(x) for x in r] for r in tables]

    @property
    def strategy_sum(self):
        return [np.array(s) for s in self._S]

    @strategy_sum.setter
    def strategy_sum(self, tables):
        self._S = [[float(x) for x in s] for s in tables]

    def current_strategy(self, infoset: int) -> np.ndarray:
        r = self._R[infoset]
        pos = [x if x > 0.0 else 0.0 for x in r]
        tot = sum(pos)
        return np.array([x / tot for x in pos] if tot > 0.0 else self._uniform[infoset])

    def average_strategy(self, infoset: int) -> np.ndarray:
        s = self._S[infoset]
        tot = sum(s)
        return np.array([x / tot for x in s] if tot > 0.0 else self._uniform[infoset])

    # ---- randomness ---------------------------------------------------------
    def _ensure_uniforms(self, k: int) -> None:
        """Make sure at least ``k`` pre-drawn uniforms are available."""
        if len(self._buf) < k:
            self._buf.extend(self.rng.random(max(_BLOCK, k)).tolist())

    def __getstate__(self):  # cached closures are not picklable
        d = self.__dict__.copy()
        d.pop("_traverse", None)
        return d


class ExternalSamplingMCCFR(_FloatTables):
    """External-sampling MCCFR with "simple" (opponent-node) averaging.

    One iteration = one traversal per player i in {0, 1}:

    * chance node:     sample one outcome ~ chance probabilities
    * opponent node:   sample one action a ~ sigma^t(I);
                       average strategy ("simple" scheme):  S(I, .) += sigma^t(I, .)
    * traverser node:  explore every action,
                       v(h)      = sum_a sigma^t(I, a) * v(h.a)
                       R(I, a)  += v(h.a) - v(h)

    With external sampling q(z) = pi_-i(z), so the factor pi_-i(h) / q(z) in the
    sampled counterfactual value cancels and regrets need no reach weights.

    Average strategy -- "simple" averaging (Lanctot 2013 thesis, Sec. 4.2;
    OpenSpiel ``AverageType.SIMPLE``; also used in Pluribus): the opponent's
    current strategy is added to S at every opponent infoset reached during i's
    traversal. An opponent infoset is reached with probability proportional to
    the opponent's own reach pi_-i^sigma(I) (the traverser explores all its
    actions; chance and the opponent's earlier actions are sampled), so in
    expectation this is the reach-weighted average sum_t pi^t(I) sigma^t(I)
    required by CFR, with no explicit weights. In two-player games it is the
    standard unbiased estimator.
    """

    name = "mccfr_es"

    def __init__(self, game: Game, seed: int = 0):
        super().__init__(game, seed)
        # Max uniforms one traversal for player i can consume (chance + opponent
        # nodes on the explored subtree), so the buffer never runs dry mid-pass.
        self._draw_bound = tuple(self._max_draws(i) for i in (0, 1))
        self._traverse = None

    def _max_draws(self, i: int) -> int:
        t = self.tree
        memo: dict[int, int] = {}
        for n in range(t.num_nodes - 1, -1, -1):  # preorder ⇒ children have larger ids
            p = t.player[n]
            if p == TERMINAL:
                memo[n] = 0
            elif p == i:
                memo[n] = sum(memo[c] for c in t.children[n])
            else:
                memo[n] = 1 + max(memo[c] for c in t.children[n])
        return memo[0]

    def _build_traverse(self):
        t = self.tree
        player, infoset, children = t.player, t.infoset, t.children
        cdfs, R, S, uniform, pop = self._cdfs, self._R, self._S, self._uniform, self._buf.pop
        counter = [0]

        def traverse(n: int, i: int, util) -> float:
            """Sampled value of node n for traverser i (u_i at terminals)."""
            counter[0] += 1
            p = player[n]
            if p == TERMINAL:
                return util[n]
            if p == CHANCE:  # sample one chance outcome
                r, cdf, k = pop(), cdfs[n], 0
                while r >= cdf[k]:
                    k += 1
                return traverse(children[n][k], i, util)

            I = infoset[n]
            reg = R[I]
            # regret matching: sigma(a) = R+(a) / sum_b R+(b), uniform if all <= 0
            pos = [x if x > 0.0 else 0.0 for x in reg]
            tot = sum(pos)
            sigma = [x / tot for x in pos] if tot > 0.0 else uniform[I]
            ch = children[n]

            if p != i:
                # opponent node: simple averaging, then sample a ~ sigma
                ssum = S[I]
                for a, s in enumerate(sigma):
                    ssum[a] += s
                r, k, c = pop(), 0, sigma[0]
                last = len(sigma) - 1
                while r >= c and k < last:
                    k += 1
                    c += sigma[k]
                return traverse(ch[k], i, util)

            # traverser node: explore all actions
            vals = [traverse(c, i, util) for c in ch]
            v = 0.0
            for s, x in zip(sigma, vals):
                v += s * x
            for a, x in enumerate(vals):
                reg[a] += x - v  # sampled counterfactual regret
            return v

        return traverse, counter

    def _iterate(self, t: int) -> None:
        if getattr(self, "_traverse", None) is None:
            self._traverse = self._build_traverse()
        traverse, counter = self._traverse
        counter[0] = 0
        for i in (0, 1):
            self._ensure_uniforms(self._draw_bound[i])
            traverse(0, i, self._util[i])
        self.nodes_touched += counter[0]


class OutcomeSamplingMCCFR(_FloatTables):
    """Outcome-sampling MCCFR (one sampled terminal history per traversal).

    Sampling policy: at the traverser's nodes
        sigma'(I) = epsilon * uniform + (1 - epsilon) * sigma^t(I)      (epsilon = 0.6)
    and at opponent / chance nodes the true sigma^t / chance probabilities.
    Let z be the sampled terminal, h ⊑ z a traverser node with sampled action a*,
    and q(h) = the sampling probability of reaching h. Then (Lanctot 2009, Eq. 3)

        W           = pi_-i(h) * u_i(z) * pi^sigma(h.a*, z) / q(z)
        r~(I, a*)  += W * (1 - sigma(I, a*)) / sigma'(I, a*)     ... sampled action
        r~(I, a)   += -W * sigma(I, a*)      / sigma'(I, a*)     ... a != a*

    Computed bottom-up (as in OpenSpiel): x = u_i(z) * pi^sigma(tail) / q(tail)
    is the importance-corrected value returned from below h.a*; then
        v~(h.a*) = x / sigma'(a*),   v~(h.a) = 0 (a != a*),   v~(h) = sigma(a*) * v~(h.a*)
        R(I, a) += (pi_-i(h) / q(h)) * (v~(h.a) - v~(h))
    and x for the parent is v~(h).

    Average strategy -- stochastically-weighted averaging (Lanctot 2013 thesis,
    Sec. 4.2; identical to OpenSpiel's outcome_sampling_mccfr): at each sampled
    traverser node,
        S(I, a) += pi_i(h) * sigma^t(I, a) / q(h)
    Dividing by the probability q(h) that h was sampled makes this an unbiased
    estimate of the reach-weighted sum pi_i(h) sigma^t(I, a) used by full CFR
    (the "lazy" weighting of the paper is replaced by this per-visit
    importance correction; no extra per-infoset counters are needed).
    """

    name = "mccfr_os"

    def __init__(self, game: Game, seed: int = 0, epsilon: float = 0.6):
        super().__init__(game, seed)
        assert 0.0 < epsilon <= 1.0, "epsilon must be in (0, 1] so every action is sampled"
        self.epsilon = epsilon
        # Longest root-to-terminal path = max uniforms one traversal consumes.
        t = self.tree
        depth = [0] * t.num_nodes
        for n in range(t.num_nodes - 1, -1, -1):
            if t.children[n]:
                depth[n] = 1 + max(depth[c] for c in t.children[n])
        self._draw_bound = depth[0]

    def _traverse_once(self, i: int) -> None:
        t = self.tree
        player, infoset, children, cdfs = t.player, t.infoset, t.children, self._cdfs
        chance_probs = t.chance_probs
        R, S, uniform, eps = self._R, self._S, self._uniform, self.epsilon
        util = self._util[i]
        self._ensure_uniforms(self._draw_bound)
        pop = self._buf.pop

        # ---- forward: sample one history z, recording the traverser's nodes ----
        n = 0
        my = 1.0     # pi_i(h): traverser's own reach
        opp = 1.0    # pi_-i(h): chance and opponent reach
        q = 1.0      # q(h): sampling-policy reach
        path = []    # (infoset, sigma, sampled action, sigma'(a*), pi_i, pi_-i, q)
        touched = 1
        while True:
            p = player[n]
            if p == TERMINAL:
                break
            r = pop()
            if p == CHANCE:
                cdf, k = cdfs[n], 0
                while r >= cdf[k]:
                    k += 1
                pk = chance_probs[n][k]
                opp *= pk
                q *= pk
            else:
                I = infoset[n]
                reg = R[I]
                pos = [x if x > 0.0 else 0.0 for x in reg]
                tot = sum(pos)
                sigma = [x / tot for x in pos] if tot > 0.0 else uniform[I]
                last = len(sigma) - 1
                if p == i:
                    # epsilon-on-policy exploration: sigma' = eps*uniform + (1-eps)*sigma
                    e = eps / len(sigma)
                    k, c = 0, e + (1.0 - eps) * sigma[0]
                    while r >= c and k < last:
                        k += 1
                        c += e + (1.0 - eps) * sigma[k]
                    qk = e + (1.0 - eps) * sigma[k]
                    path.append((I, sigma, k, qk, my, opp, q))
                    my *= sigma[k]
                    q *= qk
                else:
                    k, c = 0, sigma[0]
                    while r >= c and k < last:
                        k += 1
                        c += sigma[k]
                    opp *= sigma[k]
                    q *= sigma[k]
            n = children[n][k]
            touched += 1

        # ---- backward: importance-corrected values and updates ----
        # Opponent and chance nodes pass x through unchanged
        # (sum_a sigma(a) v~(h.a) = sigma(a*) * x / sigma(a*) = x).
        x = util[n]
        for I, sigma, k, qk, my_h, opp_h, q_h in reversed(path):
            v_sampled = x / qk            # v~(h.a*)  (unsampled actions: 0)
            v = sigma[k] * v_sampled      # v~(h)
            w = opp_h / q_h               # pi_-i(h) / q(h)
            reg = R[I]
            for a in range(len(reg)):
                reg[a] -= w * v
            reg[k] += w * v_sampled
            ssum, wa = S[I], my_h / q_h   # stochastically-weighted averaging
            for a, s in enumerate(sigma):
                ssum[a] += wa * s
            x = v
        self.nodes_touched += touched

    def _iterate(self, t: int) -> None:
        self._traverse_once(0)
        self._traverse_once(1)

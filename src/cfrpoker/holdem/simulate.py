"""Head-to-head simulation for Flop Hold'em with duplicate dealing.

Duplicate (seat-alternating) match between players A and B: every random deal
is played TWICE with the same cards. Hand 1: A in seat 0 (SB) with the SB
cards, B in seat 1. Hand 2: B in seat 0 and A in seat 1 with the BB cards. A's
result for the pair is the mean of its two results, so the card luck largely
cancels (A holds both hands of the deal once each). Pairs are i.i.d., so

    mean  = average over pairs of A's chips per hand
    95% CI = mean +/- 1.96 * sd(pair results) / sqrt(pairs)

Players' mixed strategies use independent uniforms from the same seeded
generator, so a match is reproducible per seed. 1 big blind = 2 chips, so
bb/100 hands = 50 * chips/hand.
"""

from __future__ import annotations

import math
import time

import numpy as np

from .flop_holdem import BIG_BLIND, TERMINAL, TREE, sample_raw_deals, terminal_u0

_PLAYER = TREE.player
_CHILD = TREE.child


def play_hand(seat0, seat1, k: int, sd: int, uniforms) -> float:
    """SB's (seat 0's) net chips for deal k."""
    players = (seat0, seat1)
    n = 0
    pop = uniforms.pop
    while True:
        p = _PLAYER[n]
        if p == TERMINAL:
            return terminal_u0(n, sd)
        n = _CHILD[n][players[p].act(k, p, n, pop())]


def duplicate_match(a, b, pairs: int, seed: int = 0, batch: int = 20_000) -> dict:
    """A's chips per hand against B, duplicate dealing, with 95% CI."""
    rng = np.random.default_rng(seed)
    res = np.empty(pairs)
    single = np.empty(pairs)          # hand 1 only (A in the SB): to show the variance saved
    t0 = time.perf_counter()
    done = 0
    while done < pairs:
        n = min(batch, pairs - done)
        deals = sample_raw_deals(rng, n)
        a.prepare(deals)
        b.prepare(deals)
        sd = deals["sd"].tolist()
        uniforms = rng.random(40 * n).tolist()
        for k in range(n):
            x = play_hand(a, b, k, sd[k], uniforms)          # A is SB
            y = -play_hand(b, a, k, sd[k], uniforms)         # A is BB
            res[done + k] = 0.5 * (x + y)
            single[done + k] = x
        done += n
    m = float(res.mean())
    half = 1.96 * float(res.std(ddof=1)) / math.sqrt(pairs)
    return {
        "a": a.name, "b": b.name, "pairs": pairs, "hands": 2 * pairs, "seed": seed,
        "chips_per_hand": m, "ci95_chips": half,
        "bb_per_100": m / BIG_BLIND * 100, "ci95_bb100": half / BIG_BLIND * 100,
        "sd_pair": float(res.std(ddof=1)), "sd_single_hand": float(single.std(ddof=1)),
        "seconds": time.perf_counter() - t0,
    }

"""Card abstraction for Flop Hold'em: hand-strength buckets.

A player never sees "AhKd on Qs7c2d" during training; it sees a pair of
bucket ids (preflop bucket, flop bucket). Both buckets are equal-frequency
(percentile) buckets of a single strength number:

Preflop strength
    all-in equity of the 2-card hand against ONE uniformly random opponent
    hand, over a uniformly random 5-card board (win + tie/2), card removal
    included. Computed EXACTLY as the average of the flop E[HS] table below over
    all 19,600 flops (each flop is equally likely given the hand).
    Buckets: the 169 classes are sorted by equity and cut into K_pre groups of
    (as nearly as possible) equal combo mass out of 1326; K_pre = 169 keeps
    every class separate (lossless preflop).

Flop strength: E[HS] (expected hand strength)
    E[HS](hole, flop) = average over all C(47,2) = 1081 turn+river runouts of
    HS(hole, 5-card board), where HS = P(win) + P(tie)/2 against a uniformly
    random opponent hand from the 45 unseen cards (all C(45,2) = 990 hands,
    exact card removal). This equals the all-in equity against a random hand
    on that flop. Computed EXACTLY by enumeration for every one of the 1,755
    suit-isomorphic flops (``scripts/build_holdem_tables.py``), stored as
    uint16 (resolution 1/65535).
    Buckets: K_flop equal-frequency cuts of E[HS] under the UNCONDITIONAL
    distribution of (hole, flop) deals (every raw flop and every hole combo
    disjoint from it equally likely). They are NOT conditioned on the betting,
    so hands that reach the flop after a raise are skewed toward high buckets.

The flop bucket is computed independently of the preflop bucket; the flop
information set contains BOTH (perfect recall of one's own signals).

Board-centric enumeration for one flop (what ``flop_ehs`` does): for each of
the 1176 runouts (pairs of the 49 unseen cards), evaluate all 1176 possible
2-card hands, rank them, and get each hand's number of weaker / equal hands
among the 1081 that avoid the runout; subtract the hands that share a card
with it (row-wise ranks of the 49x49 hand matrix) to obtain the exact count
over the 990 possible opponent hands.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import cards as C

ROOT = Path(__file__).resolve().parents[3]
TABLES_PATH = ROOT / "data" / "flop_holdem_tables.npz"
EHS_SCALE = 65535.0


# ---------------------------------------------------------------------------
# Exact E[HS] for one flop
# ---------------------------------------------------------------------------
def _tie_ranks(v: np.ndarray):
    """Row-wise (first, last) index of each element's value in sorted order."""
    order = np.argsort(v, axis=-1, kind="stable")
    sv = np.take_along_axis(v, order, axis=-1)
    n = v.shape[-1]
    idx = np.broadcast_to(np.arange(n), v.shape)
    new = np.ones(v.shape, dtype=bool)
    new[..., 1:] = sv[..., 1:] != sv[..., :-1]
    first_s = np.maximum.accumulate(np.where(new, idx, 0), axis=-1)
    end = np.ones(v.shape, dtype=bool)
    end[..., :-1] = new[..., 1:]
    last_s = np.flip(np.minimum.accumulate(np.flip(np.where(end, idx, n), -1), axis=-1), -1)
    first = np.empty_like(first_s)
    last = np.empty_like(last_s)
    np.put_along_axis(first, order, first_s, axis=-1)
    np.put_along_axis(last, order, last_s, axis=-1)
    return first, last


def flop_ehs(flop, chunk: int = 98) -> np.ndarray:
    """Exact E[HS] for every hole combo on ``flop`` (3 card ids).

    Returns a (1326,) float64 array indexed by ``cards.COMBO_INDEX``; combos that
    overlap the flop are NaN.
    """
    flop = [int(c) for c in flop]
    rem = np.array([c for c in range(C.NCARDS) if c not in flop], dtype=np.int64)   # 49
    n = len(rem)
    iu, ju = np.triu_indices(n, k=1)                     # 1176 pairs (local indices)
    npair = len(iu)
    pc1, pc2 = rem[iu], rem[ju]
    pkey = C.CARD_KEY[pc1] + C.CARD_KEY[pc2]
    pmask = C.CARD_BIT[pc1] | C.CARD_BIT[pc2]
    fkey = int(C.CARD_KEY[flop].sum())
    fmask = int(np.bitwise_or.reduce(C.CARD_BIT[flop]))
    pair_of = np.full((n, n), npair, dtype=np.int64)     # npair = sentinel column (-1)
    pair_of[iu, ju] = np.arange(npair)
    pair_of[ju, iu] = np.arange(npair)

    total = np.zeros(npair)
    count = np.zeros(npair)
    for s in range(0, npair, chunk):
        r = slice(s, min(s + chunk, npair))              # runouts = pairs too
        ti, ri = iu[r], ju[r]
        bkey = fkey + pkey[r]
        bmask = fmask | pmask[r]
        bad = ((iu[None, :] == ti[:, None]) | (iu[None, :] == ri[:, None])
               | (ju[None, :] == ti[:, None]) | (ju[None, :] == ri[:, None]))
        key = bkey[:, None] + pkey[None, :]
        key[bad] = 0                                     # duplicate cards: keep the lookup in range
        v = C.evaluate_keys(key, bmask[:, None] | pmask[None, :]).astype(np.int32)
        v[bad] = -1                                      # 95 hands blocked by the runout
        g_first, g_last = _tie_ranks(v)
        vext = np.concatenate([v, np.full((v.shape[0], 1), -1, dtype=np.int32)], axis=1)
        m = vext[:, pair_of]                             # (R, 49, 49) hand matrix, diag -1
        r_first, r_last = _tie_ranks(m)
        k = np.arange(v.shape[0])[:, None]
        # weaker / equal hands among the 990 that avoid both hole cards
        less = (g_first - 95) - (r_first[k, iu, ju] - 3) - (r_first[k, ju, iu] - 3)
        eq_g = g_last - g_first + 1
        eq_a = r_last[k, iu, ju] - r_first[k, iu, ju] + 1
        eq_b = r_last[k, ju, iu] - r_first[k, ju, iu] + 1
        eq = eq_g - eq_a - eq_b + 1
        hs = (less + 0.5 * eq) / 990.0
        ok = ~bad
        total += np.where(ok, hs, 0.0).sum(axis=0)
        count += ok.sum(axis=0)
    assert np.all(count == 1081)
    out = np.full(len(C.COMBO_CARDS), np.nan)
    out[C.COMBO_INDEX[pc1, pc2]] = total / count
    return out


def flop_ehs_bruteforce(hole, flop) -> float:
    """Reference E[HS] by direct enumeration of every runout and opponent hand."""
    dead = set(hole) | set(flop)
    rem = [c for c in range(C.NCARDS) if c not in dead]
    import itertools
    tot = 0.0
    runs = list(itertools.combinations(rem, 2))
    for t, r in runs:
        board = list(flop) + [t, r]
        opp = np.array([o for o in itertools.combinations(rem, 2) if t not in o and r not in o])
        mine = C.evaluate7(np.array([list(hole) + board]))[0]
        theirs = C.evaluate7(np.concatenate([opp, np.tile(board, (len(opp), 1))], axis=1))
        tot += ((mine > theirs).sum() + 0.5 * (mine == theirs).sum()) / len(opp)
    return tot / len(runs)


# ---------------------------------------------------------------------------
# Tables (built by scripts/build_holdem_tables.py)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def load_tables(path: str | None = None) -> dict:
    p = Path(path) if path else TABLES_PATH
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run `python scripts/build_holdem_tables.py`")
    with np.load(p) as z:
        d = {k: z[k] for k in z.files}
    canon, iso, perm = C.canonical_flops()
    assert np.array_equal(canon, d["canon_flops"]), "canonical flop order changed; rebuild tables"
    d["iso_of_flop"], d["perm_of_flop"] = iso, perm
    d["flop_multiplicity"] = np.bincount(iso, minlength=len(canon))
    d["ehs_f"] = d["ehs"].astype(np.float64) / EHS_SCALE   # (1755, 1326); 0 where overlapping
    return d


def lookup_ehs(tables: dict, h1, h2, f1, f2, f3) -> np.ndarray:
    """Vectorized E[HS] for hole cards (h1, h2) on flop (f1, f2, f3)."""
    f = C.flop_index(f1, f2, f3)
    iso, perm = tables["iso_of_flop"][f], tables["perm_of_flop"][f]          # (n,), (n, 4)
    h1, h2 = np.asarray(h1), np.asarray(h2)
    m1 = 4 * (h1 // 4) + np.take_along_axis(perm, (h1 % 4)[..., None], -1)[..., 0]
    m2 = 4 * (h2 // 4) + np.take_along_axis(perm, (h2 % 4)[..., None], -1)[..., 0]
    return tables["ehs_f"][iso, C.COMBO_INDEX[m1, m2]]


def preflop_equity_from_ehs(tables: dict) -> np.ndarray:
    """(1326,) exact equity vs a random hand: mean E[HS] over the 19,600 flops."""
    ehs = tables["ehs_f"]
    iso, perm = tables["iso_of_flop"], tables["perm_of_flop"]
    out = np.zeros(len(C.COMBO_CARDS))
    for k, (c1, c2) in enumerate(C.COMBO_CARDS):
        ok = ~np.isin(C.FLOPS, (c1, c2)).any(axis=1)
        p = perm[ok]
        m1 = 4 * (c1 // 4) + p[:, c1 % 4]
        m2 = 4 * (c2 // 4) + p[:, c2 % 4]
        out[k] = ehs[iso[ok], C.COMBO_INDEX[m1, m2]].mean()
    return out


# ---------------------------------------------------------------------------
# Buckets
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Abstraction:
    """Bucket maps for one (K_pre, K_flop) granularity."""

    k_pre: int
    k_flop: int
    class_bucket: np.ndarray      # (169,) preflop bucket of each hand class
    flop_edges: np.ndarray        # (k_flop - 1,) E[HS] cut points
    class_equity: np.ndarray      # (169,) equity vs a random hand (for reports / rule player)
    ehs_edges_100: np.ndarray     # (99,) E[HS] percentiles (strength percentile for players)
    pre_edges_100: np.ndarray     # (99,) preflop equity percentiles (combo-weighted)

    @property
    def name(self) -> str:
        return f"{self.k_pre}x{self.k_flop}"

    def pre_bucket(self, c1, c2):
        return self.class_bucket[C.hand_class(c1, c2)]

    def flop_bucket(self, ehs):
        return np.searchsorted(self.flop_edges, ehs, side="right")

    def pre_percentile(self, c1, c2):
        return np.searchsorted(self.pre_edges_100, self.class_equity[C.hand_class(c1, c2)],
                               side="right") / 100.0

    def flop_percentile(self, ehs):
        return np.searchsorted(self.ehs_edges_100, ehs, side="right") / 100.0


def _weighted_quantiles(values: np.ndarray, weights: np.ndarray, qs: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    v, w = values[order], weights[order]
    cw = np.cumsum(w) / w.sum()
    return v[np.minimum(np.searchsorted(cw, qs, side="left"), len(v) - 1)]


def class_buckets(class_equity: np.ndarray, k: int) -> np.ndarray:
    """Equal-combo-mass buckets of the 169 classes sorted by equity (0 = weakest)."""
    if k >= 169:
        return np.argsort(np.argsort(class_equity, kind="stable"), kind="stable")
    order = np.argsort(class_equity, kind="stable")
    w = C.CLASS_COMBOS[order].astype(np.float64)
    mid = (np.cumsum(w) - w / 2) / w.sum()
    out = np.empty(169, dtype=np.int64)
    out[order] = np.minimum((mid * k).astype(np.int64), k - 1)
    return out


@lru_cache(maxsize=None)
def make_abstraction(k_pre: int, k_flop: int) -> Abstraction:
    t = load_tables()
    class_eq = t["class_equity"]
    valid = t["ehs"] > 0                                              # (1755, 1326)
    w = np.broadcast_to(t["flop_multiplicity"][:, None], valid.shape)[valid].astype(np.float64)
    vals = t["ehs_f"][valid]
    flop_edges = _weighted_quantiles(vals, w, np.arange(1, k_flop) / k_flop)
    ehs100 = _weighted_quantiles(vals, w, np.arange(1, 100) / 100)
    combo_eq = class_eq[C.COMBO_CLASS]
    pre100 = _weighted_quantiles(combo_eq, np.ones_like(combo_eq), np.arange(1, 100) / 100)
    return Abstraction(k_pre, k_flop, class_buckets(class_eq, k_pre), flop_edges, class_eq,
                       ehs100, pre100)

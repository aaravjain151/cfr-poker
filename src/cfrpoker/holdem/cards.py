"""Cards, hand classes and a vectorized 7-card hand evaluator.

Hand ranking is part of the RULES of Hold'em (not solving), so this module only
encodes the standard poker hand order; everything strategic lives elsewhere.

Card ids
--------
``card = 4 * rank + suit`` with rank 0 = deuce ... 12 = ace and suits c, d, h, s.
(Same encoding as ``scripts/build_holdem_equity.py``.)

Two-card combos are indexed 0..1325 by ``COMBO_INDEX[a, b]`` (symmetric);
``COMBO_CARDS[k]`` gives the two cards (low id first).

Hand classes (169) follow the 13x13 chart, ranks A, K, ..., 2:
``index = 13 * row + col``; row == col pair, row < col suited, row > col offsuit
(0 = AA, 1 = AKs, 13 = AKo, 168 = 22), the same as ``games/pushfold.py``.

Evaluator
---------
``evaluate7(cards)`` maps an (n, 7) array of card ids to (n,) int values;
a higher value is a better hand and equal values tie. A value is
``category * 13^5 + tiebreak ranks`` (category 0 = high card ... 8 = straight
flush). Non-flush hands are looked up by a perfect hash of the rank multiset
(sum of per-rank keys whose 7-card sums are all distinct; uniqueness is
asserted when the table is built). Flushes are looked up by the 13-bit rank
mask of each suit. With 7 cards, a flush excludes a full house or quads, so
``max(flush value, non-flush value)`` is exact. Cross-checked against the
``phevaluator`` package in tests (when installed).
"""

from __future__ import annotations

import itertools

import numpy as np

RANKS = "23456789TJQKA"
SUITS = "cdhs"
CHART_RANKS = "AKQJT98765432"
NCARDS = 52

CARD_RANK = np.arange(NCARDS) // 4
CARD_SUIT = np.arange(NCARDS) % 4
# bit (13 * suit + rank): (mask >> 13 s) & 0x1FFF = ranks held in suit s
CARD_BIT = np.left_shift(np.int64(1), (13 * CARD_SUIT + CARD_RANK).astype(np.int64))

_RANK_KEY = np.array([0, 1, 5, 22, 98, 453, 2031, 8698, 22854, 83661,
                      262349, 636345, 1479181], dtype=np.int64)
CARD_KEY = _RANK_KEY[CARD_RANK]

HIGH, PAIR, TWO_PAIR, TRIPS, STRAIGHT, FLUSH, FULL_HOUSE, QUADS, STRAIGHT_FLUSH = range(9)
CATEGORY_NAMES = ("high card", "pair", "two pair", "trips", "straight", "flush",
                  "full house", "quads", "straight flush")


def card_str(c: int) -> str:
    return RANKS[c // 4] + SUITS[c % 4]


def parse_cards(text: str) -> list[int]:
    """'AhKd' or 'Ah Kd' -> [card ids]."""
    t = text.replace(" ", "")
    return [4 * RANKS.index(t[i].upper()) + SUITS.index(t[i + 1].lower()) for i in range(0, len(t), 2)]


# ---------------------------------------------------------------------------
# Hand values
# ---------------------------------------------------------------------------
def _value(cat: int, *ranks: int) -> int:
    v = cat
    for i in range(5):
        v = v * 13 + (ranks[i] if i < len(ranks) else 0)
    return v


def category(value) -> np.ndarray:
    return np.asarray(value) // 13 ** 5


def _straight_top(present) -> int:
    for top in range(12, 3, -1):
        if all(present[top - k] for k in range(5)):
            return top
    if present[12] and all(present[k] for k in range(4)):
        return 3  # wheel A-2-3-4-5
    return -1


def _nonflush_value(counts) -> int:
    desc = range(12, -1, -1)
    quads = [r for r in desc if counts[r] == 4]
    trips = [r for r in desc if counts[r] == 3]
    pairs = [r for r in desc if counts[r] == 2]
    if quads:
        q = quads[0]
        return _value(QUADS, q, next(r for r in desc if r != q and counts[r]))
    if trips and (len(trips) >= 2 or pairs):
        t = trips[0]
        return _value(FULL_HOUSE, t, max(trips[1:] + pairs))
    top = _straight_top([c > 0 for c in counts])
    if top >= 0:
        return _value(STRAIGHT, top)
    if trips:
        t = trips[0]
        return _value(TRIPS, t, *[r for r in desc if r != t and counts[r]][:2])
    if len(pairs) >= 2:
        p1, p2 = pairs[:2]
        return _value(TWO_PAIR, p1, p2, next(r for r in desc if r not in (p1, p2) and counts[r]))
    if pairs:
        p = pairs[0]
        return _value(PAIR, p, *[r for r in desc if r != p and counts[r]][:3])
    return _value(HIGH, *[r for r in desc if counts[r]][:5])


def _build_tables():
    keys, vals = [], []
    for combo in itertools.combinations_with_replacement(range(13), 7):
        counts = [0] * 13
        for r in combo:
            counts[r] += 1
        if max(counts) > 4:
            continue
        keys.append(int(sum(_RANK_KEY[r] for r in combo)))
        vals.append(_nonflush_value(counts))
    assert len(keys) == 49205 and len(set(keys)) == len(keys), "rank keys are not a perfect hash"
    nonflush = np.zeros(max(keys) + 1, dtype=np.int32)
    nonflush[keys] = vals
    flush = np.zeros(1 << 13, dtype=np.int32)
    for m in range(1 << 13):
        ranks = [r for r in range(12, -1, -1) if m >> r & 1]
        if len(ranks) >= 5:
            top = _straight_top([bool(m >> r & 1) for r in range(13)])
            flush[m] = _value(STRAIGHT_FLUSH, top) if top >= 0 else _value(FLUSH, *ranks[:5])
    return nonflush, flush


NONFLUSH_TABLE, FLUSH_TABLE = _build_tables()


def evaluate_keys(key: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Values from summed CARD_KEY and OR-ed CARD_BIT of 7 distinct cards."""
    v = NONFLUSH_TABLE[key]
    for s in range(4):
        np.maximum(v, FLUSH_TABLE[(mask >> (13 * s)) & 0x1FFF], out=v)
    return v


def evaluate7(cards) -> np.ndarray:
    """(n, 7) card ids -> (n,) hand values (higher is better)."""
    cards = np.asarray(cards)
    key = CARD_KEY[cards].sum(axis=-1)
    mask = np.bitwise_or.reduce(CARD_BIT[cards], axis=-1)
    return evaluate_keys(key, mask)


# ---------------------------------------------------------------------------
# Combos and hand classes
# ---------------------------------------------------------------------------
COMBO_CARDS = np.array(list(itertools.combinations(range(NCARDS), 2)), dtype=np.int64)  # (1326, 2)
COMBO_INDEX = np.full((NCARDS, NCARDS), -1, dtype=np.int64)
COMBO_INDEX[COMBO_CARDS[:, 0], COMBO_CARDS[:, 1]] = np.arange(len(COMBO_CARDS))
COMBO_INDEX[COMBO_CARDS[:, 1], COMBO_CARDS[:, 0]] = np.arange(len(COMBO_CARDS))


def hand_class(c1, c2):
    """Chart class index (0..168) of two cards; works on arrays."""
    r1, r2 = np.asarray(c1) // 4, np.asarray(c2) // 4
    hi, lo = np.maximum(r1, r2), np.minimum(r1, r2)
    row_hi, row_lo = 12 - hi, 12 - lo                 # chart rows: ace = 0
    suited = (np.asarray(c1) % 4) == (np.asarray(c2) % 4)
    return np.where(hi == lo, 13 * row_hi + row_hi,
                    np.where(suited, 13 * row_hi + row_lo, 13 * row_lo + row_hi))


def class_label(idx: int) -> str:
    r, c = divmod(int(idx), 13)
    if r == c:
        return CHART_RANKS[r] * 2
    if r < c:
        return CHART_RANKS[r] + CHART_RANKS[c] + "s"
    return CHART_RANKS[c] + CHART_RANKS[r] + "o"


CLASS_LABELS = tuple(class_label(i) for i in range(169))
COMBO_CLASS = hand_class(COMBO_CARDS[:, 0], COMBO_CARDS[:, 1])           # (1326,)
CLASS_COMBOS = np.bincount(COMBO_CLASS, minlength=169)                   # 6 / 4 / 12


def class_index(label: str) -> int:
    return CLASS_LABELS.index(label)


# ---------------------------------------------------------------------------
# Flops and suit isomorphism
# ---------------------------------------------------------------------------
FLOPS = np.array(list(itertools.combinations(range(NCARDS), 3)), dtype=np.int64)  # (22100, 3) sorted


def flop_index(a, b, c):
    """Index into FLOPS of three distinct cards (any order); works on arrays."""
    x = np.sort(np.stack([np.asarray(a), np.asarray(b), np.asarray(c)], axis=-1), axis=-1)
    a, b, c = x[..., 0], x[..., 1], x[..., 2]
    # colex rank of the sorted triple, mapped to lexicographic order of itertools.combinations
    return _LEX_OF_COLEX[a + b * (b - 1) // 2 + c * (c - 1) * (c - 2) // 6]


def _lex_of_colex():
    colex = FLOPS[:, 0] + FLOPS[:, 1] * (FLOPS[:, 1] - 1) // 2 + FLOPS[:, 2] * (FLOPS[:, 2] - 1) * (FLOPS[:, 2] - 2) // 6
    out = np.empty(len(FLOPS), dtype=np.int64)
    out[colex] = np.arange(len(FLOPS))
    return out


_LEX_OF_COLEX = _lex_of_colex()


def canonical_flops():
    """Suit-isomorphism classes of flops.

    Returns (canon, iso_of_flop, perm_of_flop):
      canon[k]        sorted cards of the k-th canonical flop (lexicographically
                      smallest image over the 24 suit permutations)
      iso_of_flop[f]  canonical class of raw flop FLOPS[f]
      perm_of_flop[f] a suit permutation (old suit -> new suit, length 4) that
                      maps FLOPS[f] onto canon[iso_of_flop[f]]
    Any permutation achieving the canonical form may be used to map hole cards:
    all such permutations differ by a symmetry of the canonical flop, and every
    quantity we look up (E[HS]) is invariant under those.
    """
    perms = np.array(list(itertools.permutations(range(4))), dtype=np.int64)   # (24, 4)
    ranks, suits = FLOPS // 4, FLOPS % 4                                       # (22100, 3)
    images = np.sort(4 * ranks[:, None, :] + np.moveaxis(perms[:, suits], 0, 1), axis=-1)  # (22100, 24, 3)
    code = images[..., 0] * 2704 + images[..., 1] * 52 + images[..., 2]
    best = code.argmin(axis=1)
    best_code = code[np.arange(len(FLOPS)), best]
    uniq, iso = np.unique(best_code, return_inverse=True)
    canon = np.stack([uniq // 2704, uniq // 52 % 52, uniq % 52], axis=1)
    return canon, iso.astype(np.int64), perms[best]

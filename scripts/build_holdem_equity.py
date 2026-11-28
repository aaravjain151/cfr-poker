"""Build the 169x169 class-vs-class all-in equity table for push/fold Hold'em.

Output: data/holdem_equity_169.npz (consumed by cfrpoker.games.pushfold).

What is computed
----------------
Hands are grouped into the 169 canonical classes (13 pairs, 78 suited, 78
offsuit), indexed by their position on the standard 13x13 chart:
    class index = 13 * row + col, ranks ordered A, K, ..., 2,
    row == col -> pair, row < col -> suited (above-right), row > col -> offsuit.

* ``counts[a, b]``: number of ordered (specific combo of a, specific combo of b)
  pairs that share no card. Exact integers; they sum to 1326 * 1225, so the
  joint deal probability of (a, b) is counts[a, b] / (1326 * 1225)
  (card removal included).
* ``equity[a, b]``: all-in equity of class a against class b (win + tie/2),
  averaged over every non-overlapping specific combo pair (each equally likely)
  and every 5-card board from the 48 remaining cards. Computed by stratified
  Monte Carlo: N samples per unordered class pair, split equally over its combo
  pairs, each with a uniformly random board. equity[b, a] = 1 - equity[a, b];
  the diagonal is exactly 0.5 by symmetry.
* ``stderr[a, b]``: standard error of that estimate, using the simple-random-
  sampling variance of the per-sample outcomes (an upper bound for the
  stratified design).

The 7-card hand evaluator below is the game's RULES (hand ranking), written
here with NumPy table lookups so ~1e9 evaluations take minutes. It is
cross-checked against the independent ``phevaluator`` package when installed.
A few famous matchups are also computed EXACTLY (every combo pair, every board)
and compared with the Monte Carlo table.

Usage:
    python scripts/build_holdem_equity.py                 # default 1M samples/pair (~10 min on 2 cores)
    python scripts/build_holdem_equity.py --samples 30000 --workers 2
"""

from __future__ import annotations

import argparse
import itertools
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "holdem_equity_169.npz"

CHART_RANKS = "AKQJT98765432"   # chart order (row/col 0 = ace)
EVAL_RANKS = "23456789TJQKA"    # evaluator order (rank 0 = deuce, 12 = ace)
SUITS = "cdhs"

# ---------------------------------------------------------------------------
# Cards. card id = 4 * rank + suit (rank 0 = deuce ... 12 = ace).
# For hand evaluation each card also gets one bit in a 52-bit mask laid out
# suit-major (bit = 13 * suit + rank), so (mask >> 13 s) & 0x1FFF is the set
# of ranks held in suit s.
# ---------------------------------------------------------------------------
NCARDS = 52
CARD_RANK = np.arange(NCARDS) // 4
CARD_SUIT = np.arange(NCARDS) % 4
CARD_BIT = (np.int64(1) << (13 * CARD_SUIT + CARD_RANK).astype(np.int64)).astype(np.int64)

# Rank keys whose sums over any 7-card rank multiset (each count <= 4) are all
# distinct (the key set used by the SKPokerEval evaluator); uniqueness is
# asserted when the table is built, so this is checked, not trusted.
RANK_KEY = np.array([0, 1, 5, 22, 98, 453, 2031, 8698, 22854, 83661,
                     262349, 636345, 1479181], dtype=np.int64)
CARD_KEY = RANK_KEY[CARD_RANK]

# Hand values: category * 13^5 + up to five base-13 tiebreak digits; higher wins.
HIGH, PAIR, TWO_PAIR, TRIPS, STRAIGHT, FLUSH, FULL_HOUSE, QUADS, STRAIGHT_FLUSH = range(9)


def _value(cat: int, *ranks: int) -> int:
    v = cat
    for i in range(5):
        v = v * 13 + (ranks[i] if i < len(ranks) else 0)
    return v


def _straight_top(present: list[bool]) -> int:
    """Highest straight's top rank among present ranks, or -1 (wheel top = 3)."""
    for top in range(12, 3, -1):
        if all(present[top - k] for k in range(5)):
            return top
    if present[12] and all(present[k] for k in range(4)):
        return 3
    return -1


def _nonflush_value(counts: list[int]) -> int:
    """Best 5-card hand (no flush possible) from a rank multiset of 5-7 cards."""
    desc = list(range(12, -1, -1))
    quads = [r for r in desc if counts[r] == 4]
    trips = [r for r in desc if counts[r] == 3]
    pairs = [r for r in desc if counts[r] == 2]
    present = [c > 0 for c in counts]
    if quads:
        q = quads[0]
        return _value(QUADS, q, next(r for r in desc if r != q and counts[r]))
    if trips and (len(trips) >= 2 or pairs):
        t = trips[0]
        p = max([r for r in trips[1:]] + pairs)
        return _value(FULL_HOUSE, t, p)
    top = _straight_top(present)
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


def _build_tables() -> tuple[np.ndarray, np.ndarray]:
    """NONFLUSH[sum of rank keys] for 7-card multisets; FLUSH[13-bit suit mask]."""
    keys, vals = [], []

    def rec(r: int, left: int, counts: list[int]) -> None:
        if r == 13:
            if left == 0:
                keys.append(int(np.dot(counts, RANK_KEY)))
                vals.append(_nonflush_value(counts))
            return
        for c in range(min(4, left) + 1):
            counts.append(c)
            rec(r + 1, left - c, counts)
            counts.pop()

    rec(0, 7, [])
    assert len(keys) == 49205 and len(set(keys)) == len(keys), "rank keys are not a perfect hash"
    nonflush = np.zeros(max(keys) + 1, dtype=np.int32)
    nonflush[keys] = vals

    flush = np.zeros(1 << 13, dtype=np.int32)
    for m in range(1 << 13):
        ranks = [r for r in range(12, -1, -1) if m >> r & 1]
        if len(ranks) < 5:
            continue
        top = _straight_top([bool(m >> r & 1) for r in range(13)])
        flush[m] = _value(STRAIGHT_FLUSH, top) if top >= 0 else _value(FLUSH, *ranks[:5])
    return nonflush, flush


NONFLUSH, FLUSH_T = _build_tables()


def evaluate(key: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Vectorized 7-card values from summed CARD_KEYs and OR-ed CARD_BITs.

    With >= 5 cards of one suit a full house or quads is impossible in 7 cards,
    so max(flush value, non-flush value) is the correct hand value.
    """
    v = NONFLUSH[key]
    for s in range(4):
        np.maximum(v, FLUSH_T[(mask >> (13 * s)) & 0x1FFF], out=v)
    return v


def evaluate_cards(cards: np.ndarray) -> np.ndarray:
    """cards: (n, 7) card ids -> (n,) values."""
    key = CARD_KEY[cards].sum(axis=1)
    mask = np.bitwise_or.reduce(CARD_BIT[cards], axis=1)
    return evaluate(key, mask)


# ---------------------------------------------------------------------------
# All 5-card boards (key and mask precomputed).
# ---------------------------------------------------------------------------
NB = math.comb(52, 5)
_BOARDS = np.fromiter(itertools.chain.from_iterable(itertools.combinations(range(52), 5)),
                      dtype=np.int8, count=5 * NB).reshape(NB, 5)
BOARD_KEY = CARD_KEY[_BOARDS].sum(axis=1)
BOARD_MASK = np.bitwise_or.reduce(CARD_BIT[_BOARDS], axis=1)


# ---------------------------------------------------------------------------
# Hand classes.
# ---------------------------------------------------------------------------
def class_label(idx: int) -> str:
    r, c = divmod(idx, 13)
    if r == c:
        return CHART_RANKS[r] * 2
    if r < c:
        return CHART_RANKS[r] + CHART_RANKS[c] + "s"
    return CHART_RANKS[c] + CHART_RANKS[r] + "o"


def class_combos(idx: int) -> list[tuple[int, int]]:
    """Specific two-card combos (card ids) of a chart class."""
    r, c = divmod(idx, 13)
    hi, lo = 12 - min(r, c), 12 - max(r, c)        # evaluator ranks
    if r == c:
        return [(4 * hi + s1, 4 * hi + s2) for s1, s2 in itertools.combinations(range(4), 2)]
    if r < c:
        return [(4 * hi + s, 4 * lo + s) for s in range(4)]
    return [(4 * hi + s1, 4 * lo + s2) for s1 in range(4) for s2 in range(4) if s1 != s2]


COMBOS = [class_combos(i) for i in range(169)]


def combo_pairs(a: int, b: int) -> np.ndarray:
    """(M, 4) array of non-overlapping (a1, a2, b1, b2) specific combo pairs."""
    return np.array([x + y for x in COMBOS[a] for y in COMBOS[b] if not set(x) & set(y)],
                    dtype=np.int64)


def deal_counts() -> np.ndarray:
    counts = np.zeros((169, 169), dtype=np.int64)
    for a in range(169):
        for b in range(169):
            counts[a, b] = sum(1 for x in COMBOS[a] for y in COMBOS[b] if not set(x) & set(y))
    return counts


# ---------------------------------------------------------------------------
# Equity: Monte Carlo and exact.
# ---------------------------------------------------------------------------
def _hand_arrays(pairs: np.ndarray):
    hk_a = CARD_KEY[pairs[:, 0]] + CARD_KEY[pairs[:, 1]]
    hk_b = CARD_KEY[pairs[:, 2]] + CARD_KEY[pairs[:, 3]]
    hm_a = CARD_BIT[pairs[:, 0]] | CARD_BIT[pairs[:, 1]]
    hm_b = CARD_BIT[pairs[:, 2]] | CARD_BIT[pairs[:, 3]]
    return hk_a, hk_b, hm_a, hm_b


def mc_pair(args) -> tuple[int, int, float, float, int]:
    """Stratified MC equity of class a vs class b. Returns (a, b, mean, stderr, n)."""
    a, b, n_target, seed = args
    rng = np.random.default_rng([seed, a, b])
    pairs = combo_pairs(a, b)
    m = len(pairs)
    per = -(-n_target // m)                         # ceil: equal samples per combo pair
    ci = np.repeat(np.arange(m), per)
    hk_a, hk_b, hm_a, hm_b = _hand_arrays(pairs)
    dead = (hm_a | hm_b)[ci]
    idx = rng.integers(0, NB, ci.size)
    bad = np.flatnonzero(BOARD_MASK[idx] & dead)
    while bad.size:                                 # rejection: board must avoid the 4 hole cards
        idx[bad] = rng.integers(0, NB, bad.size)
        bad = bad[(BOARD_MASK[idx[bad]] & dead[bad]) != 0]
    bk, bm = BOARD_KEY[idx], BOARD_MASK[idx]
    va = evaluate(bk + hk_a[ci], bm | hm_a[ci])
    vb = evaluate(bk + hk_b[ci], bm | hm_b[ci])
    out = (va > vb) + 0.5 * (va == vb)
    n = out.size
    return a, b, float(out.mean()), float(out.std(ddof=1) / math.sqrt(n)), n


def exact_pair(a: int, b: int) -> float:
    """Exact class-vs-class equity: every combo pair, every board."""
    pairs = combo_pairs(a, b)
    hk_a, hk_b, hm_a, hm_b = _hand_arrays(pairs)
    total = 0.0
    for k in range(len(pairs)):
        ok = (BOARD_MASK & (hm_a[k] | hm_b[k])) == 0
        bk, bm = BOARD_KEY[ok], BOARD_MASK[ok]
        va = evaluate(bk + hk_a[k], bm | hm_a[k])
        vb = evaluate(bk + hk_b[k], bm | hm_b[k])
        total += ((va > vb).sum() + 0.5 * (va == vb).sum()) / ok.sum()
    return total / len(pairs)


def crosscheck_evaluator(n: int = 100_000, seed: int = 1) -> str:
    """Compare hand ordering with phevaluator on random 7-card hands."""
    try:
        from phevaluator import evaluate_cards as ph_eval
    except ImportError:
        return "phevaluator not installed; evaluator cross-check skipped"
    rng = np.random.default_rng(seed)
    cards = np.argsort(rng.random((n, 52)), axis=1)[:, :7]
    mine = evaluate_cards(cards)
    names = [EVAL_RANKS[c // 4] + SUITS[c % 4] for c in range(52)]
    ph = np.array([ph_eval(*[names[c] for c in row]) for row in cards])  # lower = stronger
    order = np.argsort(mine, kind="stable")
    monotone = bool(np.all(np.diff(ph[order]) <= 0))
    same_ties = len(np.unique(mine)) == len(np.unique(ph)) == len(np.unique(np.stack([mine, ph]), axis=1).T)
    assert monotone and same_ties, "hand evaluator disagrees with phevaluator"
    return f"evaluator matches phevaluator ordering and ties on {n:,} random 7-card hands"


def label_index(label: str) -> int:
    return [class_label(i) for i in range(169)].index(label)


SANITY = [("AA", "KK"), ("AKs", "QQ"), ("72o", "AA"), ("AKo", "22")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=1_000_000, help="MC samples per unordered class pair")
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    xcheck = crosscheck_evaluator()
    print(xcheck, flush=True)
    t0 = time.perf_counter()
    counts = deal_counts()
    assert counts.sum() == 1326 * 1225 and np.array_equal(counts, counts.T)

    jobs = [(a, b, args.samples, args.seed) for a in range(169) for b in range(a + 1, 169)]
    equity = np.full((169, 169), 0.5)
    stderr = np.zeros((169, 169))
    nsamp = np.zeros((169, 169), dtype=np.int64)
    with Pool(args.workers) as pool:
        for k, (a, b, m, se, n) in enumerate(pool.imap_unordered(mc_pair, jobs, chunksize=16)):
            equity[a, b], equity[b, a] = m, 1.0 - m
            stderr[a, b] = stderr[b, a] = se
            nsamp[a, b] = nsamp[b, a] = n
            if (k + 1) % 2000 == 0:
                print(f"  {k + 1}/{len(jobs)} pairs  {time.perf_counter() - t0:.0f}s", flush=True)
    mc_seconds = time.perf_counter() - t0
    off = ~np.eye(169, dtype=bool)
    print(f"MC done in {mc_seconds:.0f}s; stderr max {stderr[off].max():.5f}, "
          f"mean {stderr[off].mean():.5f}", flush=True)

    exact_rows = []
    for x, y in SANITY:
        a, b = label_index(x), label_index(y)
        ex = exact_pair(a, b)
        exact_rows.append((x, y, ex, equity[a, b], stderr[a, b]))
        print(f"  {x:>4} vs {y:<4} exact {ex:.5f}  MC {equity[a, b]:.5f} "
              f"(se {stderr[a, b]:.5f}, z {(equity[a, b] - ex) / stderr[a, b]:+.2f})", flush=True)

    method = (f"Stratified Monte Carlo, {args.samples} samples per unordered class pair split equally "
              f"over its non-overlapping specific combo pairs (rounded up to a multiple), uniform random "
              f"board from the 48 remaining cards per sample; seed {args.seed} "
              f"(per-pair rng = default_rng([seed, a, b])). Diagonal = 0.5 exactly; "
              f"equity[b,a] = 1 - equity[a,b]. Own NumPy 7-card evaluator. "
              f"Cross-check: {xcheck}. "
              f"stderr max {stderr[off].max():.5f}, mean {stderr[off].mean():.5f}. "
              f"Built in {mc_seconds:.0f}s.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        equity=equity, stderr=stderr.astype(np.float32), samples=nsamp.astype(np.int32),
        counts=counts.astype(np.int32), combos=np.array([len(c) for c in COMBOS], dtype=np.int32),
        labels=np.array([class_label(i) for i in range(169)]),
        method=np.array(method), seed=np.array(args.seed), samples_per_pair=np.array(args.samples),
        exact_check=np.array([f"{x} vs {y}: exact {ex:.6f}, MC {m:.6f} (se {se:.6f})"
                              for x, y, ex, m, se in exact_rows]),
    )
    print(f"wrote {args.out} ({args.out.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    sys.exit(main())

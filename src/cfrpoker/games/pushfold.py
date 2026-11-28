"""Heads-up no-limit Texas Hold'em, push-or-fold ("shove/fold") at stack S bb.

Rules
-----
* Player 0 is the small blind (posts 0.5 bb), player 1 the big blind (posts 1).
  Both start with S bb (effective stack), no ante.
* Each player gets two private cards from a 52-card deck.
* SB acts once: FOLD (net -0.5) or SHOVE all-in for S total.
* Facing a shove, BB acts once: FOLD (SB net +1) or CALL.
* If called, a 5-card board is dealt and the best 7-card hand wins the 2S pot
  (ties split), so SB's expected net payoff is  equity * 2S - S.

Abstraction (lossless for this game)
------------------------------------
Hands are modelled at the level of the 169 canonical classes (13 pairs, 78
suited, 78 offsuit). Suits are strategically irrelevant before the flop, so this
loses nothing EXCEPT that a player cannot condition on the exact suits of the
opponent's possible holdings; payoffs are therefore averaged over the specific
combos of each class:

* Chance deals the SB class first, then the BB class, with the exact joint
  probability counts[a, b] / (1326 * 1225), where counts[a, b] is the number of
  non-overlapping specific-combo pairs (card removal included).
* A called all-in pays out with the class-vs-class equity averaged over every
  non-overlapping combo pair and every board (precomputed, see
  ``scripts/build_holdem_equity.py`` and ``data/holdem_equity_169.npz``).

Information sets: 169 for the SB ("SB:AKs") + 169 for the BB ("BB:AKs:shove").

Class indices follow the standard 13x13 chart, ranks A, K, ..., 2:
    index = 13 * row + col; row == col pair, row < col suited (above-right),
    row > col offsuit (below-left).  e.g. 0 = AA, 1 = AKs, 13 = AKo, 168 = 22.

Actions: FOLD = 0, SHOVE / CALL = 1.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .base import CHANCE, TERMINAL, Game

FOLD, SHOVE = 0, 1
CALL = SHOVE
RANKS = "AKQJT98765432"
NUM_CLASSES = 169
TOTAL_DEALS = 1326 * 1225            # ordered non-overlapping specific-combo pairs
DEFAULT_EQUITY_PATH = Path(__file__).resolve().parents[3] / "data" / "holdem_equity_169.npz"
SB_BLIND, BB_BLIND = 0.5, 1.0


# ---------------------------------------------------------------------------
# Hand-class helpers
# ---------------------------------------------------------------------------
def class_label(idx: int) -> str:
    """0 -> 'AA', 1 -> 'AKs', 13 -> 'AKo', 168 -> '22'."""
    r, c = divmod(idx, 13)
    if r == c:
        return RANKS[r] * 2
    if r < c:
        return RANKS[r] + RANKS[c] + "s"
    return RANKS[c] + RANKS[r] + "o"


CLASS_LABELS: tuple[str, ...] = tuple(class_label(i) for i in range(NUM_CLASSES))
_LABEL_TO_CLASS = {lab: i for i, lab in enumerate(CLASS_LABELS)}


def label_to_class(label: str) -> int:
    """'AKs' -> 1. Accepts 'AA', 'AKs', 'AKo' (high rank first)."""
    return _LABEL_TO_CLASS[label]


def grid_position(idx: int) -> tuple[int, int]:
    """(row, col) of a class on the 13x13 chart (row 0 / col 0 = ace)."""
    return divmod(idx, 13)


def class_combos(idx: int) -> int:
    """Number of specific two-card combos: 6 (pair), 4 (suited) or 12 (offsuit)."""
    r, c = divmod(idx, 13)
    return 6 if r == c else (4 if r < c else 12)


COMBOS = np.array([class_combos(i) for i in range(NUM_CLASSES)])


def to_grid(values) -> np.ndarray:
    """169 per-class values -> 13x13 chart array (row-major, see module doc)."""
    return np.asarray(values, dtype=float).reshape(13, 13)


def label_grid() -> list[list[str]]:
    return [[CLASS_LABELS[13 * r + c] for c in range(13)] for r in range(13)]


def combo_weighted_pct(probs) -> float:
    """% of all 1326 starting hands played, weighting each class by its combos."""
    return float(100.0 * np.dot(COMBOS, np.asarray(probs, dtype=float)) / 1326.0)


# ---------------------------------------------------------------------------
# Equity table
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def load_equity_table(path: str = str(DEFAULT_EQUITY_PATH)) -> dict:
    """The cached npz as a dict of arrays (equity, counts, stderr, labels, method...)."""
    with np.load(path, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    assert tuple(str(x) for x in data["labels"]) == CLASS_LABELS, "equity table class order mismatch"
    assert int(data["counts"].sum()) == TOTAL_DEALS
    return data


# ---------------------------------------------------------------------------
# Game
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class PushFoldState:
    sb: int = -1          # SB hand class, -1 = not dealt yet
    bb: int = -1          # BB hand class
    history: str = ""     # "", "f", "s", "sf", "sc"


_TERMINAL_HISTORIES = {"f", "sf", "sc"}


class PushFoldHoldem(Game):
    name = "pushfold"

    def __init__(self, stack_bb: float = 10.0, equity_path: str | Path = DEFAULT_EQUITY_PATH):
        if stack_bb < BB_BLIND:
            raise ValueError("stack must cover the big blind")
        self.stack_bb = float(stack_bb)
        self.equity_path = str(equity_path)
        table = load_equity_table(self.equity_path)
        self.equity = table["equity"]                       # equity[a, b]: class a vs class b
        counts = table["counts"].astype(np.int64)
        self.counts = counts
        row = counts.sum(axis=1)                            # = combos(a) * 1225
        self._sb_outcomes = tuple((a, float(row[a]) / TOTAL_DEALS) for a in range(NUM_CLASSES))
        self._bb_outcomes = tuple(
            tuple((b, float(counts[a, b]) / float(row[a])) for b in range(NUM_CLASSES))
            for a in range(NUM_CLASSES)
        )
        s = self.stack_bb
        self._showdown = self.equity * (2.0 * s) - s        # SB net payoff if called
        # compile_tree caches one tree per (class, cache_key): trees of different
        # stacks (or equity tables) must never be shared.
        self.cache_key = (self.stack_bb, self.equity_path)

    def __repr__(self) -> str:
        return f"PushFoldHoldem(stack_bb={self.stack_bb:g})"

    def deal_probability(self, sb: int, bb: int) -> float:
        """Joint probability that SB holds class ``sb`` and BB class ``bb``."""
        return float(self.counts[sb, bb]) / TOTAL_DEALS

    # ---- Game interface -----------------------------------------------------
    def initial_state(self) -> PushFoldState:
        return PushFoldState()

    def current_player(self, s: PushFoldState) -> int:
        if s.bb < 0:
            return CHANCE
        if s.history in _TERMINAL_HISTORIES:
            return TERMINAL
        return len(s.history)          # "" -> SB (0), "s" -> BB (1)

    def legal_actions(self, s: PushFoldState):
        return (FOLD, SHOVE)

    def chance_outcomes(self, s: PushFoldState):
        if s.sb < 0:
            return self._sb_outcomes
        return self._bb_outcomes[s.sb]

    def apply(self, s: PushFoldState, action: int) -> PushFoldState:
        if s.sb < 0:
            return PushFoldState(action, -1, "")
        if s.bb < 0:
            return PushFoldState(s.sb, action, "")
        return PushFoldState(s.sb, s.bb, s.history + ("f" if action == FOLD else
                                                      ("s" if not s.history else "c")))

    def returns(self, s: PushFoldState) -> tuple[float, float]:
        h = s.history
        if h == "f":
            v = -SB_BLIND
        elif h == "sf":
            v = BB_BLIND
        elif h == "sc":
            v = float(self._showdown[s.sb, s.bb])
        else:
            raise ValueError(f"not terminal: {s}")
        return (v, -v)

    def infoset_key(self, s: PushFoldState) -> str:
        if s.history == "":
            return f"SB:{CLASS_LABELS[s.sb]}"
        return f"BB:{CLASS_LABELS[s.bb]}:shove"

    def action_name(self, action: int) -> str:
        return "fold" if action == FOLD else "shove/call"


def strategy_probs(policy) -> tuple[np.ndarray, np.ndarray]:
    """(SB shove probability, BB call probability) per class index from a TabularPolicy."""
    sb = np.array([policy.probs[f"SB:{lab}"][SHOVE] for lab in CLASS_LABELS])
    bb = np.array([policy.probs[f"BB:{lab}:shove"][CALL] for lab in CLASS_LABELS])
    return sb, bb

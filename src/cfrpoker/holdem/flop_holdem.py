"""Flop Hold'em: heads-up LIMIT Texas Hold'em truncated to two betting rounds.

This is real heads-up limit Hold'em (52-card deck, standard hand ranking)
with the turn and river BETTING removed so that it fits our budget:

* Player 0 = small blind posts 1 chip, player 1 = big blind posts 2.
  Small bet = 2 (preflop), big bet = 4 (flop).
* Preflop: SB acts first. Fixed-limit raises of 2. At most 4 bets per round,
  the big blind counting as the first (so 3 raises: 4, 6, 8 chips).
* Flop (3 board cards): BB acts first. Bets/raises of 4, at most 4 bets.
* If nobody folded, the turn and river are dealt with NO betting (check-down)
  and the best 7-card hand wins the pot; ties split.

Actions: FOLD = 0, CALL = 1 (check or call), RAISE = 2 (bet or raise), the
same ids as Leduc. FOLD is legal only when facing a bet. A round ends when a
player checks/calls and both players have acted in that round (so the BB has
the option after an SB limp).

Payoffs are net chips; max pot 48 chips (each player 8 preflop + 16 on the flop).

The betting tree is card-free and compiled once (``BettingTree``). A deal is
sampled per episode (``FlopHoldem.new_episode``); all chance (hole cards,
flop, turn, river) is resolved up front because the cards never depend on the
betting. Information sets are integers:

    round 0:  pre_base[node]  + b_pre
    round 1:  flop_base[node] + b_pre * K_flop + b_flop

with b_pre / b_flop the acting player's buckets (see ``abstraction.py``) and
the node determining the full public betting history. ``describe_infoset``
turns a key back into "SB pre=15 | r" text.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..games.base import CHANCE, TERMINAL  # noqa: F401  (re-exported for players)
from . import cards as C
from .abstraction import Abstraction, load_tables, lookup_ehs, make_abstraction

FOLD, CALL, RAISE = 0, 1, 2
SYMBOL = {FOLD: "f", CALL: "c", RAISE: "r"}
BLINDS = (1, 2)
BET_SIZE = (2, 4)
MAX_BETS = 4
BIG_BLIND = 2
SEAT_NAMES = ("SB", "BB")


@dataclass
class BettingTree:
    player: list           # 0 / 1 / TERMINAL per node
    round: list            # 0 preflop, 1 flop (round of the decision or of the terminal)
    history: list          # e.g. "rc/cr"
    actions: list          # legal actions (tuple) per decision node, () at terminals
    child: list            # child[n][action] -> node id (None if illegal)
    contrib: list          # (c0, c1) chips put in at the node
    folder: list           # player who folded (terminal), else -1
    num_nodes: int

    @property
    def decision_nodes(self):
        return [n for n in range(self.num_nodes) if self.player[n] != TERMINAL]


def build_betting_tree() -> BettingTree:
    T = BettingTree([], [], [], [], [], [], [], 0)

    def add(player, rnd, hist, contrib, folder=-1):
        n = T.num_nodes
        T.player.append(player)
        T.round.append(rnd)
        T.history.append(hist)
        T.actions.append(())
        T.child.append([None, None, None])
        T.contrib.append(tuple(contrib))
        T.folder.append(folder)
        T.num_nodes += 1
        return n

    def node(rnd, hist, contrib, bets, actor, acted):
        n = add(actor, rnd, hist, contrib)
        other = 1 - actor
        facing = contrib[actor] < contrib[other]
        acts = ([FOLD] if facing else []) + [CALL] + ([RAISE] if bets < MAX_BETS else [])
        T.actions[n] = tuple(acts)
        for a in acts:
            h = hist + SYMBOL[a]
            c = list(contrib)
            if a == FOLD:
                k = add(TERMINAL, rnd, h, c, folder=actor)
            elif a == CALL:
                c[actor] = c[other]
                if acted + 1 >= 2:                     # round closed
                    if rnd == 0:
                        k = node(1, h + "/", c, 0, 1, 0)   # flop: BB first
                    else:
                        k = add(TERMINAL, rnd, h, c)       # check-down to showdown
                else:
                    k = node(rnd, h, c, bets, other, acted + 1)
            else:
                c[actor] = c[other] + BET_SIZE[rnd]
                k = node(rnd, h, c, bets + 1, other, acted + 1)
            T.child[n][a] = k
        return n

    node(0, "", list(BLINDS), 1, 0, 0)
    return T


TREE = build_betting_tree()


def sample_raw_deals(rng: np.random.Generator, n: int) -> dict:
    """n uniformly random deals (vectorized), independent of any abstraction.

    cards (n, 9): [0:2] SB hole, [2:4] BB hole, [4:7] flop, [7] turn, [8] river
    cls   (n, 2): hand class (0..168) per seat
    ehs   (n, 2): exact flop E[HS] per seat
    sd    (n,):   +1 if SB's 7-card hand wins the showdown, -1 if BB's, 0 split
    """
    cards = np.argsort(rng.random((n, C.NCARDS)), axis=1)[:, :9]
    tabs = load_tables()
    f1, f2, f3 = cards[:, 4], cards[:, 5], cards[:, 6]
    ehs = np.stack([lookup_ehs(tabs, cards[:, 2 * p], cards[:, 2 * p + 1], f1, f2, f3)
                    for p in (0, 1)], axis=1)
    cls = np.stack([C.hand_class(cards[:, 2 * p], cards[:, 2 * p + 1]) for p in (0, 1)], axis=1)
    board = cards[:, 4:9]
    v0 = C.evaluate7(np.concatenate([cards[:, 0:2], board], axis=1))
    v1 = C.evaluate7(np.concatenate([cards[:, 2:4], board], axis=1))
    return {"cards": cards, "cls": cls, "ehs": ehs, "sd": np.sign(v0 - v1).astype(np.int64)}


def terminal_u0(node: int, sd: int) -> float:
    """SB's net chips at terminal ``node`` given the showdown result ``sd``."""
    t = TREE
    c0, c1 = t.contrib[node]
    f = t.folder[node]
    if f == 0:
        return -float(c0)
    if f == 1:
        return float(c1)
    return float(c0) * sd


class FlopHoldem:
    """Sampled-play engine for Flop Hold'em under one card abstraction.

    Implements the episode protocol used by ``mccfr_sampled.SampledMCCFR``:
    ``new_episode(rng)`` -> episode with root / player / actions / next /
    utility / infoset.
    """

    name = "flop_holdem"

    def __init__(self, k_pre: int = 8, k_flop: int = 8, batch: int = 4096):
        self.abs: Abstraction = make_abstraction(k_pre, k_flop)
        self.k_pre, self.k_flop = k_pre, k_flop
        self.tree = TREE
        self.batch = batch
        t = self.tree
        self.base = [0] * t.num_nodes
        off = 0
        for n in t.decision_nodes:
            self.base[n] = off
            off += k_pre if t.round[n] == 0 else k_pre * k_flop
        self.num_infosets = off
        self._deals = None
        self._pos = 0
        # Per-node constants for the episode fast path.
        self._u0_fold = [0.0] * t.num_nodes
        self._pot_half = [0.0] * t.num_nodes
        for n in range(t.num_nodes):
            if t.player[n] == TERMINAL:
                c0, c1 = t.contrib[n]
                if t.folder[n] >= 0:
                    self._u0_fold[n] = -float(c0) if t.folder[n] == 0 else float(c1)
                else:
                    assert c0 == c1
                    self._pot_half[n] = float(c0)
        child = t.child

        def _next(n: int, a: int) -> int:
            return child[n][a]

        self._next = _next

    # ---- deals ---------------------------------------------------------------
    def sample_deals(self, rng: np.random.Generator, n: int) -> dict:
        """``sample_raw_deals`` plus this abstraction's buckets: pre (n, 2), flop (n, 2)."""
        d = sample_raw_deals(rng, n)
        d["pre"] = self.abs.class_bucket[d["cls"]]
        d["flop"] = self.abs.flop_bucket(d["ehs"])
        return d

    def new_episode(self, rng: np.random.Generator) -> "Episode":
        if self._deals is None or self._pos >= self.batch:
            d = self.sample_deals(rng, self.batch)
            self._deals = (d["pre"].tolist(), d["flop"].tolist(), d["sd"].tolist())
            self._pos = 0
        pre, flop, sd = self._deals
        k = self._pos
        self._pos += 1
        return Episode(self, pre[k], flop[k], sd[k])

    def episode_from_deal(self, deals: dict, k: int, swap: bool = False) -> "Episode":
        """Episode for deal k of ``sample_deals`` output (swap = exchange seats' cards)."""
        pre, flop, sd = deals["pre"][k].tolist(), deals["flop"][k].tolist(), int(deals["sd"][k])
        if swap:
            pre, flop, sd = pre[::-1], flop[::-1], -sd
        return Episode(self, pre, flop, sd)

    # ---- keys ----------------------------------------------------------------
    def infoset_index(self, node: int, b_pre: int, b_flop: int) -> int:
        if self.tree.round[node] == 0:
            return self.base[node] + b_pre
        return self.base[node] + b_pre * self.k_flop + b_flop

    def describe_infoset(self, key: int) -> str:
        t = self.tree
        node = max(n for n in t.decision_nodes if self.base[n] <= key)
        r = key - self.base[node]
        seat = SEAT_NAMES[t.player[node]]
        if t.round[node] == 0:
            return f"{seat} pre={r} | {t.history[node] or '-'}"
        return f"{seat} pre={r // self.k_flop} flop={r % self.k_flop} | {t.history[node]}"

    def node_of(self, history: str) -> int:
        return self.tree.history.index(history)


def _root() -> int:
    return 0


def _no_chance(n, u):  # pragma: no cover - the betting tree has no chance nodes
    raise AssertionError("Flop Hold'em resolves all chance in new_episode")


class Episode:
    """One sampled deal; states are betting-tree node ids.

    The protocol methods are stored as plain callables (list ``__getitem__``
    and small closures over this deal's buckets): the solver calls them at every
    node, and this is ~2x faster than ordinary methods that chase attributes.
    """

    __slots__ = ("pre", "flop", "sd", "root", "player", "actions", "next",
                 "utility", "infoset", "sample_chance")

    def __init__(self, game: FlopHoldem, pre, flop, sd):
        t = game.tree
        self.pre, self.flop, self.sd = pre, flop, sd
        self.root, self.sample_chance = _root, _no_chance
        self.player = t.player.__getitem__
        self.actions = t.actions.__getitem__
        self.next = game._next
        base, rnd, seat = game.base, t.round, t.player
        kf = game.k_flop
        sig = ((pre[0], pre[1]), (pre[0] * kf + flop[0], pre[1] * kf + flop[1]))
        fold_u0, pot_half = game._u0_fold, game._pot_half

        def infoset(n: int) -> int:
            return base[n] + sig[rnd[n]][seat[n]]

        def utility(n: int, i: int) -> float:
            u = fold_u0[n] + pot_half[n] * sd
            return u if i == 0 else -u

        self.infoset, self.utility = infoset, utility

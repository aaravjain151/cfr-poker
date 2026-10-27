"""Leduc Hold'em (Southey et al., 2005), with the same rules as OpenSpiel's
``leduc_poker`` so exploitability numbers can be cross-checked.

Deck: 6 cards, ranks J, Q, K in two suits. Card ids 0..5, rank = id // 2.
Each player antes 1 and gets one private card. Two betting rounds; a public
card is dealt between them. Raise size is 2 in round 1 and 4 in round 2, with
at most 2 raises per round. Player 0 acts first in both rounds.

Actions: FOLD = 0, CALL = 1 (check or call), RAISE = 2.
FOLD is only legal when facing a raise; RAISE only while raises < 2.

Showdown: a player whose private card pairs the public card wins; otherwise
the higher rank wins; equal ranks split the pot (net 0).

Information sets are keyed by RANKS, not card ids (suit isomorphism). Suits
never matter strategically in Leduc, so this loses nothing and halves the
number of information sets compared to OpenSpiel's default keys.
"""

from __future__ import annotations

from dataclasses import dataclass

from .base import CHANCE, TERMINAL, Game

FOLD, CALL, RAISE = 0, 1, 2
_SYMBOL = {FOLD: "f", CALL: "c", RAISE: "r"}
RANK_NAMES = "JQK"
RAISE_SIZES = (2, 4)
MAX_RAISES = 2
ANTE = 1


@dataclass(frozen=True, slots=True)
class LeducState:
    cards: tuple[int, ...] = ()        # (p0 private, p1 private, public)
    rounds: tuple[str, ...] = ("",)    # betting string per round, e.g. ("crc", "r")


def _round_over(h: str) -> bool:
    return h.endswith("f") or (len(h) >= 2 and h.endswith("c"))


def _contributions(rounds: tuple[str, ...]) -> list[int]:
    """Total chips each player has put in, replaying the betting."""
    total = [ANTE, ANTE]
    for r, h in enumerate(rounds):
        in_round = [0, 0]
        for i, sym in enumerate(h):
            p = i % 2
            if sym == "r":
                in_round[p] = in_round[1 - p] + RAISE_SIZES[r]
            elif sym == "c":
                in_round[p] = in_round[1 - p]
        total[0] += in_round[0]
        total[1] += in_round[1]
    return total


class LeducHoldem(Game):
    name = "leduc"

    def initial_state(self) -> LeducState:
        return LeducState()

    def current_player(self, s: LeducState) -> int:
        if len(s.cards) < 2:
            return CHANCE
        h = s.rounds[-1]
        if h.endswith("f"):
            return TERMINAL
        if not _round_over(h):
            return len(h) % 2
        if len(s.rounds) == 1:
            return CHANCE  # deal the public card
        return TERMINAL    # round 2 finished: showdown

    def legal_actions(self, s: LeducState):
        h = s.rounds[-1]
        actions = []
        if h.endswith("r"):
            actions.append(FOLD)
        actions.append(CALL)
        if h.count("r") < MAX_RAISES:
            actions.append(RAISE)
        return tuple(actions)

    def chance_outcomes(self, s: LeducState):
        remaining = [c for c in range(6) if c not in s.cards]
        p = 1.0 / len(remaining)
        return [(c, p) for c in remaining]

    def apply(self, s: LeducState, action: int) -> LeducState:
        if self.current_player(s) == CHANCE:
            cards = s.cards + (action,)
            rounds = s.rounds if len(cards) <= 2 else s.rounds + ("",)
            return LeducState(cards, rounds)
        rounds = s.rounds[:-1] + (s.rounds[-1] + _SYMBOL[action],)
        return LeducState(s.cards, rounds)

    def returns(self, s: LeducState) -> tuple[float, float]:
        contrib = _contributions(s.rounds)
        h = s.rounds[-1]
        if h.endswith("f"):
            folder = (len(h) - 1) % 2
            loss = float(contrib[folder])
            return (-loss, loss) if folder == 0 else (loss, -loss)
        ranks = [c // 2 for c in s.cards]
        r0, r1, pub = ranks
        if r0 == pub:
            winner = 0
        elif r1 == pub:
            winner = 1
        elif r0 != r1:
            winner = 0 if r0 > r1 else 1
        else:
            return (0.0, 0.0)
        # Both players have matched bets at showdown, so the winner nets
        # the loser's contribution.
        win = float(contrib[1 - winner])
        return (win, -win) if winner == 0 else (-win, win)

    def infoset_key(self, s: LeducState) -> str:
        player = self.current_player(s)
        private = RANK_NAMES[s.cards[player] // 2]
        public = RANK_NAMES[s.cards[2] // 2] if len(s.cards) == 3 else ""
        return f"{private}{public}:" + "/".join(s.rounds)

    def action_name(self, action: int) -> str:
        return {FOLD: "fold", CALL: "call", RAISE: "raise"}[action]

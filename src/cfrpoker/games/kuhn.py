"""Kuhn poker (Kuhn, 1950).

Deck {J, Q, K} (encoded 0, 1, 2). Each player antes 1 and receives one card.
One betting round, bet size 1. Player 0 acts first.

Actions: PASS = 0 (check, or fold when facing a bet), BET = 1 (bet or call).

Betting sequences (p = pass, b = bet):
    pp   -> showdown, pot 2   (winner +1)
    bp   -> player 1 folds    (player 0 +1)
    bb   -> showdown, pot 4   (winner +2)
    pbp  -> player 0 folds    (player 1 +1)
    pbb  -> showdown, pot 4   (winner +2)

Known facts used as tests: 12 information sets (6 per player); the game value
for player 0 under any Nash equilibrium is -1/18.
"""

from __future__ import annotations

from dataclasses import dataclass

from .base import CHANCE, TERMINAL, Game

PASS, BET = 0, 1
CARD_NAMES = "JQK"
_TERMINAL_HISTORIES = {"pp", "bp", "bb", "pbp", "pbb"}


@dataclass(frozen=True, slots=True)
class KuhnState:
    cards: tuple[int, ...] = ()  # cards dealt so far: (p0, p1)
    history: str = ""            # betting actions as 'p'/'b'


class KuhnPoker(Game):
    name = "kuhn"

    def initial_state(self) -> KuhnState:
        return KuhnState()

    def current_player(self, s: KuhnState) -> int:
        if len(s.cards) < 2:
            return CHANCE
        if s.history in _TERMINAL_HISTORIES:
            return TERMINAL
        return len(s.history) % 2

    def legal_actions(self, s: KuhnState):
        return (PASS, BET)

    def chance_outcomes(self, s: KuhnState):
        remaining = [c for c in range(3) if c not in s.cards]
        p = 1.0 / len(remaining)
        return [(c, p) for c in remaining]

    def apply(self, s: KuhnState, action: int) -> KuhnState:
        if len(s.cards) < 2:
            return KuhnState(s.cards + (action,), s.history)
        return KuhnState(s.cards, s.history + ("p" if action == PASS else "b"))

    def returns(self, s: KuhnState) -> tuple[float, float]:
        h = s.history
        if h == "bp":
            return (1.0, -1.0)
        if h == "pbp":
            return (-1.0, 1.0)
        stake = 1.0 if h == "pp" else 2.0
        winner = 0 if s.cards[0] > s.cards[1] else 1
        return (stake, -stake) if winner == 0 else (-stake, stake)

    def infoset_key(self, s: KuhnState) -> str:
        player = self.current_player(s)
        return f"{CARD_NAMES[s.cards[player]]}:{s.history}"

    def action_name(self, action: int) -> str:
        return "pass" if action == PASS else "bet"

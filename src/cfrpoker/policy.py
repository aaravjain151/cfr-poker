"""Tabular policies: one probability vector per information set.

A ``TabularPolicy`` maps ``infoset_key -> np.ndarray`` of action probabilities,
aligned with ``game.legal_actions(state)`` at that information set. A single
policy object holds BOTH players' strategies (their infoset keys never clash
because each key belongs to exactly one acting player).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .games.base import CHANCE, TERMINAL, Game


@dataclass
class InfosetInfo:
    player: int
    actions: tuple[int, ...]


def enumerate_infosets(game: Game) -> dict[str, InfosetInfo]:
    """Walk the full game tree and return every information set.

    Raises ``AssertionError`` if two histories in one infoset disagree on the
    acting player or legal actions (that would mean a broken infoset_key).
    """
    infosets: dict[str, InfosetInfo] = {}
    stack = [game.initial_state()]
    while stack:
        s = stack.pop()
        p = game.current_player(s)
        if p == TERMINAL:
            continue
        if p == CHANCE:
            stack.extend(game.apply(s, o) for o, _ in game.chance_outcomes(s))
            continue
        key = game.infoset_key(s)
        actions = tuple(game.legal_actions(s))
        info = infosets.get(key)
        if info is None:
            infosets[key] = InfosetInfo(p, actions)
        else:
            assert info.player == p and info.actions == actions, (
                f"inconsistent infoset {key!r}: {info} vs player {p}, actions {actions}"
            )
        stack.extend(game.apply(s, a) for a in actions)
    return infosets


@dataclass
class TabularPolicy:
    game: Game
    probs: dict[str, np.ndarray] = field(default_factory=dict)

    @classmethod
    def uniform(cls, game: Game) -> "TabularPolicy":
        infosets = enumerate_infosets(game)
        return cls(game, {k: np.full(len(i.actions), 1.0 / len(i.actions))
                          for k, i in infosets.items()})

    def action_probs(self, state) -> np.ndarray:
        """Probabilities over ``game.legal_actions(state)``."""
        return self.probs[self.game.infoset_key(state)]

    def set(self, key: str, probs) -> None:
        p = np.asarray(probs, dtype=float)
        assert np.all(p >= -1e-12) and abs(p.sum() - 1.0) < 1e-9, f"bad probs at {key}: {p}"
        self.probs[key] = p

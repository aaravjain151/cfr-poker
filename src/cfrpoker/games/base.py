"""Shared interface for finite two-player zero-sum extensive-form games.

Every algorithm and evaluator in this project talks to games ONLY through
this interface, so adding a new game never requires touching algorithm code.

Conventions
-----------
* Players are 0 and 1. Chance is ``CHANCE`` (-1). Terminal states report
  ``TERMINAL`` (-2) as their current player.
* Actions are small ints. ``legal_actions(state)`` returns them in a fixed,
  deterministic order; tabular policies store probabilities in that order.
* States are immutable and hashable, so they can be used as memo keys.
* ``returns(state)`` gives player 0's and player 1's net chip winnings; the
  game is zero-sum, so they always sum to 0.
* ``infoset_key(state)`` is a string that is identical for every history the
  acting player cannot tell apart (perfect recall). Two histories with the
  same key MUST have the same legal actions.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Hashable, Sequence

CHANCE = -1
TERMINAL = -2


class Game(ABC):
    """Abstract finite two-player zero-sum game with imperfect information."""

    name: str = "game"
    num_players: int = 2

    @abstractmethod
    def initial_state(self) -> Hashable:
        """Root of the game tree (usually a chance node that deals cards)."""

    @abstractmethod
    def current_player(self, state) -> int:
        """0, 1, CHANCE or TERMINAL."""

    def is_terminal(self, state) -> bool:
        return self.current_player(state) == TERMINAL

    def is_chance(self, state) -> bool:
        return self.current_player(state) == CHANCE

    @abstractmethod
    def legal_actions(self, state) -> Sequence[int]:
        """Legal player actions at a decision node, in canonical order."""

    @abstractmethod
    def chance_outcomes(self, state) -> Sequence[tuple[int, float]]:
        """(outcome, probability) pairs at a chance node; probs sum to 1."""

    @abstractmethod
    def apply(self, state, action: int):
        """Return the child state reached by ``action`` (or chance outcome)."""

    @abstractmethod
    def returns(self, state) -> tuple[float, float]:
        """Net payoffs (player 0, player 1) at a terminal state."""

    @abstractmethod
    def infoset_key(self, state) -> str:
        """Information-set identifier for the player to act at ``state``."""

    def action_name(self, action: int) -> str:
        return str(action)

from .base import CHANCE, TERMINAL, Game
from .kuhn import KuhnPoker
from .leduc import LeducHoldem

GAMES = {"kuhn": KuhnPoker, "leduc": LeducHoldem}


def load_game(name: str) -> Game:
    """Instantiate a game by name ("kuhn" or "leduc")."""
    try:
        return GAMES[name]()
    except KeyError:
        raise ValueError(f"unknown game {name!r}; choose from {sorted(GAMES)}") from None


__all__ = ["CHANCE", "TERMINAL", "Game", "KuhnPoker", "LeducHoldem", "GAMES", "load_game"]

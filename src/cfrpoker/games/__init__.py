from .base import CHANCE, TERMINAL, Game
from .kuhn import KuhnPoker
from .leduc import LeducHoldem
from .pushfold import PushFoldHoldem

# "pushfold" = heads-up NL Hold'em shove/fold at the default 10 bb stack;
# use PushFoldHoldem(stack_bb=...) directly for other stacks.
GAMES = {"kuhn": KuhnPoker, "leduc": LeducHoldem, "pushfold": PushFoldHoldem}


def load_game(name: str) -> Game:
    """Instantiate a game by name ("kuhn", "leduc" or "pushfold")."""
    try:
        return GAMES[name]()
    except KeyError:
        raise ValueError(f"unknown game {name!r}; choose from {sorted(GAMES)}") from None


__all__ = ["CHANCE", "TERMINAL", "Game", "KuhnPoker", "LeducHoldem", "PushFoldHoldem",
           "GAMES", "load_game"]

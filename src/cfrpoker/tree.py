"""Compile a ``Game`` into a flat, index-based game tree.

Solvers walk this structure instead of calling the ``Game`` interface on every
node: no state objects are created and no infoset strings are built during
training, which makes pure-Python CFR several times faster. The tree is built
ONLY through the public ``Game`` interface, so every game gets it for free.

Node arrays (indexed by node id, root = 0, preorder):
    player[n]        0 or 1, CHANCE (-1) or TERMINAL (-2)
    infoset[n]       infoset index at decision nodes, else -1
    children[n]      child node ids, aligned with legal actions / chance outcomes
    chance_probs[n]  outcome probabilities at chance nodes, else ()
    utility[n]       player-0 payoff at terminal nodes, else 0.0

Infoset arrays (indexed by infoset id):
    infoset_keys[i]     the game's infoset_key string
    infoset_player[i]   acting player
    infoset_actions[i]  legal action ids, in canonical order
"""

from __future__ import annotations

from dataclasses import dataclass, field
from .games.base import CHANCE, TERMINAL, Game


@dataclass
class GameTree:
    game: Game
    player: list[int] = field(default_factory=list)
    infoset: list[int] = field(default_factory=list)
    children: list[tuple[int, ...]] = field(default_factory=list)
    chance_probs: list[tuple[float, ...]] = field(default_factory=list)
    utility: list[float] = field(default_factory=list)
    infoset_keys: list[str] = field(default_factory=list)
    infoset_player: list[int] = field(default_factory=list)
    infoset_actions: list[tuple[int, ...]] = field(default_factory=list)

    @property
    def num_nodes(self) -> int:
        return len(self.player)

    @property
    def num_infosets(self) -> int:
        return len(self.infoset_keys)

    def infoset_index(self, key: str) -> int:
        return self._key_to_index[key]


def _build(game: Game) -> GameTree:
    tree = GameTree(game)
    key_to_index: dict[str, int] = {}

    def add(state) -> int:
        n = tree.num_nodes
        p = game.current_player(state)
        tree.player.append(p)
        tree.infoset.append(-1)
        tree.children.append(())
        tree.chance_probs.append(())
        tree.utility.append(0.0)
        if p == TERMINAL:
            tree.utility[n] = float(game.returns(state)[0])
            return n
        if p == CHANCE:
            outcomes = game.chance_outcomes(state)
            tree.chance_probs[n] = tuple(prob for _, prob in outcomes)
            tree.children[n] = tuple(add(game.apply(state, o)) for o, _ in outcomes)
            return n
        key = game.infoset_key(state)
        actions = tuple(game.legal_actions(state))
        i = key_to_index.get(key)
        if i is None:
            i = key_to_index[key] = len(tree.infoset_keys)
            tree.infoset_keys.append(key)
            tree.infoset_player.append(p)
            tree.infoset_actions.append(actions)
        tree.infoset[n] = i
        tree.children[n] = tuple(add(game.apply(state, a)) for a in actions)
        return n

    add(game.initial_state())
    tree._key_to_index = key_to_index
    return tree


_TREES: dict[tuple, GameTree] = {}


def compile_tree(game: Game) -> GameTree:
    """Return the (cached) compiled tree for ``game``.

    Trees are cached per game class plus the game's optional ``cache_key``
    attribute, which games with constructor parameters (e.g. the push/fold stack
    size) must set so that differently parameterized instances never share a tree.
    """
    key = (type(game), getattr(game, "cache_key", None))
    tree = _TREES.get(key)
    if tree is None:
        tree = _TREES[key] = _build(game)
    return tree

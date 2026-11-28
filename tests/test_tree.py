"""The compiled tree must agree with the Game interface it was built from."""

import pytest

from cfrpoker.games import CHANCE, TERMINAL, load_game
from cfrpoker.policy import enumerate_infosets
from cfrpoker.tree import compile_tree


@pytest.mark.parametrize("name,nodes", [("kuhn", 58), ("leduc", 9457)])
def test_tree_shape(name, nodes):
    g = load_game(name)
    t = compile_tree(g)
    assert t.num_nodes == nodes
    assert t.num_infosets == len(enumerate_infosets(g))
    assert compile_tree(g) is t  # cached


@pytest.mark.parametrize("name", ["kuhn", "leduc"])
def test_tree_expected_value_matches_uniform(name):
    """Uniform-policy value computed on the tree equals the eval module's."""
    from cfrpoker.eval import expected_values
    from cfrpoker.policy import TabularPolicy

    g = load_game(name)
    t = compile_tree(g)

    def v(n):
        p = t.player[n]
        if p == TERMINAL:
            return t.utility[n]
        if p == CHANCE:
            return sum(pr * v(c) for pr, c in zip(t.chance_probs[n], t.children[n]))
        k = len(t.children[n])
        return sum(v(c) for c in t.children[n]) / k

    assert v(0) == pytest.approx(expected_values(g, TabularPolicy.uniform(g))[0])

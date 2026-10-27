"""Structural checks that every game engine must pass."""

import pytest

from cfrpoker.games import CHANCE, TERMINAL, load_game
from cfrpoker.games.leduc import CALL, FOLD, RAISE, LeducState
from cfrpoker.policy import enumerate_infosets


def all_states(game):
    stack = [game.initial_state()]
    while stack:
        s = stack.pop()
        yield s
        p = game.current_player(s)
        if p == CHANCE:
            stack.extend(game.apply(s, o) for o, _ in game.chance_outcomes(s))
        elif p != TERMINAL:
            stack.extend(game.apply(s, a) for a in game.legal_actions(s))


@pytest.mark.parametrize("name", ["kuhn", "leduc"])
def test_zero_sum_and_chance_probs(name):
    g = load_game(name)
    for s in all_states(g):
        p = g.current_player(s)
        if p == TERMINAL:
            r = g.returns(s)
            assert r[0] + r[1] == 0
        elif p == CHANCE:
            assert abs(sum(prob for _, prob in g.chance_outcomes(s)) - 1) < 1e-12


@pytest.mark.parametrize("name,count", [("kuhn", 12), ("leduc", 288)])
def test_infoset_count_and_consistency(name, count):
    # enumerate_infosets asserts legal actions agree within every infoset.
    assert len(enumerate_infosets(load_game(name))) == count


def test_kuhn_payoffs():
    g = load_game("kuhn")
    s = g.initial_state()
    s = g.apply(g.apply(s, 2), 0)          # p0: K, p1: J
    assert g.returns(g.apply(g.apply(s, 0), 0)) == (1, -1)   # pp showdown
    assert g.returns(g.apply(g.apply(s, 1), 1)) == (2, -2)   # bb showdown
    assert g.returns(g.apply(g.apply(s, 1), 0)) == (1, -1)   # bp: p1 folds
    pbp = g.apply(g.apply(g.apply(s, 0), 1), 0)
    assert g.returns(pbp) == (-1, 1)                          # p0 folds


def test_leduc_rules():
    g = load_game("leduc")
    s = g.apply(g.apply(g.initial_state(), 4), 0)   # p0: K, p1: J
    assert g.legal_actions(s) == (CALL, RAISE)       # no fold unless facing a raise
    r = g.apply(s, RAISE)
    assert g.legal_actions(r) == (FOLD, CALL, RAISE)
    rr = g.apply(r, RAISE)
    assert g.legal_actions(rr) == (FOLD, CALL)       # raise cap reached
    # p0 raises 2, p1 re-raises to 4, p0 folds: p0 loses ante 1 + 2.
    assert g.returns(g.apply(rr, FOLD)) == (-3, 3)
    # Check-check, public card J pairs p1: p1 wins p0's ante.
    cc = g.apply(g.apply(s, CALL), CALL)
    assert g.current_player(cc) == CHANCE
    pub = g.apply(cc, 1)                              # the other J
    end = g.apply(g.apply(pub, CALL), CALL)
    assert g.returns(end) == (-1, 1)
    # Round 2 raise is 4: r-c then r-c => each put in 1 + 2 + 4 = 7.
    s2 = LeducState(cards=(4, 0, 2), rounds=("rc", "rc"))
    assert g.returns(s2) == (7, -7)                   # K beats J, Q on board
    # Equal ranks split.
    assert g.returns(LeducState(cards=(4, 5, 0), rounds=("cc", "cc"))) == (0, 0)

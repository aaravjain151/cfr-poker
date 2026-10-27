"""Cross-check against OpenSpiel (dev-only dependency; skipped if absent)."""

import numpy as np
import pytest

from cfrpoker.games import CHANCE, TERMINAL, load_game
from cfrpoker.policy import TabularPolicy
from cfrpoker.eval import exploitability
from test_best_response import random_policy

# --------------------------------------------------------------------------
# OpenSpiel cross-check (dev-only dependency; skipped if not installed).
# Walks both game trees in lockstep with identical action ids, checking that
# players, legal actions, chance probabilities and payoffs agree, then
# compares exploitability for a random non-uniform policy.
# --------------------------------------------------------------------------
pyspiel = pytest.importorskip("pyspiel")
OS_NAMES = {"kuhn": "kuhn_poker", "leduc": "leduc_poker"}


def _lockstep(game, os_game, visit):
    stack = [(game.initial_state(), os_game.new_initial_state())]
    while stack:
        s, o = stack.pop()
        p = game.current_player(s)
        if p == TERMINAL:
            assert o.is_terminal()
            assert tuple(game.returns(s)) == pytest.approx(tuple(o.returns()))
            continue
        if p == CHANCE:
            assert o.is_chance_node()
            assert dict(game.chance_outcomes(s)) == pytest.approx(dict(o.chance_outcomes()))
            actions = [a for a, _ in game.chance_outcomes(s)]
        else:
            assert o.current_player() == p
            actions = list(game.legal_actions(s))
            assert actions == list(o.legal_actions())
            visit(s, o)
        for a in actions:
            stack.append((game.apply(s, a), o.child(a)))


@pytest.mark.parametrize("name", ["kuhn", "leduc"])
def test_matches_openspiel(name):
    from open_spiel.python import policy as os_policy
    from open_spiel.python.algorithms import exploitability as os_expl

    g, og = load_game(name), pyspiel.load_game(OS_NAMES[name])
    pol = random_policy(g, np.random.default_rng(42))
    os_pol = os_policy.TabularPolicy(og)

    def copy_probs(s, o):
        row = os_pol.policy_for_key(o.information_state_string())
        row[:] = 0
        for a, pr in zip(g.legal_actions(s), pol.action_probs(s)):
            row[a] = pr

    _lockstep(g, og, copy_probs)
    assert exploitability(g, pol) == pytest.approx(os_expl.exploitability(og, os_pol), abs=1e-10)

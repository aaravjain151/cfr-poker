"""Exploitability checks against closed-form Kuhn results and OpenSpiel."""

import numpy as np
import pytest

from cfrpoker.games import CHANCE, TERMINAL, load_game
from cfrpoker.policy import TabularPolicy, enumerate_infosets
from cfrpoker.eval import best_response, expected_values, exploitability


def kuhn_equilibrium(alpha: float) -> TabularPolicy:
    """Kuhn (1950) equilibrium family, alpha in [0, 1/3]. Actions: (pass, bet)."""
    g = load_game("kuhn")
    pol = TabularPolicy(g)
    t = 1 / 3
    for key, bet in {
        # player 0, first action
        "J:": alpha, "Q:": 0.0, "K:": 3 * alpha,
        # player 0, after check-bet: bet = call
        "J:pb": 0.0, "Q:pb": alpha + t, "K:pb": 1.0,
        # player 1, after check: bet; after bet: call
        "J:p": t, "Q:p": 0.0, "K:p": 1.0,
        "J:b": 0.0, "Q:b": t, "K:b": 1.0,
    }.items():
        pol.set(key, [1 - bet, bet])
    return pol


@pytest.mark.parametrize("alpha", [0.0, 1 / 6, 1 / 3])
def test_kuhn_equilibrium_value_and_zero_exploitability(alpha):
    g = load_game("kuhn")
    pol = kuhn_equilibrium(alpha)
    assert expected_values(g, pol)[0] == pytest.approx(-1 / 18)
    assert exploitability(g, pol) == pytest.approx(0.0, abs=1e-12)


def test_kuhn_perturbed_equilibrium_is_exploitable():
    g = load_game("kuhn")
    pol = kuhn_equilibrium(1 / 6)
    pol.set("Q:b", [0.0, 1.0])   # player 1 always calls with the Q: exploitable
    assert exploitability(g, pol) > 1e-3


@pytest.mark.parametrize("name,expected", [("kuhn", 0.4583333333333333),
                                           ("leduc", 2.373611111111111)])
def test_uniform_exploitability_matches_openspiel(name, expected):
    g = load_game(name)
    assert exploitability(g, TabularPolicy.uniform(g)) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("name", ["kuhn", "leduc"])
def test_best_response_dominates_on_path_value(name):
    g = load_game(name)
    rng = np.random.default_rng(0)
    pol = random_policy(g, rng)
    values = expected_values(g, pol)
    for i in range(2):
        assert best_response(g, pol, i)[0] >= values[i] - 1e-12


def random_policy(game, rng) -> TabularPolicy:
    pol = TabularPolicy(game)
    for key, info in enumerate_infosets(game).items():
        pol.set(key, rng.dirichlet(np.ones(len(info.actions))))
    return pol

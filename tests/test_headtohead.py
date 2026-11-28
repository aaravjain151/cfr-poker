"""Exact and simulated head-to-head evaluation."""

import numpy as np
import pytest

from cfrpoker.algorithms.baselines import BASELINES
from cfrpoker.eval import (exact_matchup, expected_values, matchup_matrix, seat_values,
                           simulate_matchup)
from cfrpoker.games import load_game
from cfrpoker.policy import TabularPolicy

from test_best_response import kuhn_equilibrium, random_policy

GAMES = ["kuhn", "leduc"]


def baselines(g):
    return {name: f(g) for name, f in BASELINES.items()}


@pytest.mark.parametrize("name", sorted(BASELINES))
def test_kuhn_nash_never_loses_to_a_baseline(name):
    g = load_game("kuhn")
    nash = kuhn_equilibrium(1 / 6)
    assert exact_matchup(g, nash, BASELINES[name](g)) >= -1e-12


def test_kuhn_nash_beats_exploitable_baselines():
    g = load_game("kuhn")
    nash = kuhn_equilibrium(1 / 6)
    assert exact_matchup(g, nash, BASELINES["random"](g)) == pytest.approx(5 / 36)
    assert exact_matchup(g, nash, BASELINES["always_call"](g)) == pytest.approx(1 / 6)


def test_self_play_matches_expected_values():
    """Same policy in both seats: seat values are v0 and v1 of expected_values."""
    for game_name in GAMES:
        g = load_game(game_name)
        pol = random_policy(g, np.random.default_rng(1))
        v0, v1 = expected_values(g, pol)
        s0, s1 = seat_values(g, pol, pol)
        assert s0 == pytest.approx(v0) and s1 == pytest.approx(v1)
        assert exact_matchup(g, pol, pol) == pytest.approx(0.0, abs=1e-12)
    g = load_game("kuhn")
    assert seat_values(g, kuhn_equilibrium(0.0), kuhn_equilibrium(0.0))[0] == pytest.approx(-1 / 18)


@pytest.mark.parametrize("game_name", GAMES)
def test_exact_matchup_antisymmetric(game_name):
    g = load_game(game_name)
    rng = np.random.default_rng(0)
    pols = list(baselines(g).values()) + [random_policy(g, rng), random_policy(g, rng)]
    for a in pols:
        for b in pols:
            assert exact_matchup(g, a, b) == pytest.approx(-exact_matchup(g, b, a), abs=1e-12)


@pytest.mark.parametrize("game_name", GAMES)
def test_matchup_matrix_antisymmetric(game_name):
    g = load_game(game_name)
    pols = baselines(g)
    names, m = matchup_matrix(g, pols)
    assert names == list(pols)
    assert m.shape == (4, 4)
    assert np.allclose(m, -m.T, atol=1e-12)
    assert np.all(np.diag(m) == 0)
    i, j = names.index("rule_based"), names.index("random")
    assert m[i, j] == pytest.approx(exact_matchup(g, pols["rule_based"], pols["random"]))


@pytest.mark.parametrize("game_name", GAMES)
def test_rule_based_beats_random(game_name):
    g = load_game(game_name)
    assert exact_matchup(g, BASELINES["rule_based"](g), BASELINES["random"](g)) > 0


@pytest.mark.parametrize("game_name,a,b", [
    ("kuhn", "rule_based", "random"),
    ("kuhn", "always_raise", "random"),
    ("leduc", "rule_based", "random"),
    ("leduc", "always_raise", "rule_based"),
])
def test_simulation_agrees_with_exact(game_name, a, b):
    g = load_game(game_name)
    pa, pb = BASELINES[a](g), BASELINES[b](g)
    exact = exact_matchup(g, pa, pb)
    mean, half = simulate_matchup(g, pa, pb, hands=20_000, rng=np.random.default_rng(0))
    assert half > 0
    assert abs(mean - exact) < 4 * half, (mean, half, exact)


def test_simulation_reproducible_and_seat_alternating():
    g = load_game("kuhn")
    a, b = BASELINES["always_raise"](g), kuhn_equilibrium(1 / 6)
    r1 = simulate_matchup(g, a, b, 1000, rng=3)
    r2 = simulate_matchup(g, a, b, 1000, rng=np.random.default_rng(3))
    assert r1 == r2
    # Kuhn always_raise vs Nash: -1/9 in BOTH seats, so any seat mix gives -1/9.
    mean, half = simulate_matchup(g, a, b, 20_000, rng=1)
    assert abs(mean - (-1 / 9)) < 4 * half


def test_bad_policy_shape_rejected():
    g = load_game("kuhn")
    bad = TabularPolicy(g, {k: np.array([1.0]) for k in kuhn_equilibrium(0).probs})
    with pytest.raises(ValueError):
        exact_matchup(g, bad, kuhn_equilibrium(0))

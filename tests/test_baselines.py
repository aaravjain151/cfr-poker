"""Fixed baseline policies and the self-play Q-learning baseline."""

import numpy as np
import pytest

from cfrpoker.algorithms import get_solver
from cfrpoker.algorithms.baselines import BASELINES, leduc_tier, rule_based
from cfrpoker.algorithms.qlearning import QLearningSolver
from cfrpoker.eval import exploitability
from cfrpoker.games import load_game
from cfrpoker.policy import enumerate_infosets

GAMES = ["kuhn", "leduc"]


def assert_full_valid_policy(game, pol):
    infosets = enumerate_infosets(game)
    assert set(pol.probs) == set(infosets)
    for key, info in infosets.items():
        p = pol.probs[key]
        assert p.shape == (len(info.actions),), key
        assert np.all(p >= 0) and p.sum() == pytest.approx(1.0), key


def act(pol, key):
    """Index of the (deterministic) action chosen at ``key``."""
    p = pol.probs[key]
    assert p.max() == 1.0, f"{key} not deterministic: {p}"
    return int(np.argmax(p))


# ---- fixed baselines --------------------------------------------------------
@pytest.mark.parametrize("game_name", GAMES)
@pytest.mark.parametrize("baseline", sorted(BASELINES))
def test_baselines_cover_all_infosets(game_name, baseline):
    g = load_game(game_name)
    assert_full_valid_policy(g, BASELINES[baseline](g))


def test_kuhn_fixed_baselines():
    g = load_game("kuhn")
    call, raise_ = BASELINES["always_call"](g), BASELINES["always_raise"](g)
    for c in "JQK":
        assert act(call, f"{c}:") == 0 and act(call, f"{c}:p") == 0      # check
        assert act(call, f"{c}:b") == 1 and act(call, f"{c}:pb") == 1    # call
        for h in ["", "p", "b", "pb"]:
            assert act(raise_, f"{c}:{h}") == 1                          # bet / call


def test_leduc_fixed_baselines():
    g = load_game("leduc")
    call, raise_ = BASELINES["always_call"](g), BASELINES["always_raise"](g)
    infosets = enumerate_infosets(g)
    for key, info in infosets.items():
        assert info.actions[act(call, key)] == 1
        expected = 2 if 2 in info.actions else 1
        assert info.actions[act(raise_, key)] == expected


@pytest.mark.parametrize("key,action", [
    ("K:", 1), ("K:p", 1), ("K:b", 1), ("K:pb", 1),
    ("Q:", 0), ("Q:p", 0), ("Q:b", 0), ("Q:pb", 0),
    ("J:", 0), ("J:p", 0), ("J:b", 0), ("J:pb", 0),
])
def test_kuhn_rule_based_table(key, action):
    assert act(rule_based(load_game("kuhn")), key) == action


@pytest.mark.parametrize("key,action", [
    # round 1: K raises (re-raises), calls when capped; Q calls; J check-folds
    ("K:", 2), ("K:r", 2), ("K:rr", 1), ("K:crr", 1),
    ("Q:", 1), ("Q:r", 1), ("Q:crr", 1),
    ("J:", 1), ("J:c", 1), ("J:r", 0), ("J:cr", 0),
    # round 2: pair raises; unpaired K / Q-on-J-board call; weak check-folds
    ("JJ:cc/", 2), ("QQ:rc/r", 2), ("KK:cc/rr", 1),
    ("KQ:cc/", 1), ("KQ:cc/r", 1), ("QJ:cc/r", 1),
    ("QK:cc/", 1), ("QK:cc/r", 0), ("JK:rc/cr", 0), ("JQ:cc/", 1),
])
def test_leduc_rule_based_table(key, action):
    g = load_game("leduc")
    pol = rule_based(g)
    legal = enumerate_infosets(g)[key].actions
    assert legal[act(pol, key)] == action


def test_leduc_tiers():
    assert [leduc_tier(k) for k in ["K:", "Q:", "J:"]] == ["strong", "medium", "weak"]
    assert leduc_tier("JJ:cc/") == "strong"
    assert leduc_tier("KJ:cc/") == "medium" and leduc_tier("QJ:cc/") == "medium"
    assert leduc_tier("QK:cc/") == "weak" and leduc_tier("JQ:cc/") == "weak"


@pytest.mark.parametrize("game_name", GAMES)
def test_baselines_are_exploitable(game_name):
    g = load_game(game_name)
    for f in BASELINES.values():
        assert exploitability(g, f(g)) > 0.1


# ---- Q-learning -------------------------------------------------------------
def test_qlearning_registered():
    assert get_solver("qlearning") is QLearningSolver
    assert QLearningSolver.name == "qlearning"


@pytest.mark.parametrize("game_name", GAMES)
def test_qlearning_policies_valid(game_name):
    g = load_game(game_name)
    s = QLearningSolver(g, seed=0, episodes_per_iter=50).run(20)
    assert s.episodes == 1000
    assert s.nodes_touched > 1000 * 4
    for pol in (s.current_policy(), s.average_policy()):
        assert_full_valid_policy(g, pol)


def test_qlearning_reproducible_by_seed():
    g = load_game("leduc")
    a = QLearningSolver(g, seed=7, episodes_per_iter=50).run(10)
    b = QLearningSolver(g, seed=7, episodes_per_iter=50).run(10)
    c = QLearningSolver(g, seed=8, episodes_per_iter=50).run(10)
    assert a.q == b.q and a.nodes_touched == b.nodes_touched
    assert all(np.array_equal(x, y) for x, y in zip(a.strategy_sum, b.strategy_sum))
    assert a.q != c.q


def test_qlearning_greedy_and_behavior_strategies():
    g = load_game("kuhn")
    s = QLearningSolver(g, seed=0, epsilon=0.3)
    i = s.tree.infoset_index("K:b")
    assert np.allclose(s.current_strategy(i), [0.5, 0.5])  # all-zero Q: tie
    s.q[i] = [-1.0, 2.0]
    assert np.allclose(s.current_strategy(i), [0.0, 1.0])
    assert np.allclose(s.behavior_strategy(i), [0.15, 0.85])


def test_qlearning_schedules():
    g = load_game("kuhn")
    s = QLearningSolver(g, epsilon=0.2, epsilon_decay=1e-3, epsilon_min=0.05,
                        alpha=0.5, alpha_decay=1e-3, episodes_per_iter=1000)
    assert s.epsilon == 0.2 and s.alpha == 0.5
    s.run(1)
    assert s.epsilon == pytest.approx(0.1) and s.alpha == pytest.approx(0.25)
    s.run(9)
    assert s.epsilon == 0.05  # floored


def test_qlearning_learns_dominant_kuhn_responses():
    """Facing a bet, K must call and J must fold no matter what: Q learns that."""
    g = load_game("kuhn")
    s = QLearningSolver(g, seed=0).run(100)
    for key in ("K:b", "K:pb"):
        q = s.q_values(key)
        assert q[1] > q[0]
    for key in ("J:b", "J:pb"):
        q = s.q_values(key)
        assert q[0] > q[1]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_qlearning_does_not_reach_equilibrium_on_kuhn(seed):
    """Naive self-play Q-learning plateaus far from Nash (CFR reaches < 1e-3).

    Observed at 1e5 hands (eps = alpha = 0.1): greedy 0.17-0.33, average
    0.10-0.13 chips/hand, and the average barely moves from 1e4 to 1e6 hands.
    """
    g = load_game("kuhn")
    s = QLearningSolver(g, seed=seed, episodes_per_iter=100).run(1000)  # 1e5 hands
    greedy = exploitability(g, s.current_policy())
    average = exploitability(g, s.average_policy())
    print(f"seed {seed}: greedy {greedy:.4f}, average {average:.4f}")
    assert greedy > 0.01
    assert average > 0.01

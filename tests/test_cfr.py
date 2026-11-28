"""Full-traversal solvers: CFR, CFR+, DCFR.

1. Kuhn: convergence to a Nash equilibrium (exploitability, game value -1/18,
   known equilibrium actions, player 1's unique equilibrium strategy).
2. Leduc: exploitability falls far below the uniform policy's 2.3736.
3. OpenSpiel cross-check (skipped per test if pyspiel is missing): these
   algorithms are deterministic, so after the same number of iterations our
   average policy must equal OpenSpiel's, both in exploitability and per infoset.
   Our Leduc infosets merge suits (288 vs OpenSpiel's 936); by suit symmetry the
   iterates are still identical, which these tests verify.
"""

import numpy as np
import pytest

from cfrpoker.algorithms import get_solver
from cfrpoker.algorithms.cfr import CFRSolver
from cfrpoker.algorithms.cfr_plus import CFRPlusSolver
from cfrpoker.algorithms.dcfr import DCFRSolver
from cfrpoker.eval import exploitability, expected_values
from cfrpoker.games import CHANCE, TERMINAL, load_game

KUHN_UNIFORM, LEDUC_UNIFORM = 0.4583333333333333, 2.373611111111111

# name -> (constructor, iterations, exploitability bound) on Kuhn
KUHN_RUNS = {
    "cfr": (CFRSolver, 2000, 1e-3),
    "cfr_plus": (CFRPlusSolver, 1000, 2e-4),
    "dcfr": (DCFRSolver, 1000, 3e-4),
}


@pytest.fixture(scope="module")
def kuhn_solved():
    g = load_game("kuhn")
    return {name: (g, cls(g).run(iters)) for name, (cls, iters, _) in KUHN_RUNS.items()}


@pytest.mark.parametrize("name", list(KUHN_RUNS))
def test_registry_names(name):
    cls = get_solver(name)
    assert cls is KUHN_RUNS[name][0] and cls.name == name


@pytest.mark.parametrize("name", list(KUHN_RUNS))
def test_kuhn_converges(kuhn_solved, name):
    g, solver = kuhn_solved[name]
    pol = solver.average_policy()
    assert exploitability(g, pol) < KUHN_RUNS[name][2]
    assert expected_values(g, pol)[0] == pytest.approx(-1 / 18, abs=1e-3)
    # Kuhn actions: 0 = pass/fold, 1 = bet/call.
    assert pol.probs["K:b"][1] > 0.99      # K always calls a bet
    assert pol.probs["J:b"][0] > 0.99      # J always folds to a bet
    # Player 1's equilibrium strategy is unique: bluff J 1/3 after a check,
    # call with Q 1/3 facing a bet, always bet K after a check.
    assert pol.probs["J:p"][1] == pytest.approx(1 / 3, abs=0.02)
    assert pol.probs["Q:b"][1] == pytest.approx(1 / 3, abs=0.02)
    assert pol.probs["K:p"][1] > 0.99


def test_kuhn_exploitability_decreases():
    g = load_game("kuhn")
    for cls in (CFRSolver, CFRPlusSolver, DCFRSolver):
        s = cls(g)
        e = [exploitability(g, s.run(n - s.iterations).average_policy()) for n in (1, 10, 100)]
        assert KUHN_UNIFORM > e[1] > e[2], (cls.name, e)


def test_simultaneous_cfr_converges():
    g = load_game("kuhn")
    s = CFRSolver(g, alternating=False).run(2000)
    assert exploitability(g, s.average_policy()) < 1e-2    # ~5.3e-3; slower than alternating


def test_nodes_touched_counts_tree_walks():
    g = load_game("kuhn")
    n = CFRSolver(g).tree.num_nodes                       # 58
    assert CFRSolver(g).run(1).nodes_touched == 2 * n     # alternating: one walk per player
    assert CFRSolver(g, alternating=False).run(1).nodes_touched == n


def test_cfr_plus_regrets_nonnegative_and_delay():
    g = load_game("kuhn")
    s = CFRPlusSolver(g).run(50)
    assert all((r >= 0).all() for r in s.regret_sum)
    d = CFRPlusSolver(g, delay=5).run(5)                   # weights max(t-5, 0) = 0 so far
    assert all((x == 0).all() for x in d.strategy_sum)
    d.run(100)
    assert exploitability(g, d.average_policy()) < 0.01


@pytest.mark.parametrize("cls,bound", [(CFRSolver, 0.15), (CFRPlusSolver, 0.03), (DCFRSolver, 0.02)])
def test_leduc_exploitability_drops(cls, bound):
    g = load_game("leduc")
    s = cls(g).run(100)
    assert exploitability(g, s.average_policy()) < bound < LEDUC_UNIFORM


# --------------------------------------------------------------------------
# OpenSpiel cross-check. importorskip is per test (not module level) so the
# tests above still run when OpenSpiel is absent.
# --------------------------------------------------------------------------
OS_NAMES = {"kuhn": "kuhn_poker", "leduc": "leduc_poker"}


def _configs():
    from open_spiel.python.algorithms import cfr as oscfr
    from open_spiel.python.algorithms import discounted_cfr as osdcfr

    return {
        "cfr": (lambda g: CFRSolver(g), oscfr.CFRSolver),
        "cfr_simultaneous": (
            lambda g: CFRSolver(g, alternating=False),
            lambda og: oscfr._CFRSolver(og, alternating_updates=False,
                                        linear_averaging=False, regret_matching_plus=False)),
        "cfr_plus": (lambda g: CFRPlusSolver(g), oscfr.CFRPlusSolver),
        "dcfr": (lambda g: DCFRSolver(g), osdcfr.DCFRSolver),
        "lcfr": (lambda g: DCFRSolver(g, alpha=1, beta=1, gamma=1), osdcfr.LCFRSolver),
    }


def _max_policy_diff(game, og, ours, os_pol) -> float:
    """Max |our prob - OpenSpiel prob| over every decision state of the tree."""
    worst = 0.0
    stack = [(game.initial_state(), og.new_initial_state())]
    while stack:
        s, o = stack.pop()
        p = game.current_player(s)
        if p == TERMINAL:
            continue
        if p == CHANCE:
            actions = [a for a, _ in game.chance_outcomes(s)]
        else:
            actions = list(game.legal_actions(s))
            row = os_pol.policy_for_key(o.information_state_string())
            worst = max(worst, float(np.max(np.abs(ours.probs[game.infoset_key(s)] - row[actions]))))
        stack.extend((game.apply(s, a), o.child(a)) for a in actions)
    return worst


def _crosscheck(name, config, iterations, checkpoints):
    pyspiel = pytest.importorskip("pyspiel")
    from open_spiel.python.algorithms import exploitability as os_expl

    g, og = load_game(name), pyspiel.load_game(OS_NAMES[name])
    make_ours, make_theirs = _configs()[config]
    ours, theirs = make_ours(g), make_theirs(og)
    for it in range(1, iterations + 1):
        ours.iterate()
        theirs.evaluate_and_update_policy()
        if it in checkpoints:
            e_ours = exploitability(g, ours.average_policy())
            e_theirs = os_expl.exploitability(og, theirs.average_policy())
            assert e_ours == pytest.approx(e_theirs, abs=1e-9), (config, it)
    assert _max_policy_diff(g, og, ours.average_policy(), theirs.average_policy()) < 1e-9
    assert _max_policy_diff(g, og, ours.current_policy(), theirs.current_policy()) < 1e-9


@pytest.mark.parametrize("config", ["cfr", "cfr_simultaneous", "cfr_plus", "dcfr", "lcfr"])
def test_matches_openspiel_kuhn(config):
    _crosscheck("kuhn", config, 200, {1, 2, 3, 10, 50, 100, 200})


@pytest.mark.parametrize("config", ["cfr", "cfr_simultaneous", "cfr_plus", "dcfr"])
def test_matches_openspiel_leduc(config):
    _crosscheck("leduc", config, 8, {1, 3, 8})

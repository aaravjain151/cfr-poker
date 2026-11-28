"""Monte Carlo CFR: external sampling (mccfr_es) and outcome sampling (mccfr_os).

Thresholds were measured over seeds 0..4 and set with a >= 2x margin over the
worst seed (see the comments next to each budget).
"""

import copy
import pickle

import numpy as np
import pytest

from cfrpoker.algorithms import get_solver
from cfrpoker.algorithms.mccfr import ExternalSamplingMCCFR, OutcomeSamplingMCCFR
from cfrpoker.eval.best_response import expected_values, exploitability
from cfrpoker.games import load_game

KUHN_VALUE = -1.0 / 18.0
UNIFORM_LEDUC_EXPL = 2.373611111111111
METHODS = ["mccfr_es", "mccfr_os"]
SEEDS = range(5)


def _avg_tables(solver):
    return [s.copy() for s in solver.strategy_sum]


# ---- plumbing ---------------------------------------------------------------

def test_registry_names():
    assert get_solver("mccfr_es") is ExternalSamplingMCCFR
    assert get_solver("mccfr_os") is OutcomeSamplingMCCFR
    assert ExternalSamplingMCCFR.name == "mccfr_es"
    assert OutcomeSamplingMCCFR.name == "mccfr_os"
    assert OutcomeSamplingMCCFR(load_game("kuhn")).epsilon == 0.6


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("game_name", ["kuhn", "leduc"])
def test_same_seed_reproducible_different_seed_differs(method, game_name):
    game = load_game(game_name)
    cls = get_solver(method)
    a = cls(game, seed=7).run(300)
    b = cls(game, seed=7).run(300)
    c = cls(game, seed=8).run(300)
    pa, pb, pc = a.average_policy(), b.average_policy(), c.average_policy()
    assert all(np.array_equal(pa.probs[k], pb.probs[k]) for k in pa.probs)
    assert a.nodes_touched == b.nodes_touched
    assert any(not np.allclose(pa.probs[k], pc.probs[k]) for k in pa.probs)


@pytest.mark.parametrize("method", METHODS)
def test_nodes_touched_and_tables(method):
    game = load_game("leduc")
    s = get_solver(method)(game, seed=0)
    assert s.nodes_touched == 0
    s.run(50)
    n = s.tree.num_nodes
    # each traversal visits at least the root..terminal path (>= 3 nodes) and
    # far fewer than the 9,457 nodes of a full CFR pass
    assert 2 * 3 * 50 <= s.nodes_touched < 50 * n
    # numpy snapshots line up with the infoset action lists
    for i, acts in enumerate(s.tree.infoset_actions):
        assert s.regret_sum[i].shape == (len(acts),)
        assert s.strategy_sum[i].shape == (len(acts),)
        assert np.all(s.strategy_sum[i] >= 0)
        assert s.current_strategy(i).sum() == pytest.approx(1.0)
        assert s.average_strategy(i).sum() == pytest.approx(1.0)


@pytest.mark.parametrize("method", METHODS)
def test_copy_and_pickle_continue_identically(method):
    s = get_solver(method)(load_game("kuhn"), seed=3).run(100)
    clones = [copy.deepcopy(s), pickle.loads(pickle.dumps(s))]
    s.run(100)
    for c in clones:
        c.run(100)
        assert all(np.array_equal(x, y) for x, y in zip(_avg_tables(s), _avg_tables(c)))


def test_epsilon_must_be_positive():
    with pytest.raises(AssertionError):
        OutcomeSamplingMCCFR(load_game("kuhn"), epsilon=0.0)


# ---- convergence ------------------------------------------------------------

# Measured worst case over seeds 0..4 (exploitability / |v0 - (-1/18)|):
#   ES, 50k iters:  0.0045 / 0.0002     (~0.4 s per seed)
#   OS, 100k iters: 0.0088 / 0.0014     (~0.7 s per seed)
KUHN_BUDGET = {"mccfr_es": (50_000, 0.012, 0.002),
               "mccfr_os": (100_000, 0.025, 0.006)}


@pytest.mark.parametrize("method", METHODS)
def test_kuhn_converges(method):
    game = load_game("kuhn")
    iters, max_expl, value_tol = KUHN_BUDGET[method]
    for seed in SEEDS:
        pol = get_solver(method)(game, seed=seed).run(iters).average_policy()
        assert exploitability(game, pol) < max_expl, f"seed {seed}"
        assert expected_values(game, pol)[0] == pytest.approx(KUHN_VALUE, abs=value_tol)
        # equilibrium facts that hold in every Kuhn Nash equilibrium
        assert pol.probs["K:b"][1] > 0.97, f"K facing a bet must call (seed {seed})"
        assert pol.probs["J:b"][0] > 0.97, f"J facing a bet must fold (seed {seed})"


# Measured over seeds 0..4 (uniform policy: 2.37):
#   ES, 5k iters:  0.17 .. 0.28   (~0.15 s per seed)
#   OS, 40k iters: 0.43 .. 0.59   (~0.5 s per seed)
LEDUC_BUDGET = {"mccfr_es": (5_000, 0.6), "mccfr_os": (40_000, 1.1)}


@pytest.mark.parametrize("method", METHODS)
def test_leduc_exploitability_drops(method):
    game = load_game("leduc")
    iters, max_expl = LEDUC_BUDGET[method]
    for seed in range(2):
        s = get_solver(method)(game, seed=seed)
        e_early = exploitability(game, s.run(iters // 10).average_policy())
        e_late = exploitability(game, s.run(iters - iters // 10).average_policy())
        assert e_late < max_expl < UNIFORM_LEDUC_EXPL, f"seed {seed}: {e_late}"
        assert e_late < e_early


# ---- optional: OpenSpiel cross-check ----------------------------------------

def test_same_order_of_magnitude_as_openspiel():
    """Same iteration count, mean over 3 seeds: the RNGs differ, so only the
    scale can match. (Leduc is NOT compared: our Leduc merges suit-isomorphic
    infosets (288 vs OpenSpiel's 936), which makes sampling methods converge
    noticeably faster per iteration.)"""
    pyspiel = pytest.importorskip("pyspiel")
    from open_spiel.python.algorithms import exploitability as os_expl
    from open_spiel.python.algorithms import external_sampling_mccfr as os_es
    from open_spiel.python.algorithms import outcome_sampling_mccfr as os_os

    iters, seeds = 3_000, range(3)
    sgame, game = pyspiel.load_game("kuhn_poker"), load_game("kuhn")
    for method, ref_cls in [("mccfr_es", os_es.ExternalSamplingSolver),
                            ("mccfr_os", os_os.OutcomeSamplingSolver)]:
        theirs = []
        for seed in seeds:
            np.random.seed(seed)  # OpenSpiel's Python MCCFR uses the global RNG
            ref = ref_cls(sgame)
            for _ in range(iters):
                ref.iteration()
            theirs.append(os_expl.exploitability(sgame, ref.average_policy()))
        ours = [exploitability(game, get_solver(method)(game, seed=s).run(iters).average_policy())
                for s in seeds]
        ratio = np.mean(ours) / np.mean(theirs)
        assert 0.25 < ratio < 4.0, f"{method}: ours {np.mean(ours):.4f} vs OpenSpiel {np.mean(theirs):.4f}"

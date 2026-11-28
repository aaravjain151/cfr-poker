"""Flop Hold'em: rules, evaluator, abstraction, sampled MCCFR, simulation.

The Leduc/Kuhn checks validate SampledMCCFR (the solver used for Hold'em)
against the tree-based ExternalSamplingMCCFR and the exact best-response
evaluator: with the same seed both solvers consume the same random numbers
until their uniform buffers are first refilled, so their average policies must
be IDENTICAL up to that point; afterwards exploitability must stay comparable.
"""

import itertools

import numpy as np
import pytest

from cfrpoker.algorithms.mccfr import ExternalSamplingMCCFR
from cfrpoker.eval.best_response import expected_values, exploitability
from cfrpoker.games import load_game
from cfrpoker.games.base import TERMINAL
from cfrpoker.holdem import cards as C
from cfrpoker.holdem import abstraction as A
from cfrpoker.holdem.flop_holdem import (CALL, FOLD, RAISE, TREE, FlopHoldem, sample_raw_deals,
                                         terminal_u0)
from cfrpoker.holdem.mccfr_sampled import GameSampler, SampledMCCFR, tabular_average_policy
from cfrpoker.holdem.players import AlwaysCall, RandomPlayer, RuleBased, StrategyPlayer
from cfrpoker.holdem.simulate import duplicate_match


# ---- evaluator ----------------------------------------------------------------

def _v(text):
    return int(C.evaluate7(np.array([C.parse_cards(text)]))[0])


def test_hand_order_examples():
    assert C.category(_v("AsKsQsJsTs2d3c")) == C.STRAIGHT_FLUSH
    assert C.category(_v("As2s3s4s5s9d9c")) == C.STRAIGHT_FLUSH            # steel wheel
    assert C.category(_v("Ah2d3c4s5hKdKc")) == C.PAIR + 3                 # wheel straight
    assert _v("AhAdAcKsKd2c3c") > _v("AhKhQh9h2hKdKc")                   # boat > flush
    assert _v("AhKhQh9h2h3d4c") > _v("TsJdQcKhAd2c3d")                   # flush > straight
    assert C.category(_v("AhKhQh9h2h3d4c")) == C.FLUSH
    assert _v("6h7h8h9hTh2c3c") > _v("5h6h7h8h9h2c3c")
    assert _v("AsAd7c7d5h5s2c") == _v("AhAc7h7s5d5c3d")                   # AA77 + 5 kicker: split
    assert _v("2c2d2h2sAdKdQd") > _v("AcAdAhKsKdQcJc")                    # quads > boat


def test_evaluator_matches_phevaluator():
    ph = pytest.importorskip("phevaluator")
    rng = np.random.default_rng(7)
    cards = np.argsort(rng.random((20_000, 52)), axis=1)[:, :7]
    mine = C.evaluate7(cards)
    theirs = np.array([ph.evaluate_cards(*[C.card_str(c) for c in row]) for row in cards])  # lower = better
    order = np.argsort(mine, kind="stable")
    assert np.all(np.diff(theirs[order]) <= 0)
    assert len(np.unique(mine)) == len(np.unique(theirs))


def test_classes_and_flops():
    assert C.CLASS_COMBOS.sum() == 1326
    assert C.class_label(C.hand_class(48, 49)) == "AA"
    assert C.class_label(C.hand_class(C.parse_cards("7h")[0], C.parse_cards("2d")[0])) == "72o"
    canon, iso, perm = C.canonical_flops()
    assert len(canon) == 1755 and np.bincount(iso).sum() == 22100
    f = C.FLOPS[[0, 777, 22099]]
    assert list(C.flop_index(f[:, 2], f[:, 0], f[:, 1])) == [0, 777, 22099]


# ---- abstraction --------------------------------------------------------------

def test_flop_ehs_matches_bruteforce():
    flop = C.parse_cards("KhKd7s")                 # paired board: blockers and trips matter
    ehs = A.flop_ehs(flop)
    for h in ("7h7c", "2c3c"):
        hole = C.parse_cards(h)
        assert ehs[C.COMBO_INDEX[hole[0], hole[1]]] == pytest.approx(A.flop_ehs_bruteforce(hole, flop), abs=1e-12)
    assert np.isnan(ehs).sum() == 1326 - 1176


def test_tables_lookup_is_suit_invariant():
    t = A.load_tables()
    rng = np.random.default_rng(3)
    cards = np.argsort(rng.random((2000, 52)), axis=1)[:, :5]
    e1 = A.lookup_ehs(t, *cards.T)
    perm = np.array([2, 0, 3, 1])
    pc = 4 * (cards // 4) + perm[cards % 4]
    e2 = A.lookup_ehs(t, *pc.T)
    assert np.all(e1 > 0) and np.array_equal(e1, e2)
    # spot check against the exact enumeration
    k = 5
    direct = A.flop_ehs(cards[k, 2:5])[C.COMBO_INDEX[cards[k, 0], cards[k, 1]]]
    assert e1[k] == pytest.approx(direct, abs=1e-4)


def test_preflop_equity_known_values():
    eq = A.load_tables()["class_equity"]
    assert eq[C.class_index("AA")] == pytest.approx(0.8520, abs=1e-3)
    assert eq[C.class_index("72o")] == pytest.approx(0.3458, abs=1e-3)
    assert eq.argmax() == C.class_index("AA") and eq.argmin() == C.class_index("32o")


def test_preflop_equity_agrees_with_pushfold_table():
    path = A.ROOT / "data" / "holdem_equity_169.npz"
    if not path.exists():
        pytest.skip("push/fold equity table not built")
    z = np.load(path)
    vs_random = (z["counts"] * z["equity"]).sum(1) / z["counts"].sum(1)
    assert np.max(np.abs(vs_random - A.load_tables()["class_equity"])) < 3e-3


@pytest.mark.parametrize("k", [3, 8, 16, 169])
def test_preflop_buckets_monotone_and_balanced(k):
    ab = A.make_abstraction(k, 4)
    order = np.argsort(ab.class_equity)
    assert np.all(np.diff(ab.class_bucket[order]) >= 0)
    mass = np.bincount(ab.class_bucket, weights=C.CLASS_COMBOS, minlength=k)
    assert mass.min() > 0 and (k == 169 or mass.max() < 2.5 * 1326 / k)


def test_flop_buckets_monotone_and_equal_frequency():
    ab = A.make_abstraction(8, 8)
    d = sample_raw_deals(np.random.default_rng(0), 40_000)
    e = d["ehs"].ravel()
    b = ab.flop_bucket(e)
    order = np.argsort(e)
    assert np.all(np.diff(b[order]) >= 0)
    freq = np.bincount(b, minlength=8) / len(b)
    assert np.all(np.abs(freq - 1 / 8) < 0.01)


# ---- rules ----------------------------------------------------------------------

def test_betting_tree_shape_and_rules():
    T = TREE
    dec = T.decision_nodes
    assert T.num_nodes == 204 and len(dec) == 78
    assert sum(T.round[n] == 0 for n in dec) == 8
    assert T.player[0] == 0 and T.actions[0] == (FOLD, CALL, RAISE)
    limp = T.child[0][CALL]
    assert T.player[limp] == 1 and T.actions[limp] == (CALL, RAISE)        # BB option
    flop_root = T.child[limp][CALL]
    assert T.round[flop_root] == 1 and T.player[flop_root] == 1 and T.contrib[flop_root] == (2, 2)
    n = 0
    for _ in range(3):                                                     # r, r, r -> 4 bets: capped
        n = T.child[n][RAISE]
    assert T.contrib[n] == (8, 6) and RAISE not in T.actions[n]
    m = T.child[flop_root][RAISE]
    assert T.contrib[m] == (2, 6)                                          # flop bet = 4
    for k in range(T.num_nodes):
        if T.player[k] != TERMINAL:
            assert (FOLD in T.actions[k]) == (T.contrib[k][0] != T.contrib[k][1])
    assert max(max(c) for c in T.contrib) == 24


def test_payoffs_zero_sum():
    g = FlopHoldem(3, 3)
    for sd in (-1, 0, 1):
        ep = g.new_episode(np.random.default_rng(0))
        ep2 = type(ep)(g, ep.pre, ep.flop, sd)
        for n in range(TREE.num_nodes):
            if TREE.player[n] == TERMINAL:
                assert ep2.utility(n, 0) == -ep2.utility(n, 1) == terminal_u0(n, sd)
    assert terminal_u0(TREE.child[0][FOLD], 1) == -1.0                      # SB folds its blind
    assert terminal_u0(TREE.history.index("cc/cc"), 1) == 2.0           # limp, check, check-down


def test_showdown_result_matches_evaluator():
    d = sample_raw_deals(np.random.default_rng(5), 500)
    c = d["cards"]
    for k in range(50):
        v0 = C.evaluate7(np.array([list(c[k, 0:2]) + list(c[k, 4:9])]))[0]
        v1 = C.evaluate7(np.array([list(c[k, 2:4]) + list(c[k, 4:9])]))[0]
        assert d["sd"][k] == np.sign(v0 - v1)
    assert len(set(map(tuple, np.sort(c, axis=1)[:5]))) == 5 and all(len(set(r)) == 9 for r in c)


# ---- solver -----------------------------------------------------------------------

def test_sampled_equals_tree_mccfr_before_rng_refill():
    """Same seed, same random stream: identical average policies on Leduc."""
    g = load_game("leduc")
    s = SampledMCCFR(GameSampler(g), seed=11).run(300)
    m = ExternalSamplingMCCFR(g, seed=11).run(300)
    ps, pm = tabular_average_policy(s, g), m.average_policy()
    for key in pm.probs:
        assert np.allclose(ps.probs[key], pm.probs[key], atol=1e-12), key
    assert s.nodes_touched == m.nodes_touched


def test_sampled_mccfr_leduc_comparable_to_tree_mccfr():
    g = load_game("leduc")
    ratios = []
    for seed in range(3):
        s = SampledMCCFR(GameSampler(g), seed=seed)
        e_small = exploitability(g, tabular_average_policy(s.run(500), g))
        e_big = exploitability(g, tabular_average_policy(s.run(4500), g))
        m = ExternalSamplingMCCFR(g, seed=seed).run(5000)
        assert e_big < 0.5 * e_small
        ratios.append(e_big / exploitability(g, m.average_policy()))
    # measured: 1.08, 0.96, 1.43 (seeds 0..2)
    assert 0.6 < np.mean(ratios) < 1.6


def test_sampled_mccfr_kuhn_value():
    g = load_game("kuhn")
    s = SampledMCCFR(GameSampler(g), seed=0).run(10_000)
    pol = tabular_average_policy(s, g)
    assert exploitability(g, pol) < 0.03          # measured 0.0065 at 20k its
    assert expected_values(g, pol)[0] == pytest.approx(-1 / 18, abs=0.01)


@pytest.mark.parametrize("variant", [{"rm_plus": True}, {"linear": True}])
def test_variants_learn_on_kuhn(variant):
    g = load_game("kuhn")
    pol = tabular_average_policy(SampledMCCFR(GameSampler(g), seed=0, **variant).run(5000), g)
    assert exploitability(g, pol) < 0.05


def test_flop_holdem_training_reproducible():
    g = FlopHoldem(3, 3)
    a = SampledMCCFR(g, seed=4).run(300).average_array(g.num_infosets)
    b = SampledMCCFR(FlopHoldem(3, 3), seed=4).run(300).average_array(g.num_infosets)
    c = SampledMCCFR(FlopHoldem(3, 3), seed=5).run(300).average_array(g.num_infosets)
    assert np.array_equal(a, b, equal_nan=True) and not np.array_equal(a, c, equal_nan=True)
    rows = a[~np.isnan(a[:, 0])]
    sums = np.nansum(rows, axis=1)
    assert np.allclose(sums, 1.0, atol=1e-5)


def test_flop_holdem_learns_to_beat_baselines():
    g = FlopHoldem(3, 3)
    s = SampledMCCFR(g, seed=0).run(20_000)
    me = StrategyPlayer(s.average_array(g.num_infosets), 3, 3)
    for opp in (AlwaysCall(), RandomPlayer()):
        r = duplicate_match(me, opp, 3000, seed=1)
        assert r["chips_per_hand"] - r["ci95_chips"] > 0, (opp.name, r)
    # AA-class preflop bucket raises more than the weakest bucket when opening
    top = me.probs(0, 2)[2]
    bottom = me.probs(0, 0)[2]
    assert top > bottom


# ---- simulation ----------------------------------------------------------------------

def test_duplicate_self_match_is_exactly_zero():
    r = duplicate_match(AlwaysCall(), AlwaysCall(), 2000, seed=0)
    assert r["chips_per_hand"] == 0.0


def test_rule_based_beats_random():
    r = duplicate_match(RuleBased(), RandomPlayer(), 3000, seed=2)
    assert r["chips_per_hand"] - r["ci95_chips"] > 0
    r2 = duplicate_match(RuleBased(), RandomPlayer(), 3000, seed=2)
    assert r == {**r2, "seconds": r["seconds"]}                       # reproducible per seed

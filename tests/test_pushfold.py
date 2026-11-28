"""Heads-up push/fold Hold'em: rules, deal probabilities, equities, and a CFR+ solve."""

import itertools

import numpy as np
import pytest

from cfrpoker.algorithms.cfr_plus import CFRPlusSolver
from cfrpoker.eval import expected_values, exploitability
from cfrpoker.games import CHANCE, TERMINAL, load_game
from cfrpoker.games.pushfold import (
    CALL, CLASS_LABELS, FOLD, SHOVE, PushFoldHoldem, class_combos, combo_weighted_pct,
    grid_position, label_grid, label_to_class, load_equity_table, strategy_probs,
)
from cfrpoker.policy import TabularPolicy, enumerate_infosets
from cfrpoker.tree import compile_tree


@pytest.fixture(scope="module")
def game():
    return load_game("pushfold")


@pytest.fixture(scope="module")
def solved(game):
    """CFR+ average policy after 100 iterations at 10 bb (~15 s)."""
    solver = CFRPlusSolver(game).run(100)
    return solver.average_policy()


def _all_terminals(game):
    stack = [(game.initial_state(), 1.0)]
    while stack:
        s, p = stack.pop()
        cp = game.current_player(s)
        if cp == TERMINAL:
            yield s, p
        elif cp == CHANCE:
            stack.extend((game.apply(s, o), p * q) for o, q in game.chance_outcomes(s))
        else:
            stack.extend((game.apply(s, a), p) for a in game.legal_actions(s))


# ---- labels and chart layout ------------------------------------------------
def test_labels_and_grid():
    assert len(set(CLASS_LABELS)) == 169
    assert CLASS_LABELS[0] == "AA" and CLASS_LABELS[1] == "AKs" and CLASS_LABELS[13] == "AKo"
    assert CLASS_LABELS[168] == "22" and label_to_class("32o") == 13 * 12 + 11
    assert grid_position(label_to_class("AKs")) == (0, 1)      # suited above-right
    assert grid_position(label_to_class("AKo")) == (1, 0)      # offsuit below-left
    assert grid_position(label_to_class("TT")) == (4, 4)       # pairs on the diagonal
    assert label_grid()[12][11] == "32o"
    assert sum(class_combos(i) for i in range(169)) == 1326
    kinds = [lab[-1] if len(lab) == 3 else "p" for lab in CLASS_LABELS]
    assert (kinds.count("p"), kinds.count("s"), kinds.count("o")) == (13, 78, 78)


# ---- rules -----------------------------------------------------------------
def test_chance_probabilities_sum_to_one(game):
    root = game.initial_state()
    assert sum(q for _, q in game.chance_outcomes(root)) == pytest.approx(1.0, abs=1e-12)
    for a, _ in game.chance_outcomes(root):
        s = game.apply(root, a)
        assert sum(q for _, q in game.chance_outcomes(s)) == pytest.approx(1.0, abs=1e-12)
    total = sum(p for _, p in _all_terminals_by_deal(game))
    assert total == pytest.approx(1.0, abs=1e-12)


def _all_terminals_by_deal(game):
    root = game.initial_state()
    for a, qa in game.chance_outcomes(root):
        s = game.apply(root, a)
        for b, qb in game.chance_outcomes(s):
            yield (a, b), qa * qb


def test_zero_sum_and_payoffs(game):
    S = game.stack_bb
    n = 0
    for s, _ in _all_terminals(game):
        r = game.returns(s)
        assert r[0] + r[1] == 0.0
        if s.history == "f":
            assert r[0] == -0.5
        elif s.history == "sf":
            assert r[0] == 1.0
        else:
            assert r[0] == pytest.approx(game.equity[s.sb, s.bb] * 2 * S - S)
            assert -S <= r[0] <= S
        n += 1
    assert n == 169 * 169 * 3


def test_infosets(game):
    infosets = enumerate_infosets(game)
    assert len(infosets) == 338
    assert sum(1 for i in infosets.values() if i.player == 0) == 169
    assert infosets["SB:AKs"].actions == (FOLD, SHOVE)
    assert infosets["BB:AKs:shove"].player == 1
    assert compile_tree(game).num_infosets == 338


def test_tree_cache_is_per_stack(game):
    t10 = compile_tree(game)
    assert compile_tree(PushFoldHoldem(10.0)) is t10
    t5 = compile_tree(PushFoldHoldem(5.0))
    assert t5 is not t10
    assert max(t5.utility) <= 5.0 < max(t10.utility)


# ---- deal probabilities vs brute force ---------------------------------------
def _specific_combos(label):
    ranks = "23456789TJQKA"
    hi, lo = ranks.index(label[0]), ranks.index(label[1])
    cards = [(r, s) for r in range(13) for s in range(4)]
    out = []
    for c1, c2 in itertools.combinations(cards, 2):
        if sorted([c1[0], c2[0]]) != sorted([hi, lo]):
            continue
        suited = c1[1] == c2[1]
        if len(label) == 2 or (label[2] == "s") == suited:
            out.append({c1, c2})
    return out


@pytest.mark.parametrize("a,b,expected", [
    ("AA", "AA", 6), ("AA", "KK", 36), ("AKs", "AKs", 12), ("AKs", "AKo", 24),
    ("AA", "AKs", 12), ("72o", "AA", 72), ("AKo", "AQo", 12 * 9), ("T9s", "98o", None),
])
def test_deal_probability_brute_force(game, a, b, expected):
    xs, ys = _specific_combos(a), _specific_combos(b)
    assert len(xs) == class_combos(label_to_class(a))
    count = sum(1 for x in xs for y in ys if not x & y)
    if expected is not None:
        assert count == expected
    assert game.counts[label_to_class(a), label_to_class(b)] == count
    assert game.deal_probability(label_to_class(a), label_to_class(b)) == count / (1326 * 1225)


# ---- equity table ------------------------------------------------------------
@pytest.mark.parametrize("a,b,lo,hi", [
    ("AA", "KK", 0.81, 0.825), ("AKs", "QQ", 0.45, 0.47), ("72o", "AA", 0.11, 0.13),
    ("AKo", "22", 0.46, 0.485), ("AA", "AA", 0.5, 0.5), ("KK", "AKo", 0.68, 0.72),
])
def test_famous_equities(game, a, b, lo, hi):
    assert lo <= game.equity[label_to_class(a), label_to_class(b)] <= hi


def test_equity_table_consistency():
    t = load_equity_table()
    eq = t["equity"]
    assert np.allclose(eq + eq.T, 1.0, atol=1e-12)
    assert np.all(np.diag(eq) == 0.5)
    off = ~np.eye(169, dtype=bool)
    assert t["stderr"][off].max() <= 0.003


# ---- solving ---------------------------------------------------------------
def test_cfr_plus_solves_10bb(game, solved):
    assert exploitability(game, solved) < 3e-4


def test_equilibrium_sanity(game, solved):
    sb, bb = strategy_probs(solved)
    AA, K = label_to_class("AA"), label_to_class
    assert sb[AA] > 0.999 and bb[AA] > 0.999                 # AA always shoves and calls
    for strong in ("KK", "QQ", "AKs", "AKo", "A2o"):
        assert sb[K(strong)] > 0.999
    assert bb[K("72o")] < 1e-3 and bb[K("32o")] < 1e-3        # BB folds trash to a 10 bb shove
    assert bb[K("AKo")] > 0.999 and bb[K("22")] > 0.999
    # The SB shoves (much) wider than the BB calls; both well inside (0, 100) %.
    assert 40 < combo_weighted_pct(sb) < 75 and 25 < combo_weighted_pct(bb) < 50
    assert combo_weighted_pct(sb) > combo_weighted_pct(bb)


def test_value_matches_closed_form_matrix(game, solved):
    """Independent of the tree walk: V = sum_ab P(a,b) [(1-p_a)(-1/2) + p_a((1-q_b) + q_b(2S e_ab - S))]."""
    p, q = strategy_probs(solved)
    S = game.stack_bb
    P = game.counts / (1326 * 1225)
    shove = (1 - q)[None, :] * 1.0 + q[None, :] * (2 * S * game.equity - S)
    v = np.sum(P * ((1 - p)[:, None] * -0.5 + p[:, None] * shove))
    assert expected_values(game, solved)[0] == pytest.approx(v, abs=1e-12)


def test_uniform_policy_is_exploitable(game):
    uni = TabularPolicy.uniform(game)
    assert exploitability(game, uni) > 0.3      # ~0.499 bb/hand at 10 bb
    v_sb, v_bb = expected_values(game, uni)
    assert v_sb == pytest.approx(-v_bb)

"""Fixed (non-learning) baseline policies for Kuhn poker and Leduc Hold'em.

Every function returns a full ``TabularPolicy`` covering every information set
of the game (both players), so it can be passed straight to
``exploitability`` or ``eval.headtohead``.

* ``uniform_random``: uniform over legal actions.
* ``always_call``: never folds and never bets/raises -- checks or calls.
* ``always_raise``: maximally aggressive -- bets/raises whenever legal, else calls.
* ``rule_based``: a deterministic hand-strength heuristic a beginner might play.

Rule-based player
-----------------
Kuhn poker (key "<card>:<history>"; actions 0 = pass/fold, 1 = bet/call)

    | card | no bet to face ("", "p") | facing a bet ("b", "pb") |
    |------|--------------------------|--------------------------|
    | K    | bet                      | call                     |
    | Q    | check                    | fold                     |
    | J    | check                    | fold                     |

    i.e. value-bet the nuts, never bluff, never call without the nuts.

Leduc Hold'em (key "<private><public>:<r1>[/<r2>]"; 0 = fold, 1 = check/call,
2 = raise). Hands are put in three tiers, then played by tier:

    | round | strong                  | medium                          | weak                        |
    |-------|-------------------------|---------------------------------|-----------------------------|
    | 1     | K                       | Q                               | J                           |
    | 2     | pair (private = public) | unpaired K; Q with a J on board | unpaired J; Q with a K board|

    | tier   | no raise to face   | facing a raise                 |
    |--------|--------------------|--------------------------------|
    | strong | raise              | re-raise if legal, else call   |
    | medium | check              | call                           |
    | weak   | check              | fold                           |

    "raise if legal": at most 2 raises per round, after which strong hands call.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from ..games.base import Game
from ..policy import TabularPolicy, enumerate_infosets

# action ids (same as games/kuhn.py and games/leduc.py)
_K_PASS, _K_BET = 0, 1
_L_FOLD, _L_CALL, _L_RAISE = 0, 1, 2


def _from_rule(game: Game, choose: Callable[[str, tuple[int, ...]], int]) -> TabularPolicy:
    """Deterministic policy: ``choose(key, legal_actions) -> action id``."""
    pol = TabularPolicy(game)
    for key, info in enumerate_infosets(game).items():
        a = choose(key, info.actions)
        assert a in info.actions, f"rule chose illegal action {a} at {key!r}"
        probs = np.zeros(len(info.actions))
        probs[info.actions.index(a)] = 1.0
        pol.set(key, probs)
    return pol


def _check_game(game: Game) -> str:
    if game.name not in ("kuhn", "leduc"):
        raise ValueError(f"no baseline rules for game {game.name!r}")
    return game.name


def _kuhn_facing_bet(key: str) -> bool:
    return key.split(":", 1)[1].endswith("b")


def _leduc_facing_raise(key: str) -> bool:
    return key.split(":", 1)[1].split("/")[-1].endswith("r")


# ---- policies ---------------------------------------------------------------
def uniform_random(game: Game) -> TabularPolicy:
    return TabularPolicy.uniform(game)


def always_call(game: Game) -> TabularPolicy:
    """Check when nothing to call, call when facing a bet; never fold or bet."""
    if _check_game(game) == "kuhn":
        return _from_rule(game, lambda k, _: _K_BET if _kuhn_facing_bet(k) else _K_PASS)
    return _from_rule(game, lambda k, _: _L_CALL)


def always_raise(game: Game) -> TabularPolicy:
    """Bet/raise whenever legal, otherwise call."""
    if _check_game(game) == "kuhn":
        return _from_rule(game, lambda k, _: _K_BET)  # bet, or call a bet
    return _from_rule(game, lambda k, legal: _L_RAISE if _L_RAISE in legal else _L_CALL)


def _kuhn_rule(key: str, legal: tuple[int, ...]) -> int:
    card = key[0]
    return _K_BET if card == "K" else _K_PASS  # K: bet/call; Q, J: check/fold


def leduc_tier(key: str) -> str:
    """'strong' | 'medium' | 'weak' for a Leduc infoset key (see module docstring)."""
    cards = key.split(":", 1)[0]
    private = cards[0]
    if len(cards) == 1:  # round 1
        return {"K": "strong", "Q": "medium", "J": "weak"}[private]
    public = cards[1]
    if private == public:
        return "strong"
    if private == "K" or (private == "Q" and public == "J"):
        return "medium"
    return "weak"


def _leduc_rule(key: str, legal: tuple[int, ...]) -> int:
    tier = leduc_tier(key)
    facing = _leduc_facing_raise(key)
    if tier == "strong":
        return _L_RAISE if _L_RAISE in legal else _L_CALL
    if tier == "medium":
        return _L_CALL
    return _L_FOLD if facing else _L_CALL


def rule_based(game: Game) -> TabularPolicy:
    """Deterministic hand-strength heuristic (rules table in the module docstring)."""
    rule = _kuhn_rule if _check_game(game) == "kuhn" else _leduc_rule
    return _from_rule(game, rule)


BASELINES: dict[str, Callable[[Game], TabularPolicy]] = {
    "random": uniform_random,
    "always_call": always_call,
    "always_raise": always_raise,
    "rule_based": rule_based,
}

__all__ = ["uniform_random", "always_call", "always_raise", "rule_based",
           "leduc_tier", "BASELINES"]

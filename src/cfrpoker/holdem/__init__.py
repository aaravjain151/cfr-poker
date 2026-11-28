"""Flop Hold'em: heads-up limit Texas Hold'em with two betting rounds (preflop, flop).

Modules
-------
cards          card ids, hand classes, vectorized 7-card evaluator, flop isomorphism
abstraction    exact E[HS] tables and equal-frequency hand-strength buckets
flop_holdem    rules + compiled betting tree + sampled deals (episode protocol)
mccfr_sampled  external-sampling MCCFR on sampled episodes (also runs on Kuhn/Leduc)
players        baseline players and a wrapper around a trained strategy
simulate       duplicate, seat-alternating head-to-head simulation with 95% CIs
"""

from .flop_holdem import FlopHoldem
from .mccfr_sampled import GameSampler, SampledMCCFR, tabular_average_policy

__all__ = ["FlopHoldem", "GameSampler", "SampledMCCFR", "tabular_average_policy"]

"""CFR family and baselines. See skills.md in this folder for the solver contract.

Solvers are looked up by short name. Imports are lazy so a half-finished
solver file never breaks the others.
"""

from importlib import import_module

from .base import Solver, regret_matching

SOLVERS = {
    "cfr": ("cfr", "CFRSolver"),
    "cfr_plus": ("cfr_plus", "CFRPlusSolver"),
    "dcfr": ("dcfr", "DCFRSolver"),
    "mccfr_es": ("mccfr", "ExternalSamplingMCCFR"),
    "mccfr_os": ("mccfr", "OutcomeSamplingMCCFR"),
    "qlearning": ("qlearning", "QLearningSolver"),
}

DISPLAY_NAMES = {
    "cfr": "CFR",
    "cfr_plus": "CFR+",
    "dcfr": "Discounted CFR",
    "mccfr_es": "MCCFR (external sampling)",
    "mccfr_os": "MCCFR (outcome sampling)",
    "qlearning": "Self-play Q-learning",
}


def get_solver(name: str) -> type[Solver]:
    module, cls = SOLVERS[name]
    return getattr(import_module(f"{__name__}.{module}"), cls)


__all__ = ["Solver", "regret_matching", "SOLVERS", "DISPLAY_NAMES", "get_solver"]

"""Print basic facts about a game: infoset counts and uniform-policy numbers.

Usage: python scripts/inspect_game.py [kuhn|leduc]
"""

import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cfrpoker.eval import expected_values, exploitability  # noqa: E402
from cfrpoker.games import load_game  # noqa: E402
from cfrpoker.policy import TabularPolicy, enumerate_infosets  # noqa: E402


def main(name: str) -> None:
    game = load_game(name)
    infosets = enumerate_infosets(game)
    per_player = Counter(info.player for info in infosets.values())
    uniform = TabularPolicy.uniform(game)
    t = time.perf_counter()
    expl = exploitability(game, uniform)
    dt = time.perf_counter() - t
    print(f"game: {name}")
    print(f"information sets: {len(infosets)} (player 0: {per_player[0]}, player 1: {per_player[1]})")
    print(f"uniform policy value (player 0): {expected_values(game, uniform)[0]:+.6f}")
    print(f"uniform policy exploitability:  {expl:.6f}  ({dt:.2f}s)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "kuhn")

"""Build the card-abstraction tables for Flop Hold'em.

Output: data/flop_holdem_tables.npz (consumed by cfrpoker.holdem.abstraction)

    canon_flops   (1755, 3)  canonical suit-isomorphic flops (cards.canonical_flops order)
    ehs           (1755, 1326) uint16  round(E[HS] * 65535) per (canonical flop, hole combo);
                  0 where the combo overlaps the flop (valid entries are clipped to >= 1)
    class_equity  (169,)  exact preflop equity vs one random hand (mean E[HS] over flops)
    combo_equity  (1326,) the same per specific combo (identical within a class)

Everything is EXACT enumeration (no sampling): for each canonical flop, all
1176 turn+river runouts x all opponent hands (see abstraction.flop_ehs).
About 0.35 s per flop per core; ~5 minutes on 2 cores.

Usage:
    python scripts/build_holdem_tables.py [--workers 2]
"""

from __future__ import annotations

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cfrpoker.holdem import abstraction as A  # noqa: E402
from cfrpoker.holdem import cards as C  # noqa: E402


def _job(k_flop):
    k, flop = k_flop
    return k, A.flop_ehs(flop)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", type=Path, default=A.TABLES_PATH)
    args = ap.parse_args()

    canon, iso, perm = C.canonical_flops()
    t0 = time.perf_counter()
    ehs = np.zeros((len(canon), len(C.COMBO_CARDS)), dtype=np.uint16)
    with Pool(args.workers) as pool:
        for n, (k, e) in enumerate(pool.imap_unordered(_job, list(enumerate(canon)), chunksize=4)):
            ok = ~np.isnan(e)
            ehs[k, ok] = np.clip(np.rint(e[ok] * A.EHS_SCALE), 1, 65535).astype(np.uint16)
            if (n + 1) % 100 == 0:
                print(f"  {n + 1}/{len(canon)} flops  {time.perf_counter() - t0:.0f}s", flush=True)
    secs = time.perf_counter() - t0
    print(f"E[HS] table done in {secs:.0f}s", flush=True)

    tables = {"ehs_f": ehs.astype(np.float64) / A.EHS_SCALE, "iso_of_flop": iso, "perm_of_flop": perm}
    combo_eq = A.preflop_equity_from_ehs(tables)
    class_eq = np.array([combo_eq[C.COMBO_CLASS == c].mean() for c in range(169)])
    spread = max(np.ptp(combo_eq[C.COMBO_CLASS == c]) for c in range(169))
    print(f"preflop equity: AA {class_eq[C.class_index('AA')]:.4f}, 72o {class_eq[C.class_index('72o')]:.4f}, "
          f"max within-class spread {spread:.2e}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    method = ("Exact enumeration: E[HS](hole, flop) = mean over all 1081 turn+river runouts of "
              "P(win)+P(tie)/2 vs all 990 opponent hands; one entry per suit-isomorphic flop; "
              f"uint16 scale 65535. Built in {secs:.0f}s.")
    np.savez_compressed(args.out, canon_flops=canon.astype(np.int8), ehs=ehs,
                        class_equity=class_eq, combo_equity=combo_eq, method=np.array(method))
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

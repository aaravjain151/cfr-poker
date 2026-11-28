"""Flop Hold'em experiment: train sampled MCCFR under several card abstractions,
then evaluate by duplicate head-to-head simulation.

Steps
1. Leduc correctness check: SampledMCCFR (via GameSampler) vs the tree-based
   ExternalSamplingMCCFR, exact exploitability at equal iterations (3 seeds),
   plus the RM+ / linear-averaging variants.
2. Train one SampledMCCFR per abstraction (K_pre, K_flop) for the SAME number of
   iterations (2 processes), saving average-strategy snapshots at log-spaced
   checkpoints.
3. Head-to-head (duplicate dealing, 95% CI): every abstraction vs the four
   baselines; all abstractions round-robin (granularity ablation); the main
   abstraction's checkpoints vs the rule-based player and vs its final strategy
   (learning curve).
4. Interpretable strategy facts for the poster.

Output: experiments/results/flop_holdem.json and
        experiments/results/flop_holdem_strategy_<KpxKf>.npz (final average strategies)

There is NO exact exploitability for this game (the abstraction and the deal
space make a best response intractable here); every Hold'em number below is a
simulated win rate against a specific opponent.

Usage:
    python experiments/run_flop_holdem.py                       # full run (~25 min on 2 cores)
    python experiments/run_flop_holdem.py --iters 20000 --pairs 5000 --tag smoke
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cfrpoker.algorithms.mccfr import ExternalSamplingMCCFR  # noqa: E402
from cfrpoker.eval.best_response import exploitability  # noqa: E402
from cfrpoker.games import load_game  # noqa: E402
from cfrpoker.holdem import cards as C  # noqa: E402
from cfrpoker.holdem.flop_holdem import FOLD, CALL, RAISE, FlopHoldem  # noqa: E402
from cfrpoker.holdem.mccfr_sampled import GameSampler, SampledMCCFR, tabular_average_policy  # noqa: E402
from cfrpoker.holdem.players import BASELINES, StrategyPlayer  # noqa: E402
from cfrpoker.holdem.simulate import duplicate_match  # noqa: E402

RESULTS = ROOT / "experiments" / "results"
# (K_pre, K_flop, linear averaging). Same iterations for all: equal compute.
CONFIGS = [(3, 3, False), (8, 8, False), (16, 16, False), (169, 8, False), (16, 16, True)]
MAIN = (16, 16, False)


def _name(cfg):
    return f"{cfg[0]}x{cfg[1]}" + ("_linear" if len(cfg) > 2 and cfg[2] else "")


def _parse(name):
    kp, kf = name.split("_")[0].split("x")
    return int(kp), int(kf)


# ---------------------------------------------------------------------------
# 1. Leduc correctness check
# ---------------------------------------------------------------------------
def leduc_check(iters=(1_000, 10_000, 100_000), seeds=(0, 1, 2)) -> dict:
    """Plain variant and tree-based reference on every seed; RM+ / linear on the first seed."""
    game = load_game("leduc")
    rows = []
    for variant, kw in [("sampled", {}), ("sampled_rm+", {"rm_plus": True}),
                        ("sampled_linear", {"linear": True})]:
        for seed in (seeds if variant == "sampled" else seeds[:1]):
            s = SampledMCCFR(GameSampler(game), seed=seed, **kw)
            done, t0 = 0, time.perf_counter()
            for T in iters:
                s.run(T - done)
                done = T
                rows.append({"solver": variant, "seed": seed, "iterations": T,
                             "exploitability": exploitability(game, tabular_average_policy(s, game)),
                             "nodes_touched": s.nodes_touched, "seconds": time.perf_counter() - t0})
    for seed in seeds:
        m = ExternalSamplingMCCFR(game, seed=seed)
        done, t0 = 0, time.perf_counter()
        for T in iters:
            m.run(T - done)
            done = T
            rows.append({"solver": "tree_mccfr_es", "seed": seed, "iterations": T,
                         "exploitability": exploitability(game, m.average_policy()),
                         "nodes_touched": m.nodes_touched, "seconds": time.perf_counter() - t0})
    summary = {}
    for r in rows:
        summary.setdefault(r["solver"], {}).setdefault(r["iterations"], []).append(r["exploitability"])
    summary = {k: {T: float(np.mean(v)) for T, v in d.items()} for k, d in summary.items()}
    return {"rows": rows, "mean_exploitability": summary}


# ---------------------------------------------------------------------------
# 2. Training
# ---------------------------------------------------------------------------
def checkpoints(total: int) -> list[int]:
    pts = sorted({int(round(x)) for x in np.geomspace(1_000, total, 9)} | {total})
    return [p for p in pts if p <= total]


def train(args):
    cfg, iters, seed = args
    game = FlopHoldem(cfg[0], cfg[1])
    solver = SampledMCCFR(game, seed=seed, linear=cfg[2])
    snaps, log = {}, []
    t_train, done = 0.0, 0
    for T in checkpoints(iters):
        t0 = time.perf_counter()
        solver.run(T - done)
        t_train += time.perf_counter() - t0
        done = T
        snaps[T] = solver.average_array(game.num_infosets)
        log.append({"iterations": T, "train_seconds": t_train, "nodes_touched": solver.nodes_touched,
                    "infosets_visited": len(solver.table)})
    return {"cfg": cfg, "snaps": snaps, "log": log, "num_infosets": game.num_infosets,
            "visit": solver.visit_weights(game.num_infosets),
            "nodes_per_iteration": solver.nodes_touched / iters,
            "train_seconds": t_train, "iterations": iters}


# ---------------------------------------------------------------------------
# 3. Head-to-head
# ---------------------------------------------------------------------------
def _player(spec, strategies):
    if spec in BASELINES:
        return BASELINES[spec]()
    key, T = spec
    return StrategyPlayer(strategies[key][T], *_parse(key), name=f"cfr_{key}@{T}")


_STRATS = {}


def _init(strats):
    _STRATS.update(strats)


def match(job):
    a_spec, b_spec, pairs, seed = job
    a, b = _player(a_spec, _STRATS), _player(b_spec, _STRATS)
    r = duplicate_match(a, b, pairs, seed=seed)
    for side, p in (("a", a), ("b", b)):
        if isinstance(p, StrategyPlayer):
            r[f"unseen_frac_{side}"] = p.unseen / max(p.decisions, 1)
    r["a_spec"], r["b_spec"] = str(a_spec), str(b_spec)
    return r


# ---------------------------------------------------------------------------
# 4. Strategy facts
# ---------------------------------------------------------------------------
def strategy_facts(strat: np.ndarray, visit: np.ndarray, cfg) -> dict:
    kp, kf = cfg[0], cfg[1]
    g = FlopHoldem(kp, kf)
    a = g.abs
    facts = {}

    def pre_probs(history, label):
        b = int(a.class_bucket[C.class_index(label)])
        return strat[g.infoset_index(g.node_of(history), b, 0)], b

    for label in ("AA", "KK", "AKs", "72o", "32o"):
        p, b = pre_probs("", label)
        facts[f"SB open {label} (bucket {b}): fold/call/raise"] = [round(float(x), 4) for x in p]
        p, b = pre_probs("r", label)
        facts[f"BB vs SB raise {label}: fold/call/raise"] = [round(float(x), 4) for x in p]
        p, b = pre_probs("c", label)
        facts[f"BB vs SB limp {label}: check/raise"] = [round(float(x), 4) for x in p[:2]]

    # combo-weighted SB opening frequencies
    n = g.node_of("")
    open_p = np.array([strat[g.infoset_index(n, int(a.class_bucket[c]), 0)] for c in range(169)])
    w = C.CLASS_COMBOS / C.CLASS_COMBOS.sum()
    facts["SB open overall (combo-weighted): fold/call/raise"] = [round(float(x), 4) for x in w @ open_p]

    def flop_line(history, flop_bucket, action_col):
        """Probability of an action at a flop node for one flop bucket, averaged over
        preflop buckets weighted by how often each reaches the node (averaging weight)."""
        n = g.node_of(history)
        keys = [g.infoset_index(n, bp, flop_bucket) for bp in range(kp)]
        ws = visit[keys]
        ps = np.nan_to_num(strat[keys, action_col], nan=0.0)
        return float((ws * ps).sum() / ws.sum()) if ws.sum() > 0 else float("nan")

    top, bot = kf - 1, 0
    # actions at a node without a bet are (CALL=check, RAISE=bet): columns 0, 1
    facts["Flop, limped pot, BB first: bet with strongest bucket"] = round(flop_line("cc/", top, 1), 4)
    facts["Flop, limped pot, BB first: bet with weakest bucket"] = round(flop_line("cc/", bot, 1), 4)
    facts["Flop, limped pot, BB checks, SB: bet (bluff) with weakest bucket"] = round(flop_line("cc/c", bot, 1), 4)
    facts["Flop, limped pot, BB checks, SB: bet with strongest bucket"] = round(flop_line("cc/c", top, 1), 4)
    facts["Flop, raised pot, BB first: check with strongest bucket (trap)"] = round(flop_line("rc/", top, 0), 4)
    facts["Flop, raised pot, BB checks, SB: bet with weakest bucket (c-bet bluff)"] = round(flop_line("rc/c", bot, 1), 4)
    facts["Flop, raised pot, BB checks, SB: bet with strongest bucket"] = round(flop_line("rc/c", top, 1), 4)
    # facing a bet: actions (FOLD, CALL, RAISE)
    facts["Flop, raised pot, BB check, SB bet: BB folds weakest bucket"] = round(flop_line("rc/cr", bot, 0), 4)
    facts["Flop, raised pot, BB check, SB bet: BB check-raises strongest bucket"] = round(flop_line("rc/cr", top, 2), 4)
    return facts


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=4_000_000)
    ap.add_argument("--pairs", type=int, default=100_000, help="duplicate pairs per matchup")
    ap.add_argument("--curve-pairs", type=int, default=40_000)
    ap.add_argument("--leduc-iters", type=int, nargs="+", default=[1_000, 10_000, 100_000])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    out = {"game": "flop_holdem", "args": vars(args), "python": platform.python_version()}
    t_all = time.perf_counter()

    print("1+2) Leduc correctness check and training", [_name(c) for c in CONFIGS],
          f"{args.iters} iterations each, {args.workers} processes", flush=True)
    t0 = time.perf_counter()
    with Pool(args.workers) as pool:
        jobs = [pool.apply_async(train, ((c, args.iters, args.seed),)) for c in CONFIGS]
        leduc = pool.apply_async(leduc_check, (tuple(args.leduc_iters),))
        trained = [j.get() for j in jobs]
        out["leduc_check"] = leduc.get()
    print(f"   done in {time.perf_counter() - t0:.0f}s", flush=True)
    print(json.dumps(out["leduc_check"]["mean_exploitability"], indent=1), flush=True)
    strats = {_name(r["cfg"]): r["snaps"] for r in trained}
    out["training"] = {_name(r["cfg"]): {k: r[k] for k in ("log", "num_infosets", "nodes_per_iteration",
                                                          "train_seconds", "iterations")}
                       for r in trained}
    for r in trained:
        final = r["snaps"][r["iterations"]]
        np.savez_compressed(RESULTS / f"flop_holdem_strategy_{_name(r['cfg'])}{suffix}.npz",
                            average_strategy=final, visit_weight=r["visit"].astype(np.float32),
                            k_pre=r["cfg"][0], k_flop=r["cfg"][1], linear=r["cfg"][2],
                            iterations=r["iterations"])
        print(f"   {_name(r['cfg'])}: {r['train_seconds']:.0f}s, {r['nodes_per_iteration']:.1f} nodes/it, "
              f"{r['log'][-1]['infosets_visited']}/{r['num_infosets']} infosets visited", flush=True)

    print("3) head-to-head", flush=True)
    T = args.iters
    jobs = []
    for c in CONFIGS:
        for b in BASELINES:
            jobs.append(((_name(c), T), b, args.pairs, 1000 + len(jobs)))
    for i, c1 in enumerate(CONFIGS):
        for c2 in CONFIGS[i + 1:]:
            jobs.append(((_name(c2), T), (_name(c1), T), args.pairs, 1000 + len(jobs)))
    for Tc in checkpoints(T)[:-1]:
        jobs.append(((_name(MAIN), Tc), "rule_based", args.curve_pairs, 1000 + len(jobs)))
        jobs.append(((_name(MAIN), Tc), (_name(MAIN), T), args.curve_pairs, 1000 + len(jobs)))
    jobs.append(((_name(MAIN), T), "rule_based", args.curve_pairs, 1000 + len(jobs)))  # curve endpoint
    t0 = time.perf_counter()
    with Pool(args.workers, initializer=_init, initargs=(strats,)) as pool:
        results = pool.map(match, jobs, chunksize=1)
    print(f"   {len(jobs)} matchups in {time.perf_counter() - t0:.0f}s", flush=True)
    out["vs_baselines"] = [r for r in results[:len(CONFIGS) * len(BASELINES)]]
    n_abl = len(CONFIGS) * (len(CONFIGS) - 1) // 2
    out["ablation"] = results[len(CONFIGS) * len(BASELINES):len(CONFIGS) * len(BASELINES) + n_abl]
    out["learning_curve"] = results[len(CONFIGS) * len(BASELINES) + n_abl:]
    for r in results:
        print(f"   {r['a']:>18} vs {r['b']:<18} {r['bb_per_100']:+8.2f} ± {r['ci95_bb100']:.2f} bb/100 "
              f"({r['chips_per_hand']:+.4f} ± {r['ci95_chips']:.4f} chips/hand)", flush=True)

    print("4) strategy facts", flush=True)
    out["strategy_facts"] = {}
    for r in trained:
        out["strategy_facts"][_name(r["cfg"])] = strategy_facts(r["snaps"][T], r["visit"], r["cfg"])
    print(json.dumps(out["strategy_facts"][_name(MAIN)], indent=1))
    out["total_seconds"] = time.perf_counter() - t_all
    path = RESULTS / f"flop_holdem{suffix}.json"
    path.write_text(json.dumps(out, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print(f"wrote {path} ({out['total_seconds']:.0f}s total)")


if __name__ == "__main__":
    main()

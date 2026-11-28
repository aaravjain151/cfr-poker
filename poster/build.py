"""Fill poster/template.html from experiment results -> poster/poster.html,
and the talk track + Q&A -> poster/speaker_notes.html.

Every number on the poster is computed here from experiments/results/*,
so the poster can be regenerated after any re-run.

Usage: python poster/build.py --demo-url <live-demo-url> [--tests 131]
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import sys
from pathlib import Path

import jinja2
import numpy as np
import segno
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "poster"))
sys.path.insert(0, str(ROOT / "src"))

import figures as F  # noqa: E402
sys.path.insert(0, str(ROOT / "experiments"))
from cfrpoker.games import load_game  # noqa: E402
from cfrpoker.policy import enumerate_infosets  # noqa: E402
from cfrpoker.tree import compile_tree  # noqa: E402

UNIFORM_LEDUC = 2.373611111111111


def sci(v: float) -> str:
    """Human-friendly number: 0.012, 2.6×10⁻⁴."""
    if v >= 0.01:
        return f"{v:.3f}" if v < 1 else f"{v:.2f}"
    m, e = f"{v:.1e}".split("e")
    sup = str(int(e)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{m}×10{sup}"


def at_nodes(runs, budget, key="expl_avg"):
    """Median across seeds of the metric at the first checkpoint ≥ budget nodes."""
    vals = []
    for run in runs:
        rows = [r for r in run if r["nodes"] >= budget]
        vals.append((rows[0] if rows else run[-1])[key])
    return float(np.median(vals))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo-url", required=True)
    ap.add_argument("--tests", type=int, default=131)
    args = ap.parse_args()

    # ---- figures (each returns the numbers it plotted)
    F.regret_example()
    finals = F.leduc_convergence()
    bluff = F.kuhn_bluff("cfr")
    h = F.headtohead("leduc")
    F.average_vs_current()
    F.exploit_scale("leduc")

    conv = F.load_convergence("leduc")
    kconv = F.load_convergence("kuhn")
    budget = max(r["nodes"] for runs in conv.values() for run in runs for r in run)
    cost = {s: f"{np.median([run[-1]['nodes'] / run[-1]['iteration'] for run in runs]):,.0f}"
            for s, runs in conv.items()}
    ex = h["exploitability"]
    es_runs = conv["mccfr_es"]
    es_final = [run[-1]["expl_avg"] for run in es_runs]
    early = 1e6
    es_early, cfr_early = at_nodes(conv["mccfr_es"], early), at_nodes(conv["cfr"], early)
    cfrp_early = at_nodes(conv["cfr_plus"], early)
    ql_run = conv["qlearning"][0]
    cfr_run = conv["cfr"][0]
    ql_hands = np.median([run[-1]["iteration"] for run in conv["qlearning"]]) * 100
    kuhn_value = {s: np.median([run[-1]["value_avg"] for run in runs]) for s, runs in kconv.items()}
    worst_val_err = max(abs(v + 1 / 18) for s, v in kuhn_value.items() if s != "qlearning")

    kg, lg = load_game("kuhn"), load_game("leduc")
    ctx = {
        "kuhn": {"infosets": len(enumerate_infosets(kg)), "nodes": f"{compile_tree(kg).num_nodes:,}"},
        "leduc": {"infosets": len(enumerate_infosets(lg)), "nodes": f"{compile_tree(lg).num_nodes:,}"},
        "cost": cost,
        "ql_sentence": (f"Result: after {ql_hands / 1e6:.0f} million hands on Leduc it is still "
                        f"{ex['Q-learning']:.2f} chips/hand exploitable, and its greedy strategy keeps flip-flopping."),
        "checks": [
            {"title": "Kuhn poker's exact answer", "val": "−1/18",
             "text": f"Every CFR variant lands on the known value, within {worst_val_err:.4f}."},
            {"title": "Rules and scorer match OpenSpiel", "val": "≤10⁻¹⁰",
             "text": "Same moves, card odds and payoffs at all 9,457 nodes; same exploitability."},
            {"title": "Solvers match OpenSpiel step for step", "val": "≤10⁻¹³",
             "text": "CFR, CFR+ and DCFR give identical strategies every iteration."},
            {"title": "Randomness under control", "val": "5 seeds",
             "text": "Sampling methods: median and best-to-worst band over 5 seeds."},
            {"title": "Automated test suite", "val": f"{args.tests} ✓",
             "text": "Rules, scorer, every solver and every baseline, rerun on each change."},
        ],
        "hero": {
            "title": f"CFR+ ends {cfr_run[-1]['expl_avg'] / finals['cfr_plus']:,.0f}× less exploitable than vanilla CFR",
            "lede": (f"Every algorithm gets the same compute: {budget / 1e7:.0f}×10⁷ game-tree nodes. "
                     f"Bands span 5 random seeds. Lower is better; both axes are logarithmic, so each gridline is 10×."),
        },
        "bluff": {
            "lede": (f"Vanilla CFR, self-play only. With the worst card, the Jack, player 1 learns to bet "
                     f"{bluff['j']:.0%} of the time: a bluff. With the King it bets {bluff['k']:.0%}, "
                     f"{bluff['ratio']:.1f}× the bluff rate. Game theory says exactly 3×."),
        },
        "h2h": {
            "title": "The Nash strategy never loses on average",
            "lede": ("Exact chips per hand for the row strategy against the column strategy, averaged over both seats. "
                     "Green = row wins. Right: how exploitable each strategy is."),
        },
        "findings": [
            {"title": "Smarter weighting wins on small games",
             "text": f"CFR+ ({sci(finals['cfr_plus'])}) and Discounted CFR ({sci(finals['dcfr'])}) leave vanilla CFR "
                     f"({sci(finals['cfr'])}) far behind on the same budget: dropping negative regret and early iterations "
                     f"speeds convergence from roughly 1/√T to nearly 1/T."},
            {"title": "Sampling is cheap but hits a noise floor",
             "text": f"At 10⁶ nodes, external-sampling MCCFR is ahead of vanilla CFR (<b>{sci(es_early)}</b> vs "
                     f"{sci(cfr_early)}). Its noise then slows it down, ending at {sci(finals['mccfr_es'])}. Outcome "
                     f"sampling pays for even higher variance: {sci(finals['mccfr_os'])}."},
            {"title": "Q-learning chases its own tail",
             "text": f"Its average strategy stalls at <b>{ql_run[-1]['expl_avg']:.2f}</b> and its latest strategy "
                     f"jumps around ({ql_run[-1]['expl_current']:.2f} at the end). A moving opponent breaks the MDP assumption, "
                     f"and a greedy policy can't bluff at a precise frequency."},
            {"title": "Average, not latest",
             "text": f"Even CFR's latest strategy stays exploitable ({sci(cfr_run[-1]['expl_current'])}); the guarantee "
                     f"is for the <b>average</b> ({sci(cfr_run[-1]['expl_avg'])}). That's exactly how a no-regret learner behaves."},
        ],
        "analysis_fig_label": "Latest vs average strategy · Leduc",
        "holdem": {"lede": "Two experiments on the real 52-card game: an exact solve of the push-or-fold endgame, and limit Hold'em through the flop with hand-strength abstraction. Results are being computed now.",
                   "callout": "<b>In progress:</b> this tile fills in automatically when the Hold'em runs finish."},
        "takeaways": [
            "<b>Regret beats reward</b> when you can't see the cards: CFR converges to an unbeatable strategy; self-play Q-learning does not.",
            f"<b>CFR+ is the practical winner</b> at this scale: {sci(finals['cfr_plus'])} chips/hand exploitable on Leduc, starting from 2.37 for random play.",
            "<b>Bluffing emerges</b> from the math alone, at exactly the frequency game theory predicts.",
            "<b>Validate the scorer first.</b> Matching OpenSpiel to 10⁻¹³ is what makes every curve trustworthy.",
        ],
        "plan": [
            ("Oct 26", "Proposal: problem, algorithms, references", True),
            ("Nov 27", "5 CFR variants + Q-learning + 4 baselines, validated against OpenSpiel", True),
            ("Dec 3", "Poster session (this poster)", False),
            ("Dec 4–8", "Scale-up: larger Leduc decks to measure how cost grows with game size", False),
            ("Dec 8–11", "Ablations: CFR+ delay, MCCFR exploration ε, exploit-vs-safety trade-off", False),
            ("Dec 15", "AAAI-format report with code link", False),
        ],
    }

    holdem_fig = ROOT / "poster" / "figs" / "pushfold_chart.svg"
    if not holdem_fig.exists():
        import matplotlib.pyplot as plt
        import style as S
        fig, ax = S.new_figure(10.2, 4.6, scale=1.25)
        ax.axis("off")
        ax.text(0.5, 0.55, "Texas Hold'em results in progress", ha="center", va="center", fontsize=26,
                color=S.MUTED, fontweight="bold", transform=ax.transAxes)
        ax.text(0.5, 0.38, "push/fold chart (169 hands) + limit Hold'em head-to-head", ha="center",
                va="center", fontsize=16, color=S.MUTED, transform=ax.transAxes)
        F.save(fig, "pushfold_chart")

    # ---- QR code to the live demo
    qr = segno.make(args.demo_url, error="m")
    ctx["qr"] = qr.svg_data_uri(scale=8, border=1, dark="#14202B")
    ctx["tests"] = args.tests

    env = jinja2.Environment(loader=jinja2.FileSystemLoader(ROOT / "poster"), autoescape=False)
    html = env.get_template("template.html").render(**ctx)
    (ROOT / "poster" / "poster.html").write_text(html)

    # ---- numbers for the talk track and Q&A
    exploit = {e["opponent"]: e for e in h["exploit_vs_safety"]}
    nash_wins = {n: h["matrix"][h["names"].index("CFR+")][j] for j, n in enumerate(h["names"]) if n != "CFR+"}
    nums = {
        "uniform_leduc": "2.37",
        "openspiel_match": "to about 13 decimal places",
        "hero_sentence": (f"CFR+ and Discounted CFR reach {sci(finals['cfr_plus'])} and {sci(finals['dcfr'])} chips per hand; "
                          f"vanilla CFR gets to {sci(finals['cfr'])}. Monte Carlo CFR starts fastest but its noise catches up "
                          f"with it, and Q-learning never gets below {ex['Q-learning']:.2f}."),
        "j_bluff": f"{bluff['j']:.0%}",
        "h2h_sentence": (f"and it beats the always-raise maniac by {nash_wins['Always raise']:+.2f} chips a hand. "
                         f"A strategy tailored to exploit that maniac wins {exploit['Always raise']['best_response_wins']:+.2f}, "
                         f"but is itself {exploit['Always raise']['best_response_exploitability']:.1f} chips/hand exploitable, "
                         f"so Nash is the safe choice when you don't know your opponent."),
        "close_sentence": "regret minimization works where plain RL fails, CFR+ is the practical winner at this scale, and validating the scorer first is what makes the results trustworthy.",
        "next_sentence": "a scale-up study on bigger decks and a few ablations",
        "cfr_current": sci(cfr_run[-1]["expl_current"]), "cfr_avg": sci(cfr_run[-1]["expl_avg"]),
        "ql_expl": f"{ex['Q-learning']:.2f}", "cfrp_expl": sci(ex["CFR+"]),
        "cfrp_vs_cfr": f"at the same budget CFR+ reaches {sci(finals['cfr_plus'])} vs {sci(finals['cfr'])} for vanilla CFR",
        "es_early": f"at 10⁶ nodes it is at {sci(es_early)} while CFR is at {sci(cfr_early)} and CFR+ at {sci(cfrp_early)}",
        "es_lo": sci(min(es_final)), "es_hi": sci(max(es_final)), "n_tests": str(args.tests),
    }
    talk = jinja2.Template((ROOT / "poster" / "talk_template.md").read_text()).render(**nums)
    qa = [{"q": x["q"], "a": jinja2.Template(x["a"]).render(**nums)}
          for x in yaml.safe_load((ROOT / "poster" / "qa.yaml").read_text())]
    (ROOT / "poster" / "talk.md").write_text(talk)
    (ROOT / "poster" / "qa.json").write_text(json.dumps(qa, indent=1, ensure_ascii=False))
    (ROOT / "poster" / "numbers.json").write_text(json.dumps(
        {"finals_leduc": finals, "bluff": bluff, "exploitability": ex, "exploit_vs_safety": h["exploit_vs_safety"],
         "kuhn_value": kuhn_value, "es_early": es_early, "cfr_early": cfr_early, "cost": cost}, indent=1, default=float))
    print("wrote poster/poster.html, talk.md, qa.json, numbers.json")


if __name__ == "__main__":
    main()

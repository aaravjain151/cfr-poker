# Teaching a computer to bluff

Counterfactual regret minimization for poker, built from scratch in Python and NumPy.
CS 5100 Foundations of AI final project, Northeastern University, Fall 2026. Aarav Jain.

**Live demo:** https://cfr-poker.vercel.app · **Paper:** [`paper/paper.pdf`](paper/paper.pdf)

## What's here
- **Games:** Kuhn poker, Leduc Hold'em, heads-up push/fold Texas Hold'em, and limit Hold'em to the flop.
- **Solvers:** CFR, CFR+, Discounted CFR, Monte Carlo CFR (external and outcome sampling), plus a
  sampled-chance MCCFR for abstracted Hold'em. Baselines: self-play Q-learning and four fixed players.
- **Evaluation:** exact best response and exploitability, exact head-to-head (both seats), duplicate-deal
  simulation for Hold'em.

## Results at a glance
| | |
|---|---|
| Leduc, same compute (5×10⁷ nodes) | CFR+ 4.0×10⁻⁵, Discounted CFR 1.9×10⁻⁵, CFR 4.6×10⁻³ chips/hand exploitable |
| Kuhn bluff | J bets 20%, K bets 61% (ratio 3.00; theory 3) |
| Measured rates (Leduc) | CFR+ ∝ T^−1.8, Discounted CFR ∝ T^−1.7, CFR ∝ T^−0.9 |
| Push/fold Hold'em, 10 bb | small blind shoves 58.4% (published Nash 56.6%) |
| Limit Hold'em to the flop | +7.1 ± 0.6 bb/100 vs a hand-strength rule player |
| Validation | CFR, CFR+, DCFR match OpenSpiel step for step (≤10⁻¹¹); 179 tests |

## Quick start
```bash
pip install -e ".[dev]"
python -m pytest -q
python scripts/inspect_game.py leduc
```
See `skills.md` for architecture, conventions, commands and the full experiment pipeline.

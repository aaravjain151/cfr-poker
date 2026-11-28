#!/usr/bin/env bash
# Runs after the sampled Leduc batch: full-traversal Leduc, all Kuhn, traces, head-to-head.
set -e
cd "$(dirname "$0")/.."
while pgrep -f "tag sampled" > /dev/null; do sleep 10; done
echo "== leduc full-traversal"; python3 experiments/run_convergence.py --game leduc --solvers cfr cfr_plus dcfr --budget 5e7 --tag full
echo "== kuhn all"; python3 experiments/run_convergence.py --game kuhn --solvers cfr cfr_plus dcfr mccfr_es mccfr_os qlearning --seeds 0 1 2 3 4 --budget 3e6
echo "== kuhn traces"; python3 experiments/run_strategy_trace.py --solvers cfr cfr_plus mccfr_es qlearning --iterations 20000 --points 120
echo "== head-to-head"; python3 experiments/run_headtohead.py --game leduc
echo "== done"

#!/usr/bin/env bash
# Regenerates every result and figure used in the post.
set -euo pipefail
cd "$(dirname "$0")"
python3 src/reproduce_xu_sim.py --trials 100 --seed0 1 --json results/xu_seeds1-100.json
python3 src/reproduce_xu_sim.py --trials 500 --seed0 101 --json results/xu_seeds101-600.json
python3 src/judge_audit.py --trials 5000 --check --part overall
python3 src/judge_audit.py --trials 5000 --part slice
python3 src/alt_bounds.py --errors 0.04,0.06,0.08,0.09
python3 src/alt_bounds.py --errors 0.10,0.11,0.12
python3 src/make_figures.py

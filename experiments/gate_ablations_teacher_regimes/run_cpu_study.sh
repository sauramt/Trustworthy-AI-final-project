#!/usr/bin/env bash
# Study 1: the 10-seed run with the pilot's confounds fixed (q and alpha_max sweeps, D0/D100 controls,
# gates on model / total / data uncertainty), then its tables, figures and post-hoc checks.
# G3 final project, Trustworthy AI (NYCU 536904).
#
# w2s_gate.py runs on CPU (the original run: 5 workers x 3 torch threads, about 17 min per seed).
# A finished seed writes results/seed{s}.json and is skipped on a re-run, so the script can simply be
# started again after an interruption. Needs: torch, torchvision, numpy, pandas, scipy, matplotlib.
set -euo pipefail
cd "$(dirname "$0")"                     # run from this folder: every path below is relative
mkdir -p logs results

# 1. Frozen DINO ViT-S/16 features of all 60,000 CIFAR-10 images, once (downloads CIFAR-10 into data/).
python extract_features.py --cifar data --cache cache --download

# 2. Ten seeds as five parallel workers of two seeds each.
for pair in "0 5" "1 6" "2 7" "3 8" "4 9"; do
  tag=${pair// /_}                       # e.g. "0 5" -> "0_5" for the log name
  python w2s_gate.py --cifar data --cache cache --seeds $pair --threads 3 > "logs/seeds_${tag}.log" 2>&1 &
done
wait                                     # all five workers

# 3. Tables, paired tests, figures, metrics/summary.json; then temperature scaling and the q tests.
python aggregate.py --results results --out .
python posthoc.py --results results --out posthoc

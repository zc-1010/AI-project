#!/usr/bin/env bash
# Reproduce every result in results/ from scratch (CPU only, about 1.5 hours on a laptop).
#
# Run from the repo root with the virtual environment active:
#     source .venv/bin/activate
#     bash code/reproduce.sh
#
# Steps:
#   1. Markov baseline (no training, just counting).
#   2. All ablations of the paper's Table 2 + LSTM/Transformer/ShuttleNet, 3 seeds each.
#   3. The main runs results/{lstm,transformer,shuttlenet} are seed 0 of step 2.
#   4. ShuttleNet v1 (our first interpretation, kept for comparison), and
#      ShuttleNet + LSTM with the paper's schedule (lr 1e-4, 150 epochs), 3 seeds.
#   5. Scoring under every protocol, the tau = 2/4/8 table, the case study, figures.
set -euo pipefail
cd "$(dirname "$0")/.."

python code/train.py --model markov
python code/run_ablations.py --workers 4 --threads 2

for m in lstm transformer shuttlenet; do
    rm -rf "results/$m"
    cp -r "results/ablations/$m/seed0" "results/$m"
done

python code/train.py --model shuttlenet_v1
python code/paper_schedule.py

rm -f results/scores.json results/scores_tau.json
python code/score.py
python code/score.py --tau
python code/case_study.py
python code/make_figures.py
echo "All results reproduced in results/"

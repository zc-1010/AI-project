# Does ShuttleNet Really Forecast Badminton Better? A Reproduction on ShuttleSet22

Final project for **STAT UN3108 Applied Deep Learning and AI** (Columbia University, Fall 2026).
Author: Zhengnan (Janet) Chen (solo project)

This project reproduces **ShuttleNet** (Wang et al., *ShuttleNet: Position-aware Fusion of Rally
Progress and Player Styles for Stroke Forecasting in Badminton*, AAAI 2022,
[arXiv:2112.01044](https://arxiv.org/abs/2112.01044)). Given the first strokes of a badminton
rally, the model forecasts every following stroke: its **shot type** (10 classes) and its
**landing spot** (x, y).

- Presentation slides: [`poster/AI_Final_Presentation.pdf`](poster/AI_Final_Presentation.pdf)
- Two-page report: [`report/ZhengnanChen_ShuttleNet_2page_report.pdf`](report/ZhengnanChen_ShuttleNet_2page_report.pdf)

## Main findings

| Model (test set, mean ± std over 3 training seeds) | Next-stroke CE ↓ | Next-stroke MAE ↓ | Best-of-10 CE ↓ (paper protocol) |
|---|---|---|---|
| Markov (counting) | 1.110 | 0.734 | 1.930 |
| **LSTM** | **1.020 ± .005** | **0.657** | 1.846 ± .020 |
| Transformer | 1.032 ± .005 | 0.668 | 1.860 ± .033 |
| ShuttleNet (our re-implementation) | 1.073 ± .009 | 0.716 ± .020 | **1.812 ± .029** |

1. **With identical training, a plain LSTM predicts the next stroke better than ShuttleNet**, on both
   shot type and landing spot.
2. ShuttleNet is lowest only on the paper's **best-of-10** metric, and only by about one standard deviation.
3. **Best-of-K rewards uncertainty.** An ablated ShuttleNet that sees only one player's strokes is the
   worst predictor (next-stroke CE 1.431) but gets the best best-of-10 score (1.637). Training
   ShuttleNet with the paper's schedule (lr 1e-4, 150 epochs) shows the same pattern: next-stroke
   CE gets worse (1.137) while best-of-10 CE improves (1.735).
4. No single ShuttleNet component (Type-Area Attention, α, β, rally or player streams) measurably
   improves next-stroke skill (all variants within 1.066–1.075).
5. **ShuttleNet does learn player style.** Its predicted smash rate after a lob correlates with each
   player's real rate at r = 0.94 across 20 players, but this does not lower average error.
6. Sanity check: on the challenge's best-of-6 score (CE + MAE), our ShuttleNet gets 2.830, slightly
   better than the challenge's official ShuttleNet baseline (2.877).

## Data

`data/` holds **ShuttleSet22**, the public dataset released by the ShuttleNet authors' group for the
[CoachAI Badminton Challenge 2023, Track 2](https://github.com/wywyWang/CoachAI-Projects)
(ShuttleNet is its official baseline). It contains 3,128 professional singles rallies:
2,268 train (`train.csv`), 350 validation (`val_given.csv` + `val_gt.csv`) and 510 test
(`test_given.csv` + `test_gt.csv`). The first 4 strokes of each val/test rally are given; the rest
is the ground truth to forecast.

The paper itself used a different set of matches (75 matches from 2018–2021, 4,325 rallies), so we
compare models against each other on the same split rather than against the paper's numbers.

## Differences from the paper

| | Paper | This project |
|---|---|---|
| Data | Own collection, 2018–2021 | ShuttleSet22 (challenge split) |
| Architecture | Encoder–decoder | One causal model with the same components (TAA, rally + player extractors, gated fusion) and the paper's sizes (d = 32, 2 heads, feed-forward 64) |
| Training | Adam, lr 1e-4, 150 epochs | Adam, lr 1e-3, ≤ 80 epochs, best epoch by validation loss; the paper's schedule is also rerun |
| Repeats | 10 runs | 3 training seeds × 10 sampling runs |
| Metrics | Best-of-10 CE / MSE / MAE | Best-of-10, plus next-stroke (one step, true history) and the challenge's best-of-6 |

## Repository structure

```
code/
  data.py            load ShuttleSet22 into rallies; PyTorch dataset
  modules.py         prediction head (shot-type logits + bivariate Gaussian) and loss
  shuttlenet.py      paper-faithful ShuttleNet (TAA, extractors L/A/B, gated fusion with alpha and beta)
  shuttlenet_v1.py   our first interpretation of ShuttleNet (kept for comparison); also builds the Transformer baseline
  baselines.py       Markov (counting) and LSTM baselines
  train.py           train one model; saves results/<run>/{model.pt, log.csv, metrics.json}
  evaluate.py        next-stroke, rollout and best-of-K evaluation
  score.py           paper (best-of-10) and challenge (best-of-6) scoring; tau = 2/4/8 table
  run_ablations.py   all Table-2 ablations + baselines, 3 seeds each
  paper_schedule.py  ShuttleNet and LSTM with the paper's schedule (lr 1e-4, 150 epochs)
  case_study.py      same rally, different players; 20-player style check
  make_figures.py    figures in results/figures/
  app.py             interactive Streamlit demo
  reproduce.sh       reruns everything above
data/                ShuttleSet22 CSV files
results/             trained runs, metrics (scores.md, ablations.md, scores_tau.md, paper_schedule.md), figures, case study
  archive/           first ablation attempt (biased epoch-selection rule, kept for transparency)
poster/              presentation slides (PDF)
report/              two-page report (PDF)
run_demo.command     double-click launcher for the demo (macOS)
```

## How to run

Requires Python 3.9+. Everything runs on a laptop CPU.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Reproduce every result** (about 1.5 hours on a laptop CPU):

```bash
bash code/reproduce.sh
```

**Train or evaluate a single model:**

```bash
python code/train.py --model shuttlenet          # or lstm, transformer, markov, shuttlenet_v1
python code/train.py --model shuttlenet --no-taa  # an ablation (see --help for all options)
python code/score.py                              # score all saved runs
```

**Interactive demo:**

```bash
streamlit run code/app.py
```

Pick a real test rally, choose how many strokes the model sees (tau), and swap the players to see how
the forecast changes. For example, use rally 3175 with tau = 5 and set Side B to Player 10 (smash
about 68%) or Player 2 (smash about 24%).

## References

- W.-Y. Wang, H.-H. Shuai, K.-S. Chang, W.-C. Peng. *ShuttleNet: Position-aware Fusion of Rally
  Progress and Player Styles for Stroke Forecasting in Badminton.* AAAI 2022.
  Code: https://github.com/wywyWang/ShuttleNet
- CoachAI Badminton Challenge 2023, Track 2: Stroke Forecasting.
  https://github.com/wywyWang/CoachAI-Projects

## License

Code: MIT License (see [`LICENSE`](LICENSE)). The ShuttleSet22 data belongs to its authors and is
included only for reproducibility; see the CoachAI-Projects repository for its terms.

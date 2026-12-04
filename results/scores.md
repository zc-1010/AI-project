## Test set (510 rallies, 4 given strokes)

Our protocol (lower is better except acc):

| Run | next ce | next acc | next mae | rollout ce | rollout acc | rollout mae |
|---|---|---|---|---|---|---|
| markov | 1.110 | 0.513 | 0.734 | 1.952 | 0.228 | 0.801 |
| lstm | 1.042 | 0.549 | 0.661 | 1.923 | 0.237 | 0.744 |
| transformer | 1.043 | 0.544 | 0.669 | 1.920 | 0.236 | 0.810 |
| shuttlenet_v1 | 1.086 | 0.529 | 0.677 | 1.926 | 0.238 | 0.745 |
| shuttlenet | 1.140 | 0.498 | 0.737 | 1.937 | 0.227 | 0.805 |

Paper protocol, best-of-10, mean ± std over 10 sampling runs:

| Run | ce | mse | mae |
|---|---|---|---|
| markov | 1.930 ± 0.015 | 1.170 ± 0.028 | 0.815 ± 0.010 |
| lstm | 1.797 ± 0.013 | 1.028 ± 0.019 | 0.755 ± 0.009 |
| transformer | 1.771 ± 0.018 | 1.157 ± 0.029 | 0.800 ± 0.011 |
| shuttlenet_v1 | 1.766 ± 0.009 | 1.065 ± 0.018 | 0.772 ± 0.008 |
| shuttlenet | 1.713 ± 0.012 | 1.114 ± 0.015 | 0.793 ± 0.005 |

Challenge protocol, best-of-6, mean ± std over 10 sampling runs:

| Run | ce | mae | total (ce + mae) |
|---|---|---|---|
| markov | 2.109 ± 0.016 | 0.854 ± 0.011 | 2.963 ± 0.017 |
| lstm | 1.952 ± 0.019 | 0.784 ± 0.005 | 2.735 ± 0.017 |
| transformer | 1.929 ± 0.020 | 0.833 ± 0.011 | 2.762 ± 0.021 |
| shuttlenet_v1 | 1.923 ± 0.016 | 0.802 ± 0.007 | 2.725 ± 0.015 |
| shuttlenet | 1.834 ± 0.015 | 0.831 ± 0.007 | 2.665 ± 0.018 |

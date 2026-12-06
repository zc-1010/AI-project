## Test set (510 rallies, 4 given strokes)

Our protocol (lower is better except acc):

| Run | next ce | next acc | next mae | rollout ce | rollout acc | rollout mae |
|---|---|---|---|---|---|---|
| lstm | 1.026 | 0.557 | 0.657 | 1.949 | 0.234 | 0.745 |
| markov | 1.110 | 0.513 | 0.734 | 1.952 | 0.228 | 0.801 |
| shuttlenet | 1.078 | 0.530 | 0.688 | 1.946 | 0.238 | 0.788 |
| shuttlenet_v1 | 1.070 | 0.548 | 0.661 | 1.941 | 0.246 | 0.742 |
| transformer | 1.027 | 0.545 | 0.669 | 1.955 | 0.233 | 0.846 |

Paper protocol, best-of-10, mean ± std over 10 sampling runs:

| Run | ce | mse | mae |
|---|---|---|---|
| lstm | 1.837 ± 0.013 | 1.013 ± 0.019 | 0.745 ± 0.009 |
| markov | 1.930 ± 0.015 | 1.170 ± 0.028 | 0.815 ± 0.010 |
| shuttlenet | 1.854 ± 0.019 | 1.091 ± 0.017 | 0.775 ± 0.004 |
| shuttlenet_v1 | 1.865 ± 0.011 | 1.043 ± 0.019 | 0.755 ± 0.005 |
| transformer | 1.861 ± 0.017 | 1.217 ± 0.031 | 0.825 ± 0.011 |

Challenge protocol, best-of-6, mean ± std over 10 sampling runs:

| Run | ce | mae | total (ce + mae) |
|---|---|---|---|
| lstm | 2.006 ± 0.017 | 0.777 ± 0.008 | 2.783 ± 0.016 |
| markov | 2.109 ± 0.016 | 0.854 ± 0.011 | 2.963 ± 0.017 |
| shuttlenet | 2.018 ± 0.019 | 0.812 ± 0.004 | 2.830 ± 0.018 |
| shuttlenet_v1 | 2.030 ± 0.026 | 0.786 ± 0.005 | 2.816 ± 0.027 |
| transformer | 2.031 ± 0.021 | 0.853 ± 0.007 | 2.885 ± 0.021 |

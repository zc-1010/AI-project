# Does ShuttleNet Really Forecast Badminton Better? A Reproduction on ShuttleSet22

Zhengnan (Janet) Chen · STAT UN3108 Applied Deep Learning and AI · Columbia University · Fall 2026

Slides: [`poster/AI_Final_Presentation.pdf`](poster/AI_Final_Presentation.pdf) · Report: [`report/ZhengnanChen_ShuttleNet_2page_report.pdf`](report/ZhengnanChen_ShuttleNet_2page_report.pdf)

## 1. Introduction

As a competitive athlete, I am particularly interested in investigating how understanding each individual player's tendencies can help athletes anticipate their opponents' decisions and gain a competitive advantage. Specifically, in a sport like Badminton, two
players in the exact same rally situation might choose completely different approaches. One player might prefer to attack aggressively, whereas another player might prefer to play more defensively. Thus, for my final project, I chose to reproduce and
investigate ShuttleNet, a deep learning model introduced in the 2022 AAAI paper “ShuttleNet: Position-aware Fusion of Rally Progress and Player Style for Stroke Forecasting in Badminton” by Wei-Yao Wang, Hong-Han Shuai, Kai-Shiang Chang, Wen-Chih
Peng. The authors proposed a Transformer-based architecture that incorporates both the overall progression of a rally and individual
players’ playing style through type-area attention and a position-aware gated fusion mechanism. The paper's main contribution was
incorporating player-specific information into stroke forecasting instead of treating a rally as a separate sequence of strokes. My
reproduction of this paper aims to investigate whether incorporating a specific player’s style information improves forecasting
future performance over simpler sequence models and whether the model learns meaningful differences between each individual
player.

## 2. Live Demo

I did a demo using StreamLit. 

```bash
source .venv/bin/activate        # after the setup in section 6
streamlit run code/app.py        # opens http://localhost:8501
```

On macOS you can also double-click `run_demo.command`. Pick a real test rally, set how many strokes
the model sees (tau), and swap the players to watch the forecast change. Example: rally 3175, tau = 5,
Side B = Player 10 gives smash ≈ 68%; Player 2 gives ≈ 24%.

## 3. Chosen Result

The targeted research questions of this reproduction can be divided into three different aspects, which are whether ShuttleNet
outperforms simpler models, whether its individual architectural components contribute to the performance, and whether it actually
learns individual playing styles. Specifically, I targeted three results from the original paper. Table I compares ShuttleNet’s
forecasting performance against baseline models with different numbers of initial strokes. Table II presents an ablation study that
investigates the contribution of each individual architectural component. Furthermore, Figure 3 demonstrates the model’s ability to
capture differences in an individual's playing style. These relevant figures and tables are selected because all of these chosen results
are directly correlated to the paper's main contribution of incorporating player-specific information into stroke forecasting. In
particular, I also wanted to investigate whether the additional architectural complexity of ShuttleNet is necessary to improve
prediction performance and whether learning individual playing styles translates into more accurate forecasts.

## 4. GitHub Contents

```
code/      includes data loading, ShuttleNet, baselines, training, evaluation, figures, demo
data/      includes ShuttleSet22 files (train / val / test)
results/   trained runs, logs, metrics tables , figures, case study
poster/    includes presentation slides
report/    includes two-page report 
```

## 5. Re-implementation Details

For this project, I used ShuttleSet2 from the 2023 CoachAI Badminton Challenge, where ShuttleNet serves as the baseline. The
ShuttleSet2 dataset is provided by the original authors of the paper that developed the ShuttleNet model. Specifically, the data
utilized contains 3,128 rallies from 35 players, split into 2,268 training, 350 validation, and 510 test rallies.
The model is given the first four strokes of a badminton rally, including the shot type, where the shuttle landed, and which
player hit it. Then, for every predicted stroke, the model produces two different outputs which are subsequent shot types (10
different categories, landing coordinates of the shuttle on the court, and players’ information. Since the benchmark uses a different
match collection and split from the original paper, I chose to compare the models using the same data split to investigate whether
ShuttleNet’s original performance advantage still holds, rather than directly comparing numerical results with those reported in the
original paper.

## 6. Reproduction Steps

I implemented the ShuttleNet model in PyTorch using the original paper’s model dimensions, two attention heads, and two
layers. This retains its Type-Area Attention, rally, and player context extractors, and position-dependent gated fusion. I used a single
causal model instead of an encoder-decoder to ensure all models can be compared in a consistent framework. For comparison, I
compared a Markov counting baseline, LSTM, Transformer, and ShuttleNet along with nine ShuttleNet ablations. Each neural
model was trained with 3 different random seeds, resulting in 36 training runs. The predictions were evaluated using three different
methods. The first method is next-stroke prediction, where the model receives the actual history of a rally and predicts one stroke
ahead. The second method is best of 10, which is the original paper’s evaluation method, where the model generates ten possible
continuations of a rally and only the best-performing continuation is selected. The third method is best of 6, which follows the
badminton challenge’s evaluation protocol. For both metrics, a lower value indicates a better performance.


## 7. Results / Insights


Initially, ShuttleNet appeared to outperform the LSTM when the best training epoch was selected based on a sampled forecast
score. However, this evaluation method introduced considerable randomness. Thus, after switching to validation loss as a more
stable checkpoint selection criterion, as well as retraining all 36 runs, it is shown that ShuttleNet’s performance advantage becomes
smaller.
For next-stroke prediction, LSTM achieved the lowest CE (1.020), followed by Transformer (1.032), ShuttleNet (1.073), and
Markov (1.110). For landing-location prediction, a similar pattern is shown where LSTM achieved the lowest MAE of 0.657,
followed by Transformer (0.668), ShuttleNet (0.716), and Markov (0.734). Across the three training runs, ShuttleNet also exhibited
greater variation in landing-location prediction. The only metric under which ShuttleNet outperformed all three baselines was best-
of-10 CE, achieving 1.812 compared to LSTM's 1.846. Therefore, my results do not actually fully support the original paper’s claim
that ShuttleNet consistently outperforms simpler sequence models.
An ablation study was also conducted. The results showed that after removing individual architectural components, it actually
had little impact on next stroke predictions, with CE ranging from 1.066 to 1.075. However, interestingly, restricting ShuttleNet to
observing only one player’s strokes increases the CE of next stroke to 1.431 but only improves the CE of best of 10 to 1.637. This
could suggest that best of K can potentially favor prediction diversity rather than next stroke prediction accuracy, which highlights
how important the selection of evaluation metrics is. Further analysis across 20 players and 1,806 validations revealed a correlation
of 0.94 between predicted  and actual smash rates after a lob. This suggests that ShuttleNet learned meaningful differences in individual playing styles.


## 8. Conclusion

There are four main takeaways from my investigation. The first takeaway is that a simpler LSTM performs better at next-
step prediction. The second takeaway is that ShuttleNet’s advantage under best of 10 was relatively small and within observed
variance across training runs. The third takeaway is that best-of-k can potentially favor prediction diversity rather than actual
predictive accuracy. Finally, despite limitations, ShuttleNet successfully learns meaningful differences in individual playing styles.
I learned many lessons during this project. The most important lesson from this project was that model complexity itself
does not always guarantee better predictions. At the start of the project, ShuttleNet appeared to outperform simpler models;
however, after changing the checkpoint selection rule, it reduced the original model's advantage. This taught me the importance of
being more cautious and aware of consistent training procedures, appropriate baselines, and selection of evaluation metrics when
comparing different deep learning models. Moreover, I also learned that a model may capture meaningful patterns in the data
without necessarily improving the overall prediction accuracy.
From an athlete’s perspective, this project let me explore how deep learning can be applied to sports performance
analysis, especially for understanding opponents’ tendencies and preparing for upcoming competitions. Before taking this course,
I never imagined I could complete a project of this magnitude independently, given my limited experience with machine learning
and AI. More importantly, independently re-implementing a research paper, conducting experiments, interpreting results, and
demonstrating it with a live demo was a very rewarding experience. Throughout this course, I gained knowledge and technical
skills that will help me explore other practical applications of AI in the future.
This project is a partial reproduction of the paper rather than an exact measured replication of the original paper. There
are many limitations. The main limitations include using a different collection of matches, simplifying the encoder-decoder
architecture into a single model, using a shorter training procedure for the main experiments, and evaluating each model with only
three random seeds.
Potential future work and extensions include implementing the original encoder-decoder architecture and conducting
real-world experiments to investigate whether player style analysis is useful and beneficial for coaching and athletes. Potentially
develop the player style analysis into a more comprehensive scouting tool for coaches.

## 9. References

1. W.-Y. Wang, H.-H. Shuai, K.-S. Chang, W.-C. Peng. "ShuttleNet: Position-aware Fusion of Rally Progress and Player Styles for Stroke Forecasting in Badminton." *AAAI 2022*. [arXiv:2112.01044](https://arxiv.org/abs/2112.01044) · [code](https://github.com/wywyWang/ShuttleNet)
2. W.-Y. Wang, W.-W. Du, W.-C. Peng, T.-U. Ik. "Benchmarking Stroke Forecasting with Stroke-Level Badminton Dataset." *IJCAI 2024* (ShuttleSet22).
3. CoachAI Badminton Challenge 2023: https://github.com/wywyWang/CoachAI-Projects
4. A. Paszke et al. "PyTorch: An Imperative Style, High-Performance Deep Learning Library." *NeurIPS 2019*.
5. Streamlit: https://docs.streamlit.io/

## 10. Acknowledgements

This investigation was done for the final project for the STAT UN3108 Applied Deep Learning and AI course at
Columbia University. Thank you so much to the professor, TA, and authors of the ShuttleNet paper.


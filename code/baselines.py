"""Two baselines to compare ShuttleNet against.

MarkovBaseline : no deep learning. Counts how often each shot type follows each
                 other type in training, and the typical landing spot that follows.
LSTMBaseline   : a small recurrent network over (shot type, landing xy).
                 It deliberately has NO player information, so comparing it
                 with ShuttleNet shows whether modelling player style helps.

All models share one interface:
    model(player, shot, xy, next_player) -> dict from PredictionHead
where position t predicts stroke t+1, and next_player[t] is who hits stroke t+1.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data import NUM_TYPES, PAD
from modules import PredictionHead


class MarkovBaseline(nn.Module):
    """P(next type | current type), plus mean/std of the next landing spot.

    Landing y uses a fixed court frame: consecutive shots land on opposite
    halves, so the next y is predicted on the opposite side of the current one.
    """

    def __init__(self, rallies):
        super().__init__()
        counts = np.ones((NUM_TYPES, NUM_TYPES))          # +1 smoothing
        next_x = [[] for _ in range(NUM_TYPES)]
        next_abs_y = [[] for _ in range(NUM_TYPES)]
        for r in rallies:
            for cur, nxt, xy in zip(r["type"][:-1], r["type"][1:], r["xy"][1:]):
                counts[cur, nxt] += 1
                next_x[cur].append(xy[0])
                next_abs_y[cur].append(abs(xy[1]))
        counts[:, PAD] = 0
        probs = counts / counts.sum(1, keepdims=True)

        def stat(lists, fn, default):
            return torch.tensor([fn(v) if v else default for v in lists], dtype=torch.float32)

        self.register_buffer("log_probs", torch.log(torch.tensor(probs, dtype=torch.float32)))
        self.register_buffer("mean_x", stat(next_x, np.mean, 0.0))
        self.register_buffer("mean_abs_y", stat(next_abs_y, np.mean, 1.0))
        self.register_buffer("std_x", stat(next_x, np.std, 1.0))
        self.register_buffer("std_y", stat(next_abs_y, np.std, 1.0))

    def forward(self, player, shot, xy, next_player):
        side = -torch.sign(xy[..., 1])                      # next shot lands on the other half
        side = torch.where(side == 0, torch.ones_like(side), side)
        mu = torch.stack([self.mean_x[shot], side * self.mean_abs_y[shot]], -1)
        sigma = torch.stack([self.std_x[shot], self.std_y[shot]], -1).clamp(min=0.05)
        return {
            "type_logits": self.log_probs[shot],
            "mu": mu,
            "sigma": sigma,
            "rho": torch.zeros_like(xy[..., 0]),
        }


class LSTMBaseline(nn.Module):
    def __init__(self, d_model=64, num_layers=2, dropout=0.1):
        super().__init__()
        self.type_emb = nn.Embedding(NUM_TYPES, d_model, padding_idx=PAD)
        self.xy_proj = nn.Linear(2, d_model)
        self.lstm = nn.LSTM(d_model, d_model, num_layers, batch_first=True, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.head = PredictionHead(d_model)

    def forward(self, player, shot, xy, next_player):
        x = self.type_emb(shot) + F.relu(self.xy_proj(xy))
        h, _ = self.lstm(self.dropout(x))
        return self.head(self.dropout(h))

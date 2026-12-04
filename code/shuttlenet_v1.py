"""ShuttleNet v1: our FIRST interpretation of ShuttleNet, kept for comparison.

Superseded by shuttlenet.py, which follows the paper more closely (Type-Area
Attention, player A/B streams, the paper's PGFN equations). This version is
also used for the plain causal "transformer" baseline (no player information).

Original description:

Idea: the next stroke depends on two things,
  1. rally progress  - what has happened so far in this rally, and
  2. player style    - the habits of the two players,
and how much each matters depends on how far into the rally we are.

Architecture (every stream is causal: position t only sees strokes 1..t):

  stroke t = shot-type embedding + landing-xy embedding (+ player embedding)
      |
      +--> Rally Extractor : Transformer over the whole rally         -> h_rally[t]
      |
      +--> Player Extractor: the SAME Transformer run separately on    -> h_self[t]
             each player's own strokes (odd strokes / even strokes)      h_opp[t]
             h_self = context of the player who hits stroke t+1
             h_opp  = context of the player who just hit stroke t
      |
  Position-aware Gated Fusion:
      g_i      = sigmoid(W_i [h_rally; h_self; h_opp])      per-feature gate, i in {rally, self, opp}
      a_i(t)   = softmax over i of a learned score for stroke position t
      fused[t] = sum_i a_i(t) * g_i * tanh(U_i h_i[t])
      |
  + embedding of the player who hits stroke t+1  ->  PredictionHead (type + 2-D Gaussian)

Differences from the paper (mention these in the report):
  * The paper uses an encoder for the given strokes and a decoder for the
    forecast. Here a single causal model predicts the next stroke at every
    position, which lets one model serve both training and rollout.
  * The paper's exact fusion equations may differ in detail; this follows its
    description (gates over rally / player contexts, weighted by position).
  * Sizes (d_model=64, 2 layers, 2 heads) are chosen for this small dataset.

Switches for ablations:
  use_player_emb=False and use_player_stream=False -> plain causal Transformer
  use_player_stream=False                           -> rally stream only, plus player embeddings
  fusion="concat"                                   -> replace gated fusion with concat + linear
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from data import NUM_PLAYERS, NUM_TYPES, PAD
from modules import PredictionHead

MAX_POS = 128


def sinusoidal(T, d, device):
    pos = torch.arange(T, device=device).unsqueeze(1)
    div = torch.exp(torch.arange(0, d, 2, device=device) * (-math.log(10000.0) / d))
    pe = torch.zeros(T, d, device=device)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
    return pe


class CausalTransformer(nn.Module):
    def __init__(self, d_model, num_layers, num_heads, dropout):
        super().__init__()
        layer = nn.TransformerEncoderLayer(d_model, num_heads, 4 * d_model, dropout,
                                           batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)

    def forward(self, x):
        T = x.shape[1]
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
        return self.tf(x + sinusoidal(T, x.shape[-1], x.device), mask=causal)


class ShuttleNetV1(nn.Module):
    def __init__(self, d_model=64, num_layers=2, num_heads=2, dropout=0.1,
                 use_player_emb=True, use_player_stream=True, fusion="gated"):
        super().__init__()
        self.use_player_emb = use_player_emb
        self.use_player_stream = use_player_stream
        self.fusion = fusion
        self.type_emb = nn.Embedding(NUM_TYPES, d_model, padding_idx=PAD)
        self.xy_proj = nn.Linear(2, d_model)
        if use_player_emb:
            self.player_emb = nn.Embedding(NUM_PLAYERS, d_model, padding_idx=PAD)
            self.target_player_emb = nn.Embedding(NUM_PLAYERS, d_model, padding_idx=PAD)
        self.dropout = nn.Dropout(dropout)
        self.rally_tf = CausalTransformer(d_model, num_layers, num_heads, dropout)

        n_streams = 3 if use_player_stream else 1
        if use_player_stream:
            self.player_tf = CausalTransformer(d_model, num_layers, num_heads, dropout)
        if fusion == "gated":
            self.gates = nn.ModuleList(nn.Linear(n_streams * d_model, d_model) for _ in range(n_streams))
            self.transforms = nn.ModuleList(nn.Linear(d_model, d_model) for _ in range(n_streams))
            self.position_scores = nn.Embedding(MAX_POS, n_streams)
            nn.init.zeros_(self.position_scores.weight)          # start with equal weights
        elif fusion == "concat":
            self.merge = nn.Linear(n_streams * d_model, d_model)
        else:
            raise ValueError(f"unknown fusion {fusion!r}")
        self.head = PredictionHead(d_model)

    def _player_contexts(self, x):
        """Run the player Transformer on each player's strokes separately.

        Returns h_self, h_opp of shape (B, T, d). At position t, h_self holds the
        latest context of the player hitting stroke t+1 (the one who hit t-1),
        h_opp that of the player who hit stroke t. Zeros where no stroke exists yet.
        """
        B, T, d = x.shape
        t = torch.arange(T, device=x.device)
        per_parity = []
        for k in (0, 1):                                  # k=0: strokes 1,3,5..  k=1: strokes 2,4,6..
            h = self.player_tf(x[:, k::2])                # that player's own strokes, in order
            j = torch.div(t - k, 2, rounding_mode="floor")  # their latest stroke at or before t
            valid = (t >= k).view(1, T, 1)
            per_parity.append(h[:, j.clamp(min=0)] * valid)
        own = torch.where((t % 2 == 0).view(1, T, 1), per_parity[0], per_parity[1])
        other = torch.where((t % 2 == 0).view(1, T, 1), per_parity[1], per_parity[0])
        return other, own                                 # next hitter = the other one

    def forward(self, player, shot, xy, next_player, return_weights=False):
        x = self.type_emb(shot) + F.relu(self.xy_proj(xy))
        if self.use_player_emb:
            x = x + self.player_emb(player)
        x = self.dropout(x)

        streams = [self.rally_tf(x)]
        if self.use_player_stream:
            streams += list(self._player_contexts(x))

        weights = None
        if self.fusion == "gated":
            T = x.shape[1]
            cat = torch.cat(streams, -1)
            pos = torch.arange(T, device=x.device).clamp(max=MAX_POS - 1)
            weights = self.position_scores(pos).softmax(-1)          # (T, n_streams)
            fused = sum(weights[:, i].view(1, T, 1) * torch.sigmoid(gate(cat)) * torch.tanh(tr(h))
                        for i, (gate, tr, h) in enumerate(zip(self.gates, self.transforms, streams)))
        else:
            fused = self.merge(torch.cat(streams, -1))

        if self.use_player_emb:
            fused = fused + self.target_player_emb(next_player)
        out = self.head(self.dropout(fused))
        if return_weights:
            out["fusion_weights"] = weights
        return out

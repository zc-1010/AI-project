"""ShuttleNet re-implementation (Wang et al., AAAI 2022), following the paper.

Idea: the next stroke depends on
  1. rally progress  - what has happened so far in this rally, and
  2. player style    - the habits of each of the two players,
and how much each matters depends on the position in the rally.

Embeddings (paper Eq. 1-2): the shot type and the landing area are kept as two
SEPARATE streams, each with the hitter's player embedding and a positional
encoding added:
    e_s = type_emb(shot)      + player_emb + pos
    e_a = relu(W_a [x, y])    + player_emb + pos

Type-Area Attention, TAA (Eq. 3-7): attention scores add four interactions,
    score = (Qa Ka^T + Qa Ks^T + Qs Ka^T + Qs Ks^T) / sqrt(4 d_head)
and attend over (Va + Vs). TAA replaces the FIRST self-attention layer of each
extractor; later layers are standard Transformer layers.

Extractors (all causal: position t only sees strokes 1..t):
    L : Rally Extractor (TRE) over the whole rally
    A : Player Extractor (TPE) over player A's strokes (strokes 1, 3, 5, ...)
    B : the same TPE (shared weights) over player B's strokes (2, 4, 6, ...)
    At position t, A and B hold that player's latest context at or before t.

Position-aware Gated Fusion Network, PGFN (Eq. 11-15), for X in {A, B, L}:
    h~_X    = tanh(W_X h_X)
    alpha_X = sigmoid(W~_X [h~_A; h~_B; h~_L])      information weights
    beta_X  = learned vector for each stroke position  position weights
    z       = sigmoid(sum_X beta_X * alpha_X * h~_X)
Prediction (Eq. 16-17): head(z + embedding of the player who hits next).

Differences from the paper (mention these in the report):
  * The paper uses an encoder over the given strokes and a decoder over the
    forecast. Here one causal model predicts the next stroke at every
    position, so a single network handles training and rollout.
  * Number of layers is not stated in the paper; we use 2 (TAA + 1 standard).
  * We train with lr 1e-3 and early stopping instead of lr 1e-4 for 150 epochs.

Switches used for the paper's ablations (Table 2):
  streams="LB" (w/o A), "LA" (w/o B), "AB" (w/o L), "L" (w/o A+B), ...
  use_alpha=False (w/o alpha), use_beta=False (w/o beta), use_taa=False (w/o TAA)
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


def causal_mask(T, device):
    return torch.triu(torch.ones(T, T, dtype=torch.bool, device=device), 1)   # True = blocked


class TypeAreaAttention(nn.Module):
    """Multi-head attention over separate type and area streams (paper Eq. 3-7)."""

    def __init__(self, d_model, num_heads, dropout):
        super().__init__()
        self.h, self.dh = num_heads, d_model // num_heads
        self.proj = nn.ModuleDict({n: nn.Linear(d_model, d_model)
                                   for n in ("q_s", "k_s", "v_s", "q_a", "k_a", "v_a")})
        self.out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, e_s, e_a):
        B, T, d = e_s.shape
        split = lambda x: x.view(B, T, self.h, self.dh).transpose(1, 2)        # (B, h, T, dh)
        q_s, k_s, v_s = (split(self.proj[n](e_s)) for n in ("q_s", "k_s", "v_s"))
        q_a, k_a, v_a = (split(self.proj[n](e_a)) for n in ("q_a", "k_a", "v_a"))
        q_s_plus_a, k_s_plus_a = q_s + q_a, k_s + k_a
        # (Qa + Qs)(Ka + Ks)^T expands to exactly the four terms of the paper.
        scores = q_s_plus_a @ k_s_plus_a.transpose(-1, -2) / math.sqrt(4 * self.dh)
        scores = scores.masked_fill(causal_mask(T, e_s.device), float("-inf"))
        attn = self.dropout(scores.softmax(-1))
        out = (attn @ (v_a + v_s)).transpose(1, 2).reshape(B, T, d)
        return self.out(out)


class TAALayer(nn.Module):
    """First extractor layer: Type-Area Attention + feed-forward (pre-norm residual)."""

    def __init__(self, d_model, num_heads, dropout):
        super().__init__()
        self.norm_s, self.norm_a, self.norm_ff = (nn.LayerNorm(d_model) for _ in range(3))
        self.attn = TypeAreaAttention(d_model, num_heads, dropout)
        self.ff = nn.Sequential(nn.Linear(d_model, 2 * d_model), nn.ReLU(), nn.Dropout(dropout),
                                nn.Linear(2 * d_model, d_model))
        self.dropout = nn.Dropout(dropout)

    def forward(self, e_s, e_a):
        x = e_s + e_a + self.dropout(self.attn(self.norm_s(e_s), self.norm_a(e_a)))
        return x + self.dropout(self.ff(self.norm_ff(x)))


class Extractor(nn.Module):
    """Causal Transformer over a stroke sequence given as (type stream, area stream)."""

    def __init__(self, d_model, num_layers, num_heads, dropout, use_taa):
        super().__init__()
        self.taa = TAALayer(d_model, num_heads, dropout) if use_taa else None
        n_standard = num_layers - 1 if use_taa else num_layers
        layer = nn.TransformerEncoderLayer(d_model, num_heads, 2 * d_model, dropout,
                                           batch_first=True, norm_first=True)
        self.layers = nn.TransformerEncoder(layer, n_standard, enable_nested_tensor=False) \
            if n_standard > 0 else None

    def forward(self, e_s, e_a):
        T, d = e_s.shape[1], e_s.shape[2]
        pe = sinusoidal(T, d, e_s.device)
        e_s, e_a = e_s + pe, e_a + pe
        x = self.taa(e_s, e_a) if self.taa is not None else e_s + e_a
        if self.layers is not None:
            x = self.layers(x, mask=causal_mask(T, x.device))
        return x


class ShuttleNet(nn.Module):
    def __init__(self, d_model=32, num_layers=2, num_heads=2, dropout=0.1, streams="LAB",
                 use_alpha=True, use_beta=True, use_taa=True, fusion="gated"):
        super().__init__()
        assert streams and set(streams) <= set("LAB"), streams
        self.streams, self.use_alpha, self.use_beta, self.fusion = streams, use_alpha, use_beta, fusion
        self.type_emb = nn.Embedding(NUM_TYPES, d_model, padding_idx=PAD)
        self.area_proj = nn.Linear(2, d_model)
        self.player_emb = nn.Embedding(NUM_PLAYERS, d_model, padding_idx=PAD)
        self.dropout = nn.Dropout(dropout)
        if "L" in streams:
            self.rally_ext = Extractor(d_model, num_layers, num_heads, dropout, use_taa)
        if "A" in streams or "B" in streams:
            self.player_ext = Extractor(d_model, num_layers, num_heads, dropout, use_taa)

        n = len(streams)
        if fusion == "gated":
            self.W = nn.ModuleDict({x: nn.Linear(d_model, d_model) for x in streams})
            if use_alpha:
                self.W_alpha = nn.ModuleDict({x: nn.Linear(n * d_model, d_model) for x in streams})
            if use_beta:
                self.beta = nn.ParameterDict({x: nn.Parameter(torch.ones(MAX_POS, d_model)) for x in streams})
        elif fusion == "concat":
            self.merge = nn.Linear(n * d_model, d_model)
        else:
            raise ValueError(f"unknown fusion {fusion!r}")
        self.head = PredictionHead(d_model)

    def _player_contexts(self, e_s, e_a):
        """Player A (strokes 1,3,5..) and B (2,4,6..) contexts, aligned to every position t."""
        B, T, d = e_s.shape
        t = torch.arange(T, device=e_s.device)
        out = {}
        for name, k in (("A", 0), ("B", 1)):
            if name not in self.streams or T <= k:
                out[name] = torch.zeros_like(e_s)
                continue
            h = self.player_ext(e_s[:, k::2], e_a[:, k::2])           # that player's own strokes
            j = torch.div(t - k, 2, rounding_mode="floor")             # their latest stroke <= t
            out[name] = h[:, j.clamp(min=0)] * (t >= k).view(1, T, 1)  # zeros before their first stroke
        return out

    def forward(self, player, shot, xy, next_player, return_weights=False):
        p = self.player_emb(player)
        e_s = self.dropout(self.type_emb(shot) + p)
        e_a = self.dropout(F.relu(self.area_proj(xy)) + p)

        h = {}
        if "L" in self.streams:
            h["L"] = self.rally_ext(e_s, e_a)
        if "A" in self.streams or "B" in self.streams:
            h.update({k: v for k, v in self._player_contexts(e_s, e_a).items() if k in self.streams})

        T = shot.shape[1]
        weights = None
        if self.fusion == "gated":
            ht = {x: torch.tanh(self.W[x](h[x])) for x in self.streams}
            cat = torch.cat([ht[x] for x in self.streams], -1)
            pos = torch.arange(T, device=shot.device).clamp(max=MAX_POS - 1)
            total, weights = 0, {}
            for x in self.streams:
                alpha = torch.sigmoid(self.W_alpha[x](cat)) if self.use_alpha else 1.0
                beta = self.beta[x][pos].unsqueeze(0) if self.use_beta else 1.0
                total = total + beta * alpha * ht[x]
                weights[x] = (alpha, beta)
            z = torch.sigmoid(total)
        else:
            z = self.merge(torch.cat([h[x] for x in self.streams], -1))

        out = self.head(self.dropout(z + self.player_emb(next_player)))
        if return_weights:
            out["fusion_weights"] = weights
        return out

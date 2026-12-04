"""Pieces shared by every model: the prediction head and the training loss.

Every model maps a rally prefix to one hidden vector per stroke, and the
PredictionHead turns each vector into a forecast of the NEXT stroke:
    type_logits : scores over the shot types (softmax -> probabilities)
    mu, sigma, rho : a 2-D Gaussian over the landing position, i.e. a centre
                     (mu), a spread per axis (sigma) and a tilt (rho).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from data import NUM_TYPES, PAD


class PredictionHead(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.type_out = nn.Linear(d_model, NUM_TYPES)
        self.xy_out = nn.Linear(d_model, 5)   # mu_x, mu_y, log_sigma_x, log_sigma_y, rho

    def forward(self, h):
        logits = self.type_out(h)
        # PAD is never a real answer: make its probability zero.
        logits = logits.masked_fill(
            F.one_hot(torch.tensor(PAD), NUM_TYPES).bool().to(h.device), float("-inf"))
        g = self.xy_out(h)
        return {
            "type_logits": logits,
            "mu": g[..., 0:2],
            "sigma": torch.exp(g[..., 2:4].clamp(-5, 3)),
            "rho": torch.tanh(g[..., 4]) * 0.95,   # keep away from +-1 for stability
        }


def bivariate_nll(out, xy):
    """Negative log-likelihood of the true landing xy under the predicted Gaussian."""
    dx = (xy[..., 0] - out["mu"][..., 0]) / out["sigma"][..., 0]
    dy = (xy[..., 1] - out["mu"][..., 1]) / out["sigma"][..., 1]
    rho = out["rho"]
    one_minus_r2 = 1 - rho ** 2
    z = dx ** 2 + dy ** 2 - 2 * rho * dx * dy
    return (math.log(2 * math.pi)
            + torch.log(out["sigma"]).sum(-1)
            + 0.5 * torch.log(one_minus_r2)
            + z / (2 * one_minus_r2))


def stroke_loss(out, type_target, xy_target, mask):
    """Training loss = shot-type cross-entropy + landing-position NLL, on real strokes only."""
    ce = F.cross_entropy(out["type_logits"][mask], type_target[mask])
    nll = bivariate_nll(out, xy_target)[mask].mean()
    return ce + nll, ce, nll

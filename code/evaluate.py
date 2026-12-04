"""Evaluate a model on the forecasting task (strokes 5, 6, ... of each rally).

Two settings, both scored only on the strokes after the 4 given ones:

  next-stroke : the model always sees the TRUE history and predicts one stroke
                ahead ("teacher forcing"). Measures pure one-step skill.
  rollout     : the real task. The model sees only the 4 given strokes, then
                forecasts the rest of the rally, feeding its own predictions
                back in as history. One wrong guess can send a single forecast
                down the wrong path, so we sample K possible futures (a type
                from the softmax and a spot from the Gaussian at each step) and
                average their predictions: the forecast for stroke n is the
                mean of the K probability vectors and of the K Gaussian centres.
                (Following only the single most likely path made the score get
                WORSE as the model trained, because confident models are
                punished hardest when an early guess is wrong.)

Metrics, averaged over all forecast strokes:
  ce   : cross-entropy of the true shot type (lower is better)
  acc  : how often the most likely type is the true one (higher is better)
  mae  : |dx| + |dy| between predicted centre and true landing (lower is better)
  dist : straight-line distance, same idea as mae (lower is better)
"""

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import N_GIVEN, RallyDataset, collate_rallies


def _score(probs, mu, type_true, xy_true, keep):
    """Sum of each metric over the strokes where `keep` is True."""
    p_true = probs[keep].gather(-1, type_true[keep].unsqueeze(-1)).squeeze(-1)
    ce = -torch.log(p_true.clamp(min=1e-8)).sum()
    acc = (probs[keep].argmax(-1) == type_true[keep]).sum()
    diff = (mu[keep] - xy_true[keep]).abs()
    mae = diff.sum(-1).sum()
    dist = diff.pow(2).sum(-1).sqrt().sum()
    return torch.stack([ce, acc.float(), mae, dist]), keep.sum()


def _sample_xy(out, gen):
    """Draw one landing spot from each predicted 2-D Gaussian."""
    z = torch.randn(out["mu"].shape, generator=gen).to(out["mu"].device)
    rho = out["rho"]
    zy = rho * z[..., 0] + torch.sqrt(1 - rho ** 2) * z[..., 1]   # correlate the two axes
    return out["mu"] + out["sigma"] * torch.stack([z[..., 0], zy], -1)


@torch.no_grad()
def evaluate(model, rallies, device="cpu", batch_size=64, num_samples=10, seed=0):
    model.eval()
    gen = torch.Generator().manual_seed(seed)   # same samples every time -> comparable scores
    K = num_samples
    loader = DataLoader(RallyDataset(rallies), batch_size=batch_size,
                        shuffle=False, collate_fn=collate_rallies)
    totals = {"next": torch.zeros(4), "rollout": torch.zeros(4)}
    count = 0
    for b in loader:
        player, shot, xy, mask = (b[k].to(device) for k in ("player", "type", "xy", "mask"))
        T = shot.shape[1]

        # --- next-stroke (teacher forcing): one forward pass over the true rally.
        out = model(player[:, :-1], shot[:, :-1], xy[:, :-1], player[:, 1:])
        keep = mask[:, 1:].clone()
        keep[:, : N_GIVEN - 1] = False          # only score strokes 5, 6, ...
        s, n = _score(out["type_logits"].softmax(-1), out["mu"], shot[:, 1:], xy[:, 1:], keep)
        totals["next"] += s.cpu()
        count += int(n)

        # --- rollout: K sampled futures per rally, starting from the 4 given strokes.
        B = shot.shape[0]
        rep = lambda x: x.repeat_interleave(K, 0)                    # (B, ...) -> (B*K, ...)
        players = rep(player)
        p, t, q = players[:, :N_GIVEN], rep(shot[:, :N_GIVEN]), rep(xy[:, :N_GIVEN])
        for step in range(N_GIVEN, T):
            out = model(p, t, q, players[:, 1: step + 1])
            last = {k: v[:, -1] for k, v in out.items()}
            probs = last["type_logits"].softmax(-1)
            # Average the K futures of each rally into one forecast, then score it.
            s, _ = _score(probs.view(B, K, -1).mean(1), last["mu"].view(B, K, 2).mean(1),
                          shot[:, step], xy[:, step], mask[:, step])
            totals["rollout"] += s.cpu()
            # Extend every sampled future by one sampled stroke.
            next_type = torch.multinomial(probs.cpu(), 1, generator=gen).to(device)
            p = torch.cat([p, players[:, step: step + 1]], 1)        # hitter is known
            t = torch.cat([t, next_type], 1)
            q = torch.cat([q, _sample_xy(last, gen).unsqueeze(1)], 1)

    names = ("ce", "acc", "mae", "dist")
    return {mode: {k: float(v) / count for k, v in zip(names, tot)}
            for mode, tot in totals.items()}


def format_metrics(m):
    return "  ".join(
        f"{mode}: ce {v['ce']:.3f} acc {v['acc']:.3f} mae {v['mae']:.3f}"
        for mode, v in m.items())

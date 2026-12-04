"""Evaluate a model on the forecasting task (strokes 5, 6, ... of each rally).

Every setting is scored only on the strokes after the 4 given ones. Errors on
landing position are per coordinate: mae = (|dx| + |dy|) / 2 and
mse = (dx^2 + dy^2) / 2, matching the scale of the CoachAI challenge results.
(Before this change, mae was |dx| + |dy|; per-epoch numbers in older log.csv
files are on that scale, i.e. twice as large.)

1. next-stroke : the model always sees the TRUE history and predicts one stroke
                 ahead ("teacher forcing"). Measures pure one-step skill.

2. rollout     : the real task. The model sees only the 4 given strokes, then
                 forecasts the rest of the rally, feeding its own predictions
                 back in. We sample K possible futures (a type from the softmax
                 and a spot from the Gaussian at each step) and AVERAGE them:
                 the forecast for stroke n is the mean of the K probability
                 vectors and of the K Gaussian centres. This is an honest
                 measure of the model's uncertainty. (Following only the single
                 most likely path made the score get WORSE as the model
                 trained, because confident models are punished hardest when
                 an early guess is wrong.)

3. best-of-K   : the protocol of the paper and of the CoachAI challenge. Using
                 the same K sampled futures, score each one on its own: ce of
                 the true types along that future, and the error of its sampled
                 landing spots. For each rally keep the future with the lowest
                 ce + mae, then average over rallies. The paper uses K = 10
                 (and reports mse), the challenge K = 6 (score = ce + mae).
                 Best-of-K rewards diversity: it is always better than a
                 single guess, so only compare it with other best-of-K numbers.
"""

import torch
from torch.utils.data import DataLoader

from data import N_GIVEN, RallyDataset, collate_rallies


def _score(probs, mu, type_true, xy_true, keep):
    """Sum of ce, acc, mae, mse over the strokes where `keep` is True."""
    p_true = probs[keep].gather(-1, type_true[keep].unsqueeze(-1)).squeeze(-1)
    ce = -torch.log(p_true.clamp(min=1e-8)).sum()
    acc = (probs[keep].argmax(-1) == type_true[keep]).sum()
    err = mu[keep] - xy_true[keep]
    mae = err.abs().mean(-1).sum()
    mse = err.pow(2).mean(-1).sum()
    return torch.stack([ce, acc.float(), mae, mse]), keep.sum()


def _sample_xy(out, gen):
    """Draw one landing spot from each predicted 2-D Gaussian."""
    z = torch.randn(out["mu"].shape, generator=gen).to(out["mu"].device)
    rho = out["rho"]
    zy = rho * z[..., 0] + torch.sqrt(1 - rho ** 2) * z[..., 1]   # correlate the two axes
    return out["mu"] + out["sigma"] * torch.stack([z[..., 0], zy], -1)


@torch.no_grad()
def evaluate(model, rallies, device="cpu", batch_size=64, num_samples=10, seed=0, n_given=N_GIVEN):
    """Return {"next": {...}, "rollout": {...}, "best_of_k": {...}} averaged metrics.

    n_given: how many strokes the model is shown before forecasting (the paper's tau).
    Every rally must be longer than n_given.
    """
    assert all(len(r["type"]) > n_given for r in rallies), "some rallies are too short for n_given"
    model.eval()
    gen = torch.Generator().manual_seed(seed)   # same samples every time -> comparable scores
    K = num_samples
    loader = DataLoader(RallyDataset(rallies), batch_size=batch_size,
                        shuffle=False, collate_fn=collate_rallies)
    totals = {"next": torch.zeros(4), "rollout": torch.zeros(4)}
    best_totals, n_strokes, n_rallies = torch.zeros(3), 0, 0
    for b in loader:
        player, shot, xy, mask = (b[k].to(device) for k in ("player", "type", "xy", "mask"))
        B, T = shot.shape

        # --- 1. next-stroke (teacher forcing): one forward pass over the true rally.
        out = model(player[:, :-1], shot[:, :-1], xy[:, :-1], player[:, 1:])
        keep = mask[:, 1:].clone()
        keep[:, : n_given - 1] = False          # only score strokes after the given ones
        s, n = _score(out["type_logits"].softmax(-1), out["mu"], shot[:, 1:], xy[:, 1:], keep)
        totals["next"] += s.cpu()
        n_strokes += int(n)

        # --- 2 & 3. K sampled futures per rally, starting from the given strokes.
        rep = lambda x: x.repeat_interleave(K, 0)                    # (B, ...) -> (B*K, ...)
        players, shots_k, xy_k, mask_k = rep(player), rep(shot), rep(xy), rep(mask)
        p, t, q = players[:, :n_given], shots_k[:, :n_given], xy_k[:, :n_given]
        per_sample = torch.zeros(B * K, 3, device=device)            # summed ce, mae, mse
        for step in range(n_given, T):
            out = model(p, t, q, players[:, 1: step + 1])
            last = {k: v[:, -1] for k, v in out.items()}
            probs = last["type_logits"].softmax(-1)

            # 2. rollout: average the K futures of each rally into one forecast.
            s, _ = _score(probs.view(B, K, -1).mean(1), last["mu"].view(B, K, 2).mean(1),
                          shot[:, step], xy[:, step], mask[:, step])
            totals["rollout"] += s.cpu()

            # Extend every sampled future by one sampled stroke.
            next_type = torch.multinomial(probs.cpu(), 1, generator=gen).to(device)
            next_xy = _sample_xy(last, gen)

            # 3. best-of-K: score each future's own prediction for this stroke.
            valid = mask_k[:, step].float()
            ce = -torch.log(probs.gather(-1, shots_k[:, step: step + 1]).squeeze(-1).clamp(min=1e-8))
            err = next_xy - xy_k[:, step]
            per_sample += torch.stack([ce, err.abs().mean(-1), err.pow(2).mean(-1)], -1) * valid[:, None]

            p = torch.cat([p, players[:, step: step + 1]], 1)        # hitter is known
            t = torch.cat([t, next_type], 1)
            q = torch.cat([q, next_xy.unsqueeze(1)], 1)

        # Pick, for each rally, the future with the lowest ce + mae.
        n_forecast = (mask.sum(1) - n_given).clamp(min=1).float()
        per_sample = per_sample.view(B, K, 3) / n_forecast.view(B, 1, 1)
        best = (per_sample[..., 0] + per_sample[..., 1]).argmin(1)
        best_totals += per_sample[torch.arange(B), best].sum(0).cpu()
        n_rallies += B

    names = ("ce", "acc", "mae", "mse")
    result = {mode: {k: float(v) / n_strokes for k, v in zip(names, tot)}
              for mode, tot in totals.items()}
    ce, mae, mse = (best_totals / n_rallies).tolist()
    result["best_of_k"] = {"k": K, "ce": ce, "mae": mae, "mse": mse, "total": ce + mae}
    return result


def format_metrics(m):
    parts = [f"{mode}: ce {m[mode]['ce']:.3f} acc {m[mode]['acc']:.3f} mae {m[mode]['mae']:.3f}"
             for mode in ("next", "rollout")]
    b = m["best_of_k"]
    parts.append(f"best-of-{b['k']}: ce {b['ce']:.3f} mae {b['mae']:.3f} mse {b['mse']:.3f}")
    return "  ".join(parts)

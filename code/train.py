"""Train a model and evaluate it on val and test.

Examples (run from the repo root, with .venv activated):
    python code/train.py --model markov
    python code/train.py --model lstm --epochs 40
    python code/train.py --model shuttlenet                   # paper-faithful ShuttleNet
    python code/train.py --model shuttlenet_v1                # our first interpretation
    python code/train.py --model transformer                  # plain causal Transformer, no players
    python code/train.py --model shuttlenet --streams LB --run-name abl_no_A   # paper ablation "w/o A"

Everything for a run is saved in results/<run name>/:
    best.pt      model weights from the epoch with the best validation score
    log.csv      training loss and validation metrics after every epoch
    metrics.json final val and test metrics of the best model, plus settings

The best epoch is picked by VALIDATION LOSS: the same loss as in training
(shot-type cross-entropy + landing-position NLL), on the val rallies' true
strokes. It is cheap and stable, so every model gets a fair training length.

(Our first rule picked the epoch with the best sampled rollout score. That
score is noisy, so some runs stopped after ~12 epochs and others never
stopped, which biased the ablation study. `--select rollout` restores it.)
"""

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from baselines import LSTMBaseline, MarkovBaseline
from data import RallyDataset, collate_rallies, load_rallies
from evaluate import evaluate, format_metrics
from modules import stroke_loss
from shuttlenet import ShuttleNet
from shuttlenet_v1 import ShuttleNetV1

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def build_model(name, train_rallies, args):
    # getattr with defaults: runs saved before an option existed still load.
    d = getattr(args, "d_model", None)
    dropout = getattr(args, "dropout", 0.1)
    if name == "markov":
        return MarkovBaseline(train_rallies)
    if name == "lstm":
        return LSTMBaseline(d_model=d or 64, dropout=dropout)
    if name == "shuttlenet":
        return ShuttleNet(d_model=d or 32, dropout=dropout,
                          streams=getattr(args, "streams", "LAB"),
                          use_alpha=not getattr(args, "no_alpha", False),
                          use_beta=not getattr(args, "no_beta", False),
                          use_taa=not getattr(args, "no_taa", False),
                          fusion=getattr(args, "fusion", "gated"))
    if name == "shuttlenet_v1":
        return ShuttleNetV1(d_model=d or 64, dropout=dropout, fusion=getattr(args, "fusion", "gated"),
                            use_player_stream=not getattr(args, "no_player_stream", False))
    if name == "transformer":
        return ShuttleNetV1(d_model=d or 64, dropout=dropout,
                            use_player_emb=False, use_player_stream=False, fusion="concat")
    raise ValueError(f"unknown model {name!r}")


def val_score(m):
    """Old selection rule (--select rollout): sampled rollout ce + mae."""
    return m["rollout"]["ce"] + m["rollout"]["mae"]


@torch.no_grad()
def val_loss(model, rallies, device, batch_size=128):
    """Training loss (ce + nll) on the true val rallies, averaged over strokes."""
    model.eval()
    loader = DataLoader(RallyDataset(rallies), batch_size=batch_size, collate_fn=collate_rallies)
    total, ce_sum, n = 0.0, 0.0, 0
    for b in loader:
        player, shot, xy, mask = (b[k].to(device) for k in ("player", "type", "xy", "mask"))
        out = model(player[:, :-1], shot[:, :-1], xy[:, :-1], player[:, 1:])
        loss, ce, _ = stroke_loss(out, shot[:, 1:], xy[:, 1:], mask[:, 1:])
        k = int(mask[:, 1:].sum())
        total, ce_sum, n = total + loss.item() * k, ce_sum + ce.item() * k, n + k
    return total / n, ce_sum / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["markov", "lstm", "transformer", "shuttlenet_v1", "shuttlenet"])
    ap.add_argument("--run-name", default=None, help="folder name under results/ (default: model name)")
    ap.add_argument("--epochs", type=int, default=80, help="maximum number of epochs")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--d-model", type=int, default=None,
                    help="hidden size (default: 32 for shuttlenet as in the paper, 64 otherwise)")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--max-len", type=int, default=40, help="cut training rallies to this many strokes")
    ap.add_argument("--patience", type=int, default=10, help="stop after this many epochs without improvement")
    ap.add_argument("--select", default="val_loss", choices=["val_loss", "rollout"],
                    help="how to pick the best epoch (see the top of this file)")
    ap.add_argument("--fusion", default="gated", choices=["gated", "concat"],
                    help="ShuttleNet: paper's gated fusion (PGFN) or plain concat + linear")
    ap.add_argument("--streams", default="LAB",
                    help="shuttlenet: which contexts to fuse, L=rally A/B=players (ablations: LB, LA, AB, L, ...)")
    ap.add_argument("--no-alpha", action="store_true", help="shuttlenet ablation: w/o information weights")
    ap.add_argument("--no-beta", action="store_true", help="shuttlenet ablation: w/o position weights")
    ap.add_argument("--no-taa", action="store_true", help="shuttlenet ablation: w/o Type-Area Attention")
    ap.add_argument("--no-player-stream", action="store_true",
                    help="shuttlenet_v1 only: drop the player extractor")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    out_dir = RESULTS_DIR / (args.run_name or args.model)
    out_dir.mkdir(parents=True, exist_ok=True)

    train, val, test = load_rallies("train"), load_rallies("val"), load_rallies("test")
    model = build_model(args.model, train, args).to(args.device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{args.model}: {n_params:,} trainable parameters")

    if n_params > 0:
        loader = DataLoader(RallyDataset(train, max_len=args.max_len), batch_size=args.batch_size,
                            shuffle=True, collate_fn=collate_rallies)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        best, bad_epochs = float("inf"), 0
        with open(out_dir / "log.csv", "w", newline="") as f:
            log = csv.writer(f)
            log.writerow(["epoch", "train_loss", "train_ce", "train_nll", "val_loss", "val_ce", "selection_score"])
            for epoch in range(1, args.epochs + 1):
                model.train()
                start, sums, n = time.time(), np.zeros(3), 0
                for b in loader:
                    player, shot, xy, mask = (b[k].to(args.device) for k in ("player", "type", "xy", "mask"))
                    out = model(player[:, :-1], shot[:, :-1], xy[:, :-1], player[:, 1:])
                    loss, ce, nll = stroke_loss(out, shot[:, 1:], xy[:, 1:], mask[:, 1:])
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                    sums += [loss.item(), ce.item(), nll.item()]
                    n += 1
                sums /= n
                v_loss, v_ce = val_loss(model, val, args.device)
                score = v_loss if args.select == "val_loss" else val_score(evaluate(model, val, args.device))
                improved = score < best
                if improved:
                    best, bad_epochs = score, 0
                    torch.save(model.state_dict(), out_dir / "best.pt")
                else:
                    bad_epochs += 1
                log.writerow([epoch, *np.round(sums, 4), round(v_loss, 4), round(v_ce, 4), round(score, 4)])
                f.flush()
                print(f"epoch {epoch:3d} train loss {sums[0]:.3f} | val loss {v_loss:.3f} ce {v_ce:.3f} "
                      f"| score {score:.3f} ({time.time() - start:.0f}s){'  *' if improved else ''}", flush=True)
                if bad_epochs >= args.patience:
                    print(f"no improvement for {args.patience} epochs, stopping")
                    break
        results_epochs = epoch
        model.load_state_dict(torch.load(out_dir / "best.pt"))

    results = {"val": evaluate(model, val, args.device), "test": evaluate(model, test, args.device),
               "params": n_params, "epochs_trained": results_epochs if n_params > 0 else 0,
               "args": vars(args)}
    for split in ("val", "test"):
        print(f"best model on {split:4s}: {format_metrics(results[split])}")
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"saved to {out_dir}")


if __name__ == "__main__":
    main()

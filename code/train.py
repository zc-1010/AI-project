"""Train a model and evaluate it on val and test.

Examples (run from the repo root, with .venv activated):
    python code/train.py --model markov
    python code/train.py --model lstm --epochs 40
    python code/train.py --model shuttlenet
    python code/train.py --model transformer                  # ShuttleNet with no player info
    python code/train.py --model shuttlenet --fusion concat --run-name ablation_concat

Everything for a run is saved in results/<run name>/:
    best.pt      model weights from the epoch with the best validation score
    log.csv      training loss and validation metrics after every epoch
    metrics.json final val and test metrics of the best model, plus settings

The validation score used to pick the best epoch is rollout ce + rollout mae
(the real forecasting task, both lower-is-better).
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

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def build_model(name, train_rallies, args):
    if name == "markov":
        return MarkovBaseline(train_rallies)
    if name == "lstm":
        return LSTMBaseline(d_model=args.d_model, dropout=args.dropout)
    if name == "shuttlenet":
        return ShuttleNet(d_model=args.d_model, dropout=args.dropout, fusion=args.fusion,
                          use_player_stream=not args.no_player_stream)
    if name == "transformer":
        return ShuttleNet(d_model=args.d_model, dropout=args.dropout,
                          use_player_emb=False, use_player_stream=False, fusion="concat")
    raise ValueError(f"unknown model {name!r}")


def val_score(m):
    return m["rollout"]["ce"] + m["rollout"]["mae"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["markov", "lstm", "transformer", "shuttlenet"])
    ap.add_argument("--run-name", default=None, help="folder name under results/ (default: model name)")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--max-len", type=int, default=40, help="cut training rallies to this many strokes")
    ap.add_argument("--patience", type=int, default=8, help="stop after this many epochs without improvement")
    ap.add_argument("--fusion", default="gated", choices=["gated", "concat"],
                    help="ShuttleNet ablation: gated position-aware fusion or plain concat")
    ap.add_argument("--no-player-stream", action="store_true",
                    help="ShuttleNet ablation: drop the player extractor (keep player embeddings)")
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
            log.writerow(["epoch", "train_loss", "train_ce", "train_nll",
                          "val_next_ce", "val_next_mae", "val_roll_ce", "val_roll_acc", "val_roll_mae"])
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
                m = evaluate(model, val, args.device)
                score = val_score(m)
                improved = score < best
                if improved:
                    best, bad_epochs = score, 0
                    torch.save(model.state_dict(), out_dir / "best.pt")
                else:
                    bad_epochs += 1
                log.writerow([epoch, *np.round(sums, 4),
                              *(round(m[a][b], 4) for a, b in [("next", "ce"), ("next", "mae"),
                                ("rollout", "ce"), ("rollout", "acc"), ("rollout", "mae")])])
                f.flush()
                print(f"epoch {epoch:3d} loss {sums[0]:.3f} ({time.time() - start:.0f}s) | val "
                      f"{format_metrics(m)}{'  *' if improved else ''}")
                if bad_epochs >= args.patience:
                    print(f"no improvement for {args.patience} epochs, stopping")
                    break
        model.load_state_dict(torch.load(out_dir / "best.pt"))

    results = {"val": evaluate(model, val, args.device), "test": evaluate(model, test, args.device),
               "params": n_params, "args": vars(args)}
    for split in ("val", "test"):
        print(f"best model on {split:4s}: {format_metrics(results[split])}")
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"saved to {out_dir}")


if __name__ == "__main__":
    main()

"""Load ShuttleSet22 (CoachAI Badminton Challenge 2023, Track 2) as rally sequences.

Each rally becomes one sequence of strokes. For every stroke we keep:
    player : who hit it (id 0-34)
    type   : shot type (one of 10)
    xy     : landing position (landing_x, landing_y), already normalized

Splits:
    train -> full rallies from data/train.csv
    val   -> first 4 strokes from val_given.csv + the rest from val_gt.csv
    test  -> first 4 strokes from test_given.csv + the rest from test_gt.csv

The *_gt.csv files do not say who hit each future stroke, but players always
alternate within a rally (checked on every split), so we fill it in.

Run `python code/data.py` from the repo root for a quick sanity check.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Index 0 is reserved for padding, so real shot types are 1..10
# and real players are 1..35 (raw id + 1).
PAD = 0
SHOT_TYPES = [
    "short service", "long service", "net shot", "push/rush", "drive",
    "lob", "clear", "drop", "smash", "defensive shot",
]
TYPE_TO_ID = {t: i + 1 for i, t in enumerate(SHOT_TYPES)}
NUM_TYPES = len(SHOT_TYPES) + 1      # including PAD
NUM_PLAYERS = 35 + 1                 # including PAD
N_GIVEN = 4                          # strokes given before forecasting starts


def _rally_from_rows(rows):
    """Turn one rally's rows (sorted by ball_round) into a dict of arrays."""
    return {
        "rally_id": int(rows["rally_id"].iloc[0]),
        "match_id": int(rows["match_id"].iloc[0]),
        "player": rows["player"].to_numpy(dtype=np.int64) + 1,
        "type": rows["type"].map(TYPE_TO_ID).to_numpy(dtype=np.int64),
        "xy": rows[["landing_x", "landing_y"]].to_numpy(dtype=np.float32),
    }


def load_rallies(split):
    """Return a list of rally dicts for 'train', 'val' or 'test'."""
    if split == "train":
        df = pd.read_csv(DATA_DIR / "train.csv")
        df = df.sort_values(["rally_id", "ball_round"])
        return [_rally_from_rows(r) for _, r in df.groupby("rally_id", sort=False)]

    if split not in ("val", "test"):
        raise ValueError(f"unknown split {split!r}")

    given = pd.read_csv(DATA_DIR / f"{split}_given.csv").sort_values(["rally_id", "ball_round"])
    gt = pd.read_csv(DATA_DIR / f"{split}_gt.csv").sort_values(["rally_id", "ball_round"])
    gt_by_rally = dict(tuple(gt.groupby("rally_id")))

    rallies = []
    for rally_id, g in given.groupby("rally_id", sort=False):
        future = gt_by_rally[rally_id]
        # Fill in the hitter of each future stroke: players alternate,
        # so stroke n is hit by whoever hit stroke n-2.
        p_odd, p_even = g["player"].iloc[0], g["player"].iloc[1]
        future = future.assign(
            player=np.where(future["ball_round"] % 2 == 1, p_odd, p_even),
            match_id=g["match_id"].iloc[0],
        )
        rows = pd.concat([g[future.columns], future], ignore_index=True)
        rallies.append(_rally_from_rows(rows))
    return rallies


class RallyDataset(Dataset):
    """Wraps a list of rally dicts. Use with `collate_rallies` in a DataLoader."""

    def __init__(self, rallies, max_len=None):
        self.rallies = rallies
        self.max_len = max_len   # optionally cut very long rallies (max is 70)

    def __len__(self):
        return len(self.rallies)

    def __getitem__(self, i):
        r = self.rallies[i]
        n = len(r["type"]) if self.max_len is None else min(len(r["type"]), self.max_len)
        return {
            "player": torch.from_numpy(r["player"][:n]),
            "type": torch.from_numpy(r["type"][:n]),
            "xy": torch.from_numpy(r["xy"][:n]),
            "rally_id": r["rally_id"],
        }


def collate_rallies(batch):
    """Pad a batch of rallies to the same length.

    Returns tensors of shape (batch, max_len) for player/type, (batch, max_len, 2)
    for xy, and a boolean `mask` that is True on real strokes, False on padding.
    """
    lengths = [len(b["type"]) for b in batch]
    B, T = len(batch), max(lengths)
    player = torch.full((B, T), PAD, dtype=torch.long)
    shot = torch.full((B, T), PAD, dtype=torch.long)
    xy = torch.zeros((B, T, 2), dtype=torch.float32)
    for i, b in enumerate(batch):
        n = lengths[i]
        player[i, :n], shot[i, :n], xy[i, :n] = b["player"], b["type"], b["xy"]
    return {
        "player": player,
        "type": shot,
        "xy": xy,
        "mask": shot != PAD,
        "length": torch.tensor(lengths),
        "rally_id": torch.tensor([b["rally_id"] for b in batch]),
    }


if __name__ == "__main__":
    from torch.utils.data import DataLoader

    for split in ("train", "val", "test"):
        rallies = load_rallies(split)
        lengths = np.array([len(r["type"]) for r in rallies])
        n_strokes = lengths.sum()
        to_predict = (lengths - N_GIVEN).sum()
        print(f"{split:5s}: {len(rallies):4d} rallies, {n_strokes:5d} strokes, "
              f"{to_predict:5d} to forecast, length {lengths.min()}-{lengths.max()} "
              f"(median {int(np.median(lengths))})")
        # Every stroke must have a valid type, and players must alternate.
        for r in rallies:
            assert (r["type"] > 0).all(), f"unknown shot type in rally {r['rally_id']}"
            assert (r["player"][1:] != r["player"][:-1]).all()

    loader = DataLoader(RallyDataset(load_rallies("train")), batch_size=4,
                        shuffle=False, collate_fn=collate_rallies)
    batch = next(iter(loader))
    print("\nOne batch:", {k: tuple(v.shape) for k, v in batch.items()})
    r = load_rallies("val")[0]
    print(f"\nExample val rally {r['rally_id']} (first {N_GIVEN} given, rest to forecast):")
    for i, (p, t, (x, y)) in enumerate(zip(r["player"], r["type"], r["xy"]), start=1):
        tag = "given" if i <= N_GIVEN else "TARGET"
        print(f"  {i:2d} {tag:6s} player {p - 1:2d}  {SHOT_TYPES[t - 1]:15s} ({x:+.2f}, {y:+.2f})")

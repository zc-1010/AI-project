"""Train ShuttleNet and the LSTM with the paper's training schedule, then summarize.

The paper trains with learning rate 1e-4 for 150 epochs; our main runs use 1e-3
and at most 80 epochs. This checks whether the schedule explains the gap.
Runs go to results/paper_schedule/<model>/seed<k>/, the summary (test set,
mean ± std over seeds) to results/paper_schedule.md and .json.
Finished runs are skipped.

Run from the repo root:  python code/paper_schedule.py
"""

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "paper_schedule"
MODELS, SEEDS = ("shuttlenet", "lstm"), (0, 1, 2)
METRICS = [("next ce", "next", "ce"), ("next mae", "next", "mae"),
           ("best-of-10 ce", "best_of_k", "ce"), ("best-of-10 mae", "best_of_k", "mae")]


def run_one(model, seed):
    run = f"paper_schedule/{model}/seed{seed}"
    if (ROOT / "results" / run / "metrics.json").exists():
        return f"skip {run} (done)"
    OUT.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-u", str(ROOT / "code" / "train.py"), "--model", model, "--lr", "1e-4",
           "--epochs", "150", "--patience", "150", "--seed", str(seed), "--run-name", run]
    with open(OUT / f"{model}_seed{seed}.txt", "w") as f:
        code = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT,
                               env={**os.environ, "OMP_NUM_THREADS": "2"})
    return f"{'done' if code == 0 else 'FAILED'} {run}"


def summarize():
    rows, lines = {}, []
    for m in MODELS:
        runs = [json.loads(p.read_text())["test"] for p in sorted((OUT / m).glob("seed*/metrics.json"))]
        rows[m] = {"seeds": len(runs)}
        cells = []
        for col, mode, key in METRICS:
            v = np.array([r[mode][key] for r in runs])
            rows[m][col] = {"mean": float(v.mean()), "std": float(v.std())}
            cells.append(f"{v.mean():.3f} ± {v.std():.3f}")
        lines.append(f"| {m} | {len(runs)} | " + " | ".join(cells) + " |")
    md = "\n".join([
        "## Paper's training schedule (lr 1e-4, 150 epochs), test set, mean ± std over seeds",
        "",
        "| Model | seeds | " + " | ".join(c for c, _, _ in METRICS) + " |",
        "|---" * (2 + len(METRICS)) + "|",
        *lines]) + "\n"
    (ROOT / "results" / "paper_schedule.json").write_text(json.dumps(rows, indent=2))
    (ROOT / "results" / "paper_schedule.md").write_text(md)
    print(md)


if __name__ == "__main__":
    with ThreadPoolExecutor(6) as pool:
        for msg in pool.map(lambda j: run_one(*j), [(m, s) for s in SEEDS for m in MODELS]):
            print(msg, flush=True)
    summarize()

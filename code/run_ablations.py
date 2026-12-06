"""Train every ablation of the paper's Table 2 with several seeds, then summarize.

Each variant removes one part of ShuttleNet (L = rally extractor, A / B = the
two players' contexts, alpha = information weights, beta = position weights,
TAA = Type-Area Attention). The LSTM and Transformer baselines are trained
with the same seeds so the main comparison is not decided by one lucky run.

Runs are saved in results/ablations/<variant>/seed<k>/ (same files as train.py).
Finished runs are skipped, so the script can be stopped and restarted.
The summary (mean ± std over seeds, test set) goes to results/ablations.md
and results/ablations.json.

Usage (from the repo root):
    python code/run_ablations.py                 # train what is missing, then summarize
    python code/run_ablations.py --workers 2     # fewer runs at once
    python code/run_ablations.py --summary-only
"""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ABL_DIR = ROOT / "results" / "ablations"
SEEDS = (0, 1, 2)

# name -> (label as in the paper, extra train.py arguments)
VARIANTS = {
    "shuttlenet":  ("ShuttleNet (full)",  ["--model", "shuttlenet"]),
    "no_L":        ("w/o L",              ["--model", "shuttlenet", "--streams", "AB"]),
    "no_A":        ("w/o A",              ["--model", "shuttlenet", "--streams", "LB"]),
    "no_B":        ("w/o B",              ["--model", "shuttlenet", "--streams", "LA"]),
    "no_AB":       ("w/o A + w/o B",      ["--model", "shuttlenet", "--streams", "L"]),
    "no_AL":       ("w/o A + w/o L",      ["--model", "shuttlenet", "--streams", "B"]),
    "no_BL":       ("w/o B + w/o L",      ["--model", "shuttlenet", "--streams", "A"]),
    "no_beta":     ("w/o beta",           ["--model", "shuttlenet", "--no-beta"]),
    "no_alpha":    ("w/o alpha",          ["--model", "shuttlenet", "--no-alpha"]),
    "no_taa":      ("w/o TAA",            ["--model", "shuttlenet", "--no-taa"]),
    "lstm":        ("LSTM baseline",      ["--model", "lstm"]),
    "transformer": ("Transformer baseline", ["--model", "transformer"]),
}


def run_one(name, seed, threads):
    run = f"ablations/{name}/seed{seed}"
    if (ROOT / "results" / run / "metrics.json").exists():
        return f"skip {run} (done)"
    log = ROOT / "results" / run / "train_output.txt"
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-u", str(ROOT / "code" / "train.py"), *VARIANTS[name][1],
           "--seed", str(seed), "--run-name", run]
    env = {**os.environ, "OMP_NUM_THREADS": str(threads)}
    with open(log, "w") as f:
        code = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=ROOT)
    return f"{'done' if code == 0 else 'FAILED'} {run}"


def summarize():
    rows, table = {}, []
    metrics = [("next ce", "next", "ce"), ("next mae", "next", "mae"),
               ("best-of-10 ce", "best_of_k", "ce"), ("best-of-10 mse", "best_of_k", "mse"),
               ("best-of-10 mae", "best_of_k", "mae"), ("rollout ce", "rollout", "ce"),
               ("rollout mae", "rollout", "mae")]
    for name, (label, _) in VARIANTS.items():
        runs = [json.loads(p.read_text())["test"] for p in sorted((ABL_DIR / name).glob("seed*/metrics.json"))]
        if not runs:
            continue
        rows[name] = {"label": label, "seeds": len(runs)}
        cells = []
        for col, mode, key in metrics:
            v = np.array([r[mode][key] for r in runs])
            rows[name][col] = {"mean": float(v.mean()), "std": float(v.std())}
            cells.append(f"{v.mean():.3f} ± {v.std():.3f}")
        table.append(f"| {label} | {len(runs)} | " + " | ".join(cells) + " |")
    md = "\n".join([
        "## Ablations (test set, 4 given strokes, mean ± std over training seeds)",
        "",
        "next = one stroke ahead from the true history (pure skill); best-of-10 = paper protocol",
        "with one sampling run; rollout = averaged K=10 forecast.",
        "Lower is better for every column.",
        "",
        "| Variant | seeds | " + " | ".join(m[0] for m in metrics) + " |",
        "|---" * (2 + len(metrics)) + "|",
        *table,
    ]) + "\n"
    (ROOT / "results" / "ablations.json").write_text(json.dumps(rows, indent=2))
    (ROOT / "results" / "ablations.md").write_text(md)
    print(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3, help="runs trained at the same time")
    ap.add_argument("--threads", type=int, default=3, help="CPU threads per run")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()
    if not args.summary_only:
        jobs = [(n, s) for s in SEEDS for n in VARIANTS]     # seed 0 of everything first
        with ThreadPoolExecutor(args.workers) as pool:
            for msg in pool.map(lambda j: run_one(*j, args.threads), jobs):
                print(msg, flush=True)
    summarize()


if __name__ == "__main__":
    main()

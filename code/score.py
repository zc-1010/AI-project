"""Re-score trained models under every evaluation protocol, without retraining.

For each run folder in results/ that has a metrics.json (and best.pt for
trained models), evaluate on the test set:
    ours      : next-stroke and averaged rollout (K=10), as in evaluate.py
    paper     : best-of-10, repeated with 10 different sampling seeds -> mean and std
                (the protocol of the ShuttleNet paper; reports ce / mse / mae)
    challenge : best-of-6, also over 10 seeds (CoachAI 2023 Track 2; score = ce + mae)

Writes results/scores.json and a markdown table results/scores.md.

With --tau, instead reproduces the paper's Table 1 setting: the model is shown
tau = 2, 4 or 8 strokes and forecasts the rest, scored with the paper protocol
(best-of-10, 10 runs). All three tau use the SAME test rallies, those with at
least 9 strokes, so the only thing that changes is how much the model is shown.
Writes results/scores_tau.json and results/scores_tau.md.

Usage (from the repo root):
    python code/score.py                      # all runs
    python code/score.py markov lstm          # only these runs
    python code/score.py --tau                # tau = 2/4/8 table for all runs
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data import load_rallies
from evaluate import evaluate
from train import RESULTS_DIR, build_model

N_RUNS = 10


def load_run(run_dir, train_rallies):
    info = json.loads((run_dir / "metrics.json").read_text())
    args = argparse.Namespace(**info["args"])
    model = build_model(args.model, train_rallies, args)
    if (run_dir / "best.pt").exists():
        model.load_state_dict(torch.load(run_dir / "best.pt"))
    return model


def mean_std(runs, key):
    v = np.array([r[key] for r in runs])
    return {"mean": float(v.mean()), "std": float(v.std())}


def score_model(model, rallies):
    ours = evaluate(model, rallies, num_samples=10, seed=0)
    paper = [evaluate(model, rallies, num_samples=10, seed=s)["best_of_k"] for s in range(N_RUNS)]
    challenge = [evaluate(model, rallies, num_samples=6, seed=s)["best_of_k"] for s in range(N_RUNS)]
    return {
        "next": ours["next"],
        "rollout": ours["rollout"],
        "paper_best_of_10": {k: mean_std(paper, k) for k in ("ce", "mse", "mae")},
        "challenge_best_of_6": {k: mean_std(challenge, k) for k in ("ce", "mae", "total")},
    }


TAUS = (2, 4, 8)


def score_taus(model, rallies):
    long_rallies = [r for r in rallies if len(r["type"]) > max(TAUS)]
    out = {}
    for tau in TAUS:
        runs = [evaluate(model, long_rallies, num_samples=10, seed=s, n_given=tau)["best_of_k"]
                for s in range(N_RUNS)]
        out[str(tau)] = {k: mean_std(runs, k) for k in ("ce", "mse", "mae")}
    return out, len(long_rallies)


def tau_markdown(scores, n_rallies):
    f = lambda d: f"{d['mean']:.3f} ± {d['std']:.3f}"
    head = " | ".join(f"tau={t} {m}" for t in TAUS for m in ("ce", "mse", "mae"))
    lines = [f"## Test set, tau = given strokes ({n_rallies} rallies with >= {max(TAUS) + 1} strokes)",
             "", f"Paper protocol, best-of-10, mean ± std over {N_RUNS} sampling runs:", "",
             f"| Run | {head} |", "|---" * (1 + 3 * len(TAUS)) + "|"]
    for run, s in scores.items():
        cells = " | ".join(f(s[str(t)][m]) for t in TAUS for m in ("ce", "mse", "mae"))
        lines.append(f"| {run} | {cells} |")
    return "\n".join(lines) + "\n"


def to_markdown(scores):
    f = lambda d: f"{d['mean']:.3f} ± {d['std']:.3f}"
    lines = [
        "## Test set (510 rallies, 4 given strokes)",
        "",
        "Our protocol (lower is better except acc):",
        "",
        "| Run | next ce | next acc | next mae | rollout ce | rollout acc | rollout mae |",
        "|---|---|---|---|---|---|---|",
    ]
    for run, s in scores.items():
        n, r = s["next"], s["rollout"]
        lines.append(f"| {run} | {n['ce']:.3f} | {n['acc']:.3f} | {n['mae']:.3f} | "
                     f"{r['ce']:.3f} | {r['acc']:.3f} | {r['mae']:.3f} |")
    lines += ["", f"Paper protocol, best-of-10, mean ± std over {N_RUNS} sampling runs:", "",
              "| Run | ce | mse | mae |", "|---|---|---|---|"]
    for run, s in scores.items():
        p = s["paper_best_of_10"]
        lines.append(f"| {run} | {f(p['ce'])} | {f(p['mse'])} | {f(p['mae'])} |")
    lines += ["", f"Challenge protocol, best-of-6, mean ± std over {N_RUNS} sampling runs:", "",
              "| Run | ce | mae | total (ce + mae) |", "|---|---|---|---|"]
    for run, s in scores.items():
        c = s["challenge_best_of_6"]
        lines.append(f"| {run} | {f(c['ce'])} | {f(c['mae'])} | {f(c['total'])} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*", help="run folder names under results/ (default: all)")
    ap.add_argument("--tau", action="store_true", help="score with tau = 2/4/8 given strokes")
    args = ap.parse_args()

    train, test = load_rallies("train"), load_rallies("test")
    run_dirs = ([RESULTS_DIR / r for r in args.runs] if args.runs else
                sorted(d for d in RESULTS_DIR.iterdir() if (d / "metrics.json").exists()))

    if args.tau:
        out_path = RESULTS_DIR / "scores_tau.json"
        scores = json.loads(out_path.read_text()) if out_path.exists() else {}
        for d in run_dirs:
            print(f"scoring {d.name} at tau = {TAUS} ...", flush=True)
            scores[d.name], n = score_taus(load_run(d, train), test)
            out_path.write_text(json.dumps(scores, indent=2))     # save after each run
        md = tau_markdown(scores, n)
        (RESULTS_DIR / "scores_tau.md").write_text(md)
        print(md)
        return

    out_path = RESULTS_DIR / "scores.json"
    scores = json.loads(out_path.read_text()) if out_path.exists() else {}
    for d in run_dirs:
        print(f"scoring {d.name} ...", flush=True)
        scores[d.name] = score_model(load_run(d, train), test)
    out_path.write_text(json.dumps(scores, indent=2))
    (RESULTS_DIR / "scores.md").write_text(to_markdown(scores))
    print(to_markdown(scores))


if __name__ == "__main__":
    main()

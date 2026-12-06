"""Make the figures for the slides and the report from the saved results.

Reads results/scores.json, results/scores_tau.json, results/ablations.json and
the training logs, and writes PNGs to results/figures/:
    main_results.png     test-set comparison of all models (paper + challenge protocol)
    tau.png              CE and MAE as the number of given strokes changes (paper Table 1 setting)
    ablations.png        what each ShuttleNet component contributes (paper Table 2 setting)
    training_curves.png  validation loss per epoch for the main models

Run from the repo root after code/reproduce.sh:  python code/make_figures.py
"""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path(__file__).resolve().parent.parent / "results"
OUT = RESULTS / "figures"
INK, INK_2, GRID, MUTED = "#191919", "#666666", "#e6e6e6", "#b3b3b3"
# Fixed categorical order (validated palette); each model always keeps its colour.
MODEL_STYLE = {
    "markov":        ("Markov (counting)",  "#ee7fac"),
    "lstm":          ("LSTM",               "#f47230"),
    "transformer":   ("Transformer",        "#00b894"),
    "shuttlenet_v1": ("ShuttleNet v1",      "#f2a600"),
    "shuttlenet":    ("ShuttleNet",         "#257de0"),
}
HIGHLIGHT = "#257de0"


def style(ax, grid_axis="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9)
    getattr(ax, f"{grid_axis}axis").grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


def hbar_panel(ax, labels, means, stds, colors, title, xlabel, best="min"):
    y = np.arange(len(labels))
    ax.barh(y, means, xerr=stds, color=colors, height=0.6,
            error_kw=dict(ecolor=INK_2, elinewidth=1, capsize=3))
    lo = min(m - s for m, s in zip(means, stds))
    hi = max(m + s for m, s in zip(means, stds))
    pad = (hi - lo) * 0.6 + 1e-6
    ax.set_xlim(max(0, lo - pad), hi + pad)
    for yi, m, s in zip(y, means, stds):
        ax.text(m + s + pad * 0.05, yi, f"{m:.3f}", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel(xlabel, color=INK_2, fontsize=9)
    style(ax, "x")


def main_results():
    """Markov, LSTM, Transformer, ShuttleNet: 3 training seeds each (Markov has no randomness)."""
    abl = json.loads((RESULTS / "ablations.json").read_text())
    scores = json.loads((RESULTS / "scores.json").read_text())
    runs = ["markov", "lstm", "transformer", "shuttlenet"]
    labels = [MODEL_STYLE[r][0] for r in runs]
    colors = [HIGHLIGHT if r == "shuttlenet" else MUTED for r in runs]

    def get(r, col, mode, key):
        if r == "markov":
            v = scores["markov"][mode][key] if mode == "next" else scores["markov"]["paper_best_of_10"][key]["mean"]
            return v, 0.0
        return abl[r][col]["mean"], abl[r][col]["std"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 3.2))
    for ax, (col, mode, key, title, xlabel) in zip(axes, [
            ("next ce", "next", "ce", "Next shot type: cross-entropy ↓", "one stroke ahead, true history"),
            ("next mae", "next", "mae", "Next landing spot: mean abs. error ↓", "one stroke ahead, true history"),
            ("best-of-10 ce", "best_of_k", "ce", "Paper protocol: best-of-10 CE ↓",
             "best of 10 sampled futures, 4 given strokes")]):
        vals = [get(r, col, mode, key) for r in runs]
        hbar_panel(ax, labels, [v[0] for v in vals], [v[1] for v in vals], colors, title, xlabel)
    for ax in axes[1:]:
        ax.set_yticklabels([])
    fig.suptitle("Test set (510 rallies)  ·  mean ± std over 3 training seeds", x=0.01, ha="left",
                 fontsize=10, color=INK_2)
    fig.tight_layout()
    save(fig, "main_results.png")


def tau_figure():
    scores = json.loads((RESULTS / "scores_tau.json").read_text())
    runs = [r for r in MODEL_STYLE if r in scores]
    taus = sorted(int(t) for t in next(iter(scores.values())))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, metric, title in [(axes[0], "ce", "Shot type: cross-entropy ↓"),
                              (axes[1], "mae", "Landing spot: mean abs. error ↓")]:
        style(ax, "y")
        for r in runs:
            name, color = MODEL_STYLE[r]
            m = [scores[r][str(t)][metric]["mean"] for t in taus]
            lw = 2.5 if r == "shuttlenet" else 2
            ax.plot(taus, m, color=color, linewidth=lw, marker="o", markersize=8,
                    markeredgecolor="white", markeredgewidth=2, label=name, zorder=3 if r == "shuttlenet" else 2)
        ax.set_xticks(taus, [f"τ = {t}" for t in taus])
        ax.set_xlim(taus[0] - 0.5, taus[-1] + 0.5)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.set_xlabel("strokes given to the model", color=INK_2, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper right")
    n = "321"
    fig.suptitle(f"Paper's Table 1 setting: best-of-10 on the same {n} test rallies (≥ 9 strokes) for every τ",
                 x=0.01, ha="left", fontsize=10, color=INK_2)
    fig.tight_layout()
    save(fig, "tau.png")


def ablation_figure():
    abl = json.loads((RESULTS / "ablations.json").read_text())
    order = ["shuttlenet", "no_taa", "no_alpha", "no_beta", "no_L", "no_A", "no_B", "no_AB", "no_AL", "no_BL",
             "lstm", "transformer"]
    order = [o for o in order if o in abl]
    labels = [abl[o]["label"] for o in order]
    colors = [HIGHLIGHT if o == "shuttlenet" else (MUTED if o in ("lstm", "transformer") else "#84b9f3")
              for o in order]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, col, title, xlabel in [
            (axes[0], "next ce", "Skill: next shot type CE ↓", "one stroke ahead, true history"),
            (axes[1], "best-of-10 ce", "Paper protocol: best-of-10 CE ↓", "best of 10 sampled futures")]:
        hbar_panel(ax, labels, [abl[o][col]["mean"] for o in order], [abl[o][col]["std"] for o in order],
                   colors, title, xlabel)
        ax.axvline(abl["shuttlenet"][col]["mean"], color=HIGHLIGHT, linewidth=1, linestyle="--", zorder=0)
    axes[1].set_yticklabels([])
    seeds = abl["shuttlenet"]["seeds"]
    fig.suptitle(f"Removing one part of ShuttleNet at a time  ·  mean ± std over {seeds} training seeds  ·  "
                 "dashed line = full model", x=0.01, ha="left", fontsize=10, color=INK_2)
    fig.tight_layout()
    save(fig, "ablations.png")


def training_curves():
    fig, ax = plt.subplots(figsize=(7, 4))
    style(ax, "y")
    for r in ("lstm", "transformer", "shuttlenet_v1", "shuttlenet"):
        path = RESULTS / r / "log.csv"
        if not path.exists():
            continue
        rows = list(csv.DictReader(path.open()))
        if "val_loss" not in rows[0]:
            continue
        name, color = MODEL_STYLE[r]
        ep = [int(x["epoch"]) for x in rows]
        v = [float(x["val_loss"]) for x in rows]
        ax.plot(ep, v, color=color, linewidth=2, label=name)
        best = int(np.argmin(v))
        ax.plot(ep[best], v[best], "o", color=color, markersize=8, markeredgecolor="white", markeredgewidth=2)
    ax.set_xlabel("epoch", color=INK_2, fontsize=9)
    ax.set_ylabel("validation loss (CE + landing NLL) ↓", color=INK_2, fontsize=9)
    ax.set_title("Training: validation loss per epoch (dot = epoch kept)", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    save(fig, "training_curves.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (main_results, tau_figure, ablation_figure, training_curves):
        try:
            f()
        except FileNotFoundError as e:
            print(f"skipped {f.__name__}: {e.filename} not found yet")

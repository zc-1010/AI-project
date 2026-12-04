"""Case study: does ShuttleNet's forecast change with WHO is hitting?

Mirrors the paper's case study (same rally situation, different top players,
compare the predicted next stroke), plus a quantitative check across players.

1. One real rally situation from the test set: strokes 1-5 are given and the
   opponent has just played a LOB (stroke 5). We swap the player who hits
   stroke 6 (and who also hit strokes 2 and 4) between three players with very
   different habits, and compare ShuttleNet's predicted stroke 6 with what each
   player really did after a lob in the training data.

2. Style check over many players: for every val/test rally situation where the
   last stroke is a lob, swap in each frequent player, average ShuttleNet's
   predicted P(smash), and compare with that player's real smash rate after a
   lob in training. If the player embeddings learned style, the two correlate.

Outputs in results/case_study/: case_study.png, style_check.png, case_study.json.
Run from the repo root:  python code/case_study.py
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Ellipse

from data import SHOT_TYPES, TYPE_TO_ID, load_rallies
from score import load_run
from train import RESULTS_DIR

OUT = RESULTS_DIR / "case_study"
PLAYERS = {10: "Player 10 (attacker)", 2: "Player 2 (cautious)", 13: "Player 13 (touch)"}
COLORS = ["#257de0", "#f47230", "#00b894"]            # validated categorical slots 1-3
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
SHOWN = ["clear", "drop", "smash", "drive"]          # what players actually play after a lob
LOB = TYPE_TO_ID["lob"]


def style_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def after_lob_habits(train):
    """Real shot-type frequencies of each player when replying to a lob (training data)."""
    counts = {}
    for r in train:
        for i in range(1, len(r["type"])):
            if r["type"][i - 1] == LOB:
                c = counts.setdefault(int(r["player"][i]) - 1, np.zeros(len(SHOT_TYPES)))
                c[r["type"][i] - 1] += 1
    return {p: (c / c.sum(), int(c.sum())) for p, c in counts.items()}


@torch.no_grad()
def predict_next(model, r, upto, hitter):
    """Predict stroke upto+1 from strokes 1..upto, with `hitter` (raw id) as the
    player hitting strokes upto+1, upto-1, ... (the same side of the rally)."""
    player = torch.tensor(r["player"][:upto + 1]).clone()
    same_side = torch.arange(upto + 1) % 2 == upto % 2      # positions hit by the next hitter
    player[same_side] = hitter + 1
    shot = torch.tensor(r["type"][:upto])[None]
    xy = torch.tensor(r["xy"][:upto])[None]
    out = model(player[None, :upto], shot, xy, player[None, 1:upto + 1])
    last = {k: v[0, -1] for k, v in out.items() if torch.is_tensor(v)}
    return last["type_logits"].softmax(-1)[1:].numpy(), last


def case_study(model, test, habits):
    # First test rally whose 5th stroke is a lob, hit by someone not among PLAYERS.
    r = next(r for r in test if len(r["type"]) > 5 and r["type"][4] == LOB
             and int(r["player"][4]) - 1 not in PLAYERS)
    context = [f"{SHOT_TYPES[t - 1]}" for t in r["type"][:5]]
    preds = {p: predict_next(model, r, 5, p) for p in PLAYERS}

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1.15, 1.15, 0.8]})
    x = np.arange(len(SHOWN))
    width = 0.26
    idx = [TYPE_TO_ID[s] - 1 for s in SHOWN]
    for ax, title, values in [
        (axes[0], "ShuttleNet's forecast for stroke 6", {p: preds[p][0][idx] for p in PLAYERS}),
        (axes[1], "What each player really did after a lob\n(training data)", {p: habits[p][0][idx] for p in PLAYERS}),
    ]:
        style_axes(ax)
        for k, (p, color) in enumerate(zip(PLAYERS, COLORS)):
            bars = ax.bar(x + (k - 1) * (width + 0.02), values[p], width, color=color, label=PLAYERS[p])
            for b, v in zip(bars, values[p]):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center",
                        va="bottom", fontsize=8, color=TEXT)
        ax.set_xticks(x, SHOWN)
        ax.set_ylim(0, 0.8)
        ax.set_ylabel("probability", color=TEXT_2)
        ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")

    # Predicted landing spot: Gaussian centre and 1-sigma ellipse per player.
    ax = axes[2]
    style_axes(ax)
    ax.yaxis.grid(False)
    ax.axhline(0, color=TEXT_2, linewidth=1.2)
    ax.text(1.9, 0.05, "net", color=TEXT_2, fontsize=8, ha="right")
    for p, color in zip(PLAYERS, COLORS):
        g = preds[p][1]
        mx, my = g["mu"].tolist()
        sx, sy = g["sigma"].tolist()
        rho = float(g["rho"])
        cov = np.array([[sx * sx, rho * sx * sy], [rho * sx * sy, sy * sy]])
        vals, vecs = np.linalg.eigh(cov)
        angle = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
        ax.add_patch(Ellipse((mx, my), 2 * np.sqrt(vals[1]), 2 * np.sqrt(vals[0]), angle=angle,
                             facecolor="none", edgecolor=color, linewidth=2))
        ax.plot(mx, my, "o", color=color, markersize=8, markeredgecolor="white", markeredgewidth=2)
    tx, ty = r["xy"][4]
    ax.plot(tx, ty, "x", color=TEXT_2, markersize=8)
    ax.text(tx + 0.1, ty, "stroke 5 (lob)", color=TEXT_2, fontsize=8, va="center")
    ax.set_xlim(-2, 2)
    ax.set_ylim(-2.2, 2.2)
    ax.set_aspect("equal")
    ax.set_xlabel("landing x", color=TEXT_2)
    ax.set_ylabel("landing y", color=TEXT_2)
    ax.set_title("Forecast landing spot\n(centre and 1-sigma area)", color=TEXT, fontsize=11, loc="left")

    fig.suptitle(f"Same rally, different player hitting stroke 6.  Strokes 1-5: {' → '.join(context)}",
                 color=TEXT, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "case_study.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    return {
        "rally_id": r["rally_id"],
        "context": context,
        "players": {str(p): {
            "label": PLAYERS[p],
            "predicted": {s: float(preds[p][0][TYPE_TO_ID[s] - 1]) for s in SHOWN},
            "actual_after_lob": {s: float(habits[p][0][TYPE_TO_ID[s] - 1]) for s in SHOWN},
            "actual_n": habits[p][1],
            "landing_mu": preds[p][1]["mu"].tolist(),
        } for p in PLAYERS},
    }


def style_check(model, rallies, habits, min_replies=80):
    players = sorted(p for p, (_, n) in habits.items() if n >= min_replies)
    contexts = [(r, i) for r in rallies for i in range(2, len(r["type"])) if r["type"][i - 1] == LOB]
    smash = TYPE_TO_ID["smash"] - 1
    pred, real = [], []
    for p in players:
        # Skip situations where the swapped-in player would also be the opponent.
        ps = [predict_next(model, r, i, p)[0][smash] for r, i in contexts
              if int(r["player"][i - 1]) - 1 != p]
        pred.append(float(np.mean(ps)))
        real.append(float(habits[p][0][smash]))
    corr = float(np.corrcoef(real, pred)[0, 1])

    fig, ax = plt.subplots(figsize=(6, 5))
    style_axes(ax)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    lo, hi = 0, max(max(real), max(pred)) + 0.08
    ax.plot([lo, hi], [lo, hi], color=GRID, linewidth=1.5, zorder=1)
    ax.text(hi - 0.01, hi - 0.03, "prediction = reality", color=TEXT_2, fontsize=8, ha="right", rotation=0)
    ax.scatter(real, pred, s=60, color=COLORS[0], edgecolor="white", linewidth=2, zorder=3)
    # Label only the case-study players and the two biggest misses (avoids overlapping labels).
    misses = sorted(players, key=lambda p: -abs(real[players.index(p)] - pred[players.index(p)]))[:2]
    for p, xv, yv in zip(players, real, pred):
        if p in PLAYERS or p in misses:
            ax.text(xv + 0.01, yv - 0.004, f"player {p}", fontsize=8, color=TEXT, va="center")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("real smash rate after a lob (training data)", color=TEXT_2)
    ax.set_ylabel("ShuttleNet's average P(smash) after a lob", color=TEXT_2)
    ax.set_title(f"Does ShuttleNet know who smashes?  r = {corr:.2f}\n"
                 f"one dot per player ({len(players)} players), averaged over {len(contexts)} val/test lob situations",
                 color=TEXT, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "style_check.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return {"pearson_r": corr, "players": players, "real_smash_rate": real, "predicted_p_smash": pred,
            "n_contexts": len(contexts)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train, val, test = load_rallies("train"), load_rallies("val"), load_rallies("test")
    model = load_run(RESULTS_DIR / "shuttlenet", train).eval()
    habits = after_lob_habits(train)

    result = {"case_study": case_study(model, test, habits),
              "style_check": style_check(model, val + test, habits)}
    (OUT / "case_study.json").write_text(json.dumps(result, indent=2))

    cs = result["case_study"]
    print(f"Rally {cs['rally_id']}: {' -> '.join(cs['context'])} -> stroke 6 ?")
    for p in cs["players"].values():
        pr = "  ".join(f"{s} {v:.2f}" for s, v in p["predicted"].items())
        ac = "  ".join(f"{s} {v:.2f}" for s, v in p["actual_after_lob"].items())
        print(f"  {p['label']:22s} predicted: {pr}\n  {'':22s} real:      {ac}  (n={p['actual_n']})")
    sc = result["style_check"]
    print(f"\nStyle check: correlation between predicted P(smash) and real smash rate "
          f"over {len(sc['players'])} players: r = {sc['pearson_r']:.2f}")
    print(f"Saved figures to {OUT}")


if __name__ == "__main__":
    main()

"""Live demo: forecast the rest of a badminton rally with ShuttleNet.

Run from the repo root (with .venv activated):
    streamlit run code/app.py

What you can do:
  * pick a real test rally and how many strokes the model is shown (tau),
    then compare the forecast with what really happened;
  * swap the players on either side and watch the forecast change (player style);
  * build your own rally from shot types and landing zones;
  * switch between ShuttleNet and the baselines.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))   # find data.py etc. from any folder
from data import SHOT_TYPES, TYPE_TO_ID, load_rallies
from evaluate import _sample_xy
from score import load_run
from train import RESULTS_DIR

MODELS = {
    "ShuttleNet (paper-faithful)": "shuttlenet",
    "ShuttleNet v1 (first version)": "shuttlenet_v1",
    "Transformer (no player info)": "transformer",
    "LSTM (no player info)": "lstm",
    "Markov counting (no learning)": "markov",
}
USES_PLAYERS = {"shuttlenet", "shuttlenet_v1"}
BLUE, BLUE_LIGHT, INK, INK_2, GRID = "#257de0", "#9dc8f7", "#191919", "#666666", "#e6e6e6"
ZONES_X = {"left": -1.0, "centre": 0.0, "right": 1.0}
ZONES_DEPTH = {"front (near net)": 0.35, "middle": 0.9, "back": 1.6}
LOB = TYPE_TO_ID["lob"]


# ---------------------------------------------------------------- data & models
@st.cache_resource
def load_data():
    train, test = load_rallies("train"), load_rallies("test")
    # Per-player facts used to describe them in the menus.
    strokes, lob_replies, lob_smashes = {}, {}, {}
    for r in train:
        for i, p in enumerate(r["player"] - 1):
            p = int(p)
            strokes[p] = strokes.get(p, 0) + 1
            if i > 0 and r["type"][i - 1] == LOB:
                lob_replies[p] = lob_replies.get(p, 0) + 1
                lob_smashes[p] = lob_smashes.get(p, 0) + int(r["type"][i] == TYPE_TO_ID["smash"])
    players = {p: (f"Player {p}: smashes {lob_smashes.get(p, 0) / lob_replies[p]:.0%} after a lob "
                   f"({strokes[p]} training strokes)" if lob_replies.get(p, 0) >= 30
                   else f"Player {p} ({strokes[p]} training strokes, little data)")
               for p in sorted(strokes)}
    return train, test, players


@st.cache_resource
def load_model(run):
    train, _, _ = load_data()
    return load_run(RESULTS_DIR / run, train).eval()


@torch.no_grad()
def forecast(model, player, shot, xy, tau, horizon, K, seed):
    """Sample K futures of `horizon` strokes after the first `tau` strokes.

    player: hitter ids (+1) for strokes 1..tau+horizon (players alternate, so known).
    Returns the averaged forecast per stroke (type probabilities, landing centre)
    and the K sampled futures.
    """
    gen = torch.Generator().manual_seed(seed)
    P = torch.tensor(player[: tau + horizon])[None].repeat(K, 1)
    t = torch.tensor(shot[:tau])[None].repeat(K, 1)
    q = torch.tensor(xy[:tau], dtype=torch.float32)[None].repeat(K, 1, 1)
    probs, mus, sample_xy, sample_type = [], [], [], []
    for step in range(tau, tau + horizon):
        out = model(P[:, :step], t, q, P[:, 1: step + 1])
        last = {k: v[:, -1] for k, v in out.items() if torch.is_tensor(v)}
        p = last["type_logits"].softmax(-1)
        nt = torch.multinomial(p, 1, generator=gen)
        nxy = _sample_xy(last, gen)
        probs.append(p.mean(0)[1:].numpy())
        mus.append(last["mu"].mean(0).numpy())
        sample_xy.append(nxy.numpy())
        sample_type.append(nt[:, 0].numpy())
        t, q = torch.cat([t, nt], 1), torch.cat([q, nxy[:, None]], 1)
    return np.array(probs), np.array(mus), np.array(sample_xy), np.array(sample_type)


# ---------------------------------------------------------------- charts
def court_figure(given_xy, given_types, future_true, mus, samples, show_samples, tau):
    fig = go.Figure()
    fig.add_shape(type="rect", x0=-2, x1=2, y0=-2.2, y1=2.2, line=dict(color=GRID, width=2))
    fig.add_shape(type="line", x0=-2.2, x1=2.2, y0=0, y1=0, line=dict(color=INK_2, width=3))
    fig.add_annotation(x=2.15, y=0.1, text="net", showarrow=False, font=dict(color=INK_2, size=11))

    if show_samples and len(samples):
        s = samples.reshape(-1, 2)
        fig.add_trace(go.Scatter(x=s[:, 0], y=s[:, 1], mode="markers", name="sampled futures",
                                 marker=dict(color=BLUE_LIGHT, size=6, opacity=0.5),
                                 hoverinfo="skip"))
    gx, gy = given_xy[:, 0], given_xy[:, 1]
    fig.add_trace(go.Scatter(
        x=gx, y=gy, mode="lines+markers+text", name=f"given strokes (1-{tau})",
        line=dict(color=INK_2, width=2), marker=dict(color=INK_2, size=12, line=dict(color="white", width=2)),
        text=[str(i + 1) for i in range(len(gx))], textposition="top center", textfont=dict(color=INK, size=11),
        customdata=given_types, hovertemplate="stroke %{text}: %{customdata}<extra></extra>"))
    n = len(mus)
    labels = [str(tau + i + 1) for i in range(n)]
    if future_true is not None:
        fx, fy, ftypes = future_true
        fig.add_trace(go.Scatter(
            x=fx, y=fy, mode="markers+text", name="what really happened",
            marker=dict(symbol="circle-open", color=INK, size=13, line=dict(width=2)),
            text=labels, textposition="bottom center", textfont=dict(color=INK_2, size=10),
            customdata=ftypes, hovertemplate="real stroke %{text}: %{customdata}<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=mus[:, 0], y=mus[:, 1], mode="lines+markers+text", name="forecast (average)",
        line=dict(color=BLUE, width=2, dash="dot"),
        marker=dict(color=BLUE, size=12, line=dict(color="white", width=2)),
        text=labels, textposition="top center", textfont=dict(color=BLUE, size=11),
        hovertemplate="forecast stroke %{text}<br>x %{x:.2f}, y %{y:.2f}<extra></extra>"))
    fig.update_layout(height=620, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="white",
                      legend=dict(orientation="h", y=-0.05), hovermode="closest")
    fig.update_xaxes(range=[-2.4, 2.4], showgrid=False, zeroline=False, title="landing x")
    fig.update_yaxes(range=[-2.5, 2.5], showgrid=False, zeroline=False, scaleanchor="x", title="landing y")
    return fig


def next_stroke_bars(probs, title):
    order = np.argsort(probs)[::-1]
    fig = go.Figure(go.Bar(
        x=[probs[i] for i in order], y=[SHOT_TYPES[i] for i in order], orientation="h",
        marker=dict(color=BLUE), text=[f"{probs[i]:.0%}" for i in order], textposition="outside",
        hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
    fig.update_layout(height=330, margin=dict(l=10, r=40, t=40, b=10), plot_bgcolor="white",
                      title=dict(text=title, font=dict(size=14)))
    fig.update_xaxes(range=[0, max(probs) * 1.25], showgrid=True, gridcolor=GRID, tickformat=".0%")
    fig.update_yaxes(autorange="reversed")
    return fig


# ---------------------------------------------------------------- page
st.set_page_config(page_title="ShuttleNet demo", layout="wide")
st.title("🏸 Forecasting badminton rallies with ShuttleNet")
st.caption("Re-implementation of Wang et al., AAAI 2022, trained on ShuttleSet22 (CoachAI Badminton "
           "Challenge 2023, Track 2). Given the first strokes of a rally, the model forecasts each "
           "following stroke's shot type and landing spot.")

train, test, PLAYERS = load_data()

with st.sidebar:
    st.header("Settings")
    model_label = st.selectbox("Model", list(MODELS))
    run = MODELS[model_label]
    if not (RESULTS_DIR / run / "metrics.json").exists():
        st.error(f"No trained model found in results/{run}. Train it with "
                 f"`python code/train.py --model {run}`.")
        st.stop()
    model = load_model(run)
    mode = st.radio("Rally", ["Real test rally", "Build your own"], horizontal=True)
    K = st.slider("Sampled futures", 1, 30, 10, help="How many possible futures the model samples. "
                  "The forecast shown is their average.")
    seed = st.number_input("Random seed", 0, 9999, 0)

if mode == "Real test rally":
    with st.sidebar:
        rally_ids = [r["rally_id"] for r in test]
        if "rally_idx" not in st.session_state:
            st.session_state.rally_idx = 0
        if st.button("🎲 Random rally"):
            st.session_state.rally_idx = int(np.random.randint(len(test)))
        idx = st.selectbox("Test rally", range(len(test)), index=st.session_state.rally_idx,
                           format_func=lambda i: f"rally {rally_ids[i]} ({len(test[i]['type'])} strokes)")
        st.session_state.rally_idx = idx
        r = test[idx]
        n = len(r["type"])
        tau = st.slider("Strokes shown to the model (tau)", 1, min(8, n - 1), min(4, n - 1))
    shot, xy, player = r["type"].copy(), r["xy"].copy(), r["player"].copy()
    horizon = n - tau
else:
    with st.sidebar:
        tau = st.slider("Strokes you enter", 1, 8, 4)
        horizon = st.slider("Strokes to forecast", 1, 12, 6)
    st.subheader("Build your own rally")
    cols = st.columns(tau)
    shot, xy = [], []
    defaults = ["short service", "lob", "drop", "net shot", "lob", "smash", "defensive shot", "net shot"]
    for i, c in enumerate(cols):
        with c:
            st.markdown(f"**Stroke {i + 1}**")
            options = SHOT_TYPES if i == 0 else [s for s in SHOT_TYPES if "service" not in s]
            d = defaults[i] if defaults[i] in options else options[0]
            typ = st.selectbox("type", options, index=options.index(d), key=f"t{i}")
            depth = st.selectbox("depth", list(ZONES_DEPTH), index=2 if typ in ("lob", "clear", "long service") else 0,
                                 key=f"d{i}")
            side = st.selectbox("side", list(ZONES_X), index=1, key=f"x{i}")
        shot.append(TYPE_TO_ID[typ])
        # Consecutive shots land on opposite halves of the court.
        xy.append([ZONES_X[side], ZONES_DEPTH[depth] * (1 if i % 2 == 0 else -1)])
    shot, xy = np.array(shot), np.array(xy, dtype=np.float32)
    player = np.array([1, 2] * ((tau + horizon) // 2 + 1))[: tau + horizon]   # placeholders, set below
    r = None

# Players: who hits the odd strokes (side A) and the even strokes (side B).
with st.sidebar:
    st.subheader("Players")
    ids = list(PLAYERS)
    real_a = int(player[0]) - 1 if r is not None else 10
    real_b = int(player[1]) - 1 if r is not None and len(player) > 1 else 2
    a = st.selectbox("Side A (strokes 1, 3, 5, ...)", ids, index=ids.index(real_a), format_func=PLAYERS.get)
    b = st.selectbox("Side B (strokes 2, 4, 6, ...)", ids, index=ids.index(real_b), format_func=PLAYERS.get)
    if a == b:
        st.warning("Both sides are the same player; the model never saw that in training.")
    if run not in USES_PLAYERS:
        st.info(f"{model_label.split(' (')[0]} ignores who is playing, so changing players has no effect.")
player = np.array([a + 1 if i % 2 == 0 else b + 1 for i in range(tau + horizon)])

probs, mus, samples, sample_types = forecast(model, player, shot, xy, tau, horizon, K, seed)

given_types = [SHOT_TYPES[t - 1] for t in shot[:tau]]
future_true = None
if r is not None:
    future_true = (r["xy"][tau:, 0], r["xy"][tau:, 1], [SHOT_TYPES[t - 1] for t in r["type"][tau:]])

left, right = st.columns([3, 2])
with left:
    show_samples = st.checkbox("Show sampled futures", value=True)
    st.plotly_chart(court_figure(np.asarray(xy[:tau]), given_types, future_true, mus, samples,
                                 show_samples, tau), width="stretch")
    st.caption("Coordinates are ShuttleSet22's normalized landing positions; the net is y = 0. "
               "Hover over any point for details.")
with right:
    hitter = a if tau % 2 == 0 else b
    st.plotly_chart(next_stroke_bars(probs[0], f"Stroke {tau + 1}: what will player {hitter} play?"),
                    width="stretch")
    if r is not None:
        true_types = r["type"][tau:] - 1
        p_true = probs[np.arange(horizon), true_types]
        ce = float(-np.log(np.clip(p_true, 1e-8, None)).mean())
        acc = float((probs.argmax(1) == true_types).mean())
        mae = float(np.abs(mus - r["xy"][tau:]).mean())
        c1, c2, c3 = st.columns(3)
        c1.metric("Type CE ↓", f"{ce:.2f}")
        c2.metric("Top-1 type correct", f"{acc:.0%}")
        c3.metric("Landing MAE ↓", f"{mae:.2f}")

st.subheader("Stroke-by-stroke forecast")
rows = []
for i in range(horizon):
    top = np.argsort(probs[i])[::-1][:3]
    row = {"stroke": tau + i + 1,
           "hitter": f"player {a if (tau + i) % 2 == 0 else b}",
           "forecast (top 3)": ", ".join(f"{SHOT_TYPES[j]} {probs[i][j]:.0%}" for j in top)}
    if r is not None:
        real = SHOT_TYPES[r["type"][tau + i] - 1]
        row["what really happened"] = real
        row["model's chance for it"] = f"{probs[i][r['type'][tau + i] - 1]:.0%}"
        row["top guess right?"] = "✅" if SHOT_TYPES[top[0]] == real else "—"
    rows.append(row)
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
st.caption("Forecasts further ahead are less certain: each step builds on the model's own sampled "
           "guesses, not on the real strokes.")

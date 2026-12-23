"""Interactive demonstrator: generate an instance and compare the methods.

Run:  streamlit run demo/app.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from baselines import nearest_neighbour_tour, ortools_tour, tour_length_np  # noqa: E402
from env import generate_instances  # noqa: E402
from model import GraphRoutingPolicy  # noqa: E402


@st.cache_resource
def load_policy():
    ckpt = torch.load(ROOT / "checkpoints" / "policy.pt", weights_only=False)
    policy = GraphRoutingPolicy(dim=ckpt["args"]["dim"])
    policy.load_state_dict(ckpt["state_dict"])
    return policy.eval(), ckpt["args"]["nodes"]


st.title("Graph RL for routing — demo")
policy, trained_n = load_policy()
n = st.slider("Number of nodes", 10, 50, trained_n)
seed = st.number_input("Instance seed", value=7, step=1)
st.caption(f"The policy was trained on {trained_n}-node instances; larger sizes test generalisation.")

coords_t = generate_instances(1, n, seed=int(seed))
coords = coords_t[0].numpy()
with torch.no_grad():
    tours, _ = policy.multi_start(coords_t, greedy=True)
    rl_all = tours[0].numpy()
    rl = min(rl_all, key=lambda t: tour_length_np(coords, t))
methods = {"Nearest neighbour": nearest_neighbour_tour(coords),
           "Graph RL (best start)": rl,
           "OR-Tools": ortools_tour(coords, 0.5)}

cols = st.columns(3)
for col, (name, tour) in zip(cols, methods.items()):
    fig, ax = plt.subplots(figsize=(3, 3))
    t = np.append(tour, tour[0])
    ax.plot(coords[t, 0], coords[t, 1], "-")
    ax.scatter(coords[:, 0], coords[:, 1], s=12, zorder=3)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
    col.pyplot(fig)
    col.metric(name, f"{tour_length_np(coords, tour):.3f}")

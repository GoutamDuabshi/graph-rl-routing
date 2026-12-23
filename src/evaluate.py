"""Evaluate the trained policy against the baselines on a fixed test set.

Writes results/results.md, results/results.json and two SVG figures:
training_curve.svg and example_tours.svg.

Usage:  python src/evaluate.py --ckpt checkpoints/policy.pt --instances 200
"""
import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from baselines import nearest_neighbour_tour, ortools_tour, random_tour, tour_length_np  # noqa: E402
from env import generate_instances, tour_length  # noqa: E402
from model import GraphRoutingPolicy  # noqa: E402


def best_start(policy, coords):
    """Greedy rollout from every start node; keep the shortest tour per instance."""
    with torch.no_grad():
        tours, _ = policy.multi_start(coords, greedy=True)
    B, n, _ = tours.shape
    lens = tour_length(coords.repeat_interleave(n, dim=0), tours.view(B * n, n)).view(B, n)
    return tours[torch.arange(B), lens.argmin(dim=1)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/policy.pt")
    p.add_argument("--instances", type=int, default=200)
    p.add_argument("--ortools-time", type=float, default=0.5)
    p.add_argument("--out", default="results")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    ckpt = torch.load(args.ckpt, weights_only=False)
    targs = ckpt["args"]
    policy = GraphRoutingPolicy(dim=targs["dim"])
    policy.load_state_dict(ckpt["state_dict"])
    policy.eval()

    n = targs["nodes"]
    coords_t = generate_instances(args.instances, n, seed=1234)   # fixed test set
    coords = coords_t.numpy()
    rng = np.random.default_rng(0)

    def run(name, fn):
        t0 = time.time()
        tours = fn()
        secs = (time.time() - t0) / args.instances
        lens = np.array([tour_length_np(c, t) for c, t in zip(coords, tours)])
        return name, tours, lens, secs

    torch.manual_seed(0)
    runs = [
        run("Random tour", lambda: [random_tour(c, rng) for c in coords]),
        run("Nearest neighbour (heuristic)", lambda: [nearest_neighbour_tour(c) for c in coords]),
        run("Graph RL policy (greedy, 1 start)", lambda: policy(coords_t, greedy=True)[0].numpy()),
        run(f"Graph RL policy (greedy, best of {n} starts)", lambda: best_start(policy, coords_t).numpy()),
        run(f"OR-Tools, guided local search ({args.ortools_time}s)",
            lambda: [ortools_tour(c, args.ortools_time) for c in coords]),
    ]
    ref = runs[-1][2]

    rows = []
    for name, _, lens, secs in runs:
        gap = 100 * (lens / ref - 1)
        rows.append({"method": name, "mean_length": round(float(lens.mean()), 3),
                     "gap_to_ortools_pct": round(float(gap.mean()), 2),
                     "ms_per_instance": round(secs * 1000, 1)})

    (out / "results.json").write_text(json.dumps(
        {"nodes": n, "test_instances": args.instances, "train_args": targs, "results": rows}, indent=2))
    md = [f"Test set: {args.instances} random TSP instances with {n} nodes (seed 1234).", "",
          "| Method | Mean tour length | Gap to OR-Tools | Time / instance |",
          "|---|---|---|---|"]
    md += [f"| {r['method']} | {r['mean_length']} | {r['gap_to_ortools_pct']:+.2f}% | {r['ms_per_instance']} ms |"
           for r in rows]
    (out / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    # Figure 1: training curve
    log = list(csv.DictReader(open(out / "training_log.csv")))
    steps = [int(r["step"]) for r in log]
    plt.figure(figsize=(6.4, 3.8))
    plt.plot(steps, [float(r["train_mean_len"]) for r in log], label="sampled tours (train batch mean)", alpha=0.7)
    plt.plot(steps, [float(r["val_best_start_len"]) for r in log], label="greedy, best start (validation)", linewidth=2)
    plt.axhline(ref.mean(), color="black", linestyle="--", linewidth=1, label="OR-Tools reference (test)")
    plt.xlabel("training step")
    plt.ylabel(f"mean tour length (TSP-{n})")
    plt.title("Graph RL policy learning to route")
    plt.ylim(3.6, 7.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "training_curve.svg")
    plt.close()

    # Figure 2: one instance, three methods
    i = 0
    shown = [runs[1], runs[3], runs[4]]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    for ax, (name, tours, lens, _) in zip(axes, shown):
        t = np.append(tours[i], tours[i][0])
        ax.plot(coords[i][t, 0], coords[i][t, 1], "-", linewidth=1.5)
        ax.scatter(coords[i][:, 0], coords[i][:, 1], s=18, zorder=3)
        ax.set_title(f"{name}\nlength {lens[i]:.3f}", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
    plt.tight_layout()
    plt.savefig(out / "example_tours.svg")
    plt.close()


if __name__ == "__main__":
    main()

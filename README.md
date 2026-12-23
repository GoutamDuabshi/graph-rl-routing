# Graph Reinforcement Learning for Routing

A graph neural network policy that learns to solve routing problems (Euclidean TSP) with reinforcement learning, compared honestly against a classic heuristic and an operations-research solver.

The goal of the project is to understand, end to end, how deep RL can be applied to graph-based planning: how to model the problem as sequential decisions on a graph, how to train a policy without labelled solutions, and how to judge the result against strong non-learned baselines.

![Example tours](results/example_tours.svg)

## Results

Test set: 200 random TSP instances with 20 nodes (fixed seed), CPU only, after about 17 minutes of training on 2 CPU cores.

| Method | Mean tour length | Gap to OR-Tools | Time / instance |
|---|---|---|---|
| Random tour | 10.340 | +170.38% | 0.0 ms |
| Nearest neighbour (heuristic) | 4.473 | +16.43% | 0.2 ms |
| Graph RL policy (greedy, 1 start) | 4.094 | +6.63% | 1.5 ms |
| **Graph RL policy (greedy, best of 20 starts)** | **3.905** | **+1.65%** | **8.7 ms** |
| OR-Tools, guided local search (0.3 s) | 3.840 | reference | 301.6 ms |

**Takeaway:** after a short CPU training run, the learned policy closes most of the gap between a greedy heuristic and an OR solver — within 1.65% of OR-Tools while being roughly 35x faster per instance. OR-Tools is still better on quality; the RL policy trades a small amount of quality for speed.

![Training curve](results/training_curve.svg)

## How it works

**Problem as a sequential decision process (MDP).** State: the graph plus the partial tour (visited nodes, first node, current node). Action: the next unvisited node. Reward: negative total tour length at the end.

**Encoder — graph attention (PyTorch Geometric).** Each instance is turned into a sparse k-nearest-neighbour graph (k = 10). Three `GATv2Conv` layers with residual connections and layer norm produce an embedding for every node, so each node learns from its local neighbourhood instead of from all nodes at once.

**Decoder — attention pointer.** At each step a context vector (graph embedding + first node + current node) attends over the node embeddings and outputs a probability for every unvisited node; visited nodes are masked. This follows the encoder-decoder idea of Kool et al. (2019).

**Training — REINFORCE with a multi-start baseline (POMO).** For every instance the policy builds one tour starting from each node. The baseline for a rollout is the average length of all rollouts on the same instance, so the advantage is `tour_length - mean(tour_lengths)`. This needs no critic network and gives a low-variance learning signal (Kwon et al., 2020). An earlier version used a greedy-rollout baseline; it plateaued around tour length 4.44, which motivated the switch.

**Baselines.** Random tour (lower bar), nearest neighbour (greedy construction heuristic) and OR-Tools routing with guided local search (near-optimal reference).

## Project structure

```
src/env.py          instance generation, tour length, validity check
src/model.py        kNN graph, GATv2 encoder, pointer decoder, multi-start rollouts
src/baselines.py    random, nearest neighbour, OR-Tools
src/train.py        REINFORCE + POMO baseline, checkpointing and resume
src/evaluate.py     test-set comparison, results table and SVG figures
demo/app.py         interactive Streamlit demonstrator
tests/              unit tests (tour validity, graph shape, baselines)
results/            results table, training log and figures
checkpoints/        trained policy
```

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q tests                        # sanity checks
python src/train.py --steps 900                  # train (resume with --resume)
python src/evaluate.py --instances 200           # results table + figures
streamlit run demo/app.py                        # interactive demo
```

## Limitations and next steps

- Trained only on 20-node instances for a short time on CPU; larger instances and longer training on a GPU would be the next step. The demo lets you test generalisation to other sizes.
- OR-Tools remains the quality reference. Combining the learned policy with local search (e.g. 2-opt on top of the RL tour) is a natural improvement.
- Extend from TSP to constrained routing (capacities, time windows) and to other graph-based planning problems such as assignment and scheduling.
- Compare against off-the-shelf RL libraries (stable-baselines3, TorchRL) and exact integer-programming formulations for small instances.

## References

- W. Kool, H. van Hoof, M. Welling. *Attention, Learn to Solve Routing Problems!* ICLR 2019.
- Y.-D. Kwon et al. *POMO: Policy Optimization with Multiple Optima for Reinforcement Learning.* NeurIPS 2020.
- S. Brody, U. Alon, E. Yahav. *How Attentive are Graph Attention Networks?* (GATv2), ICLR 2022.
- Google OR-Tools, routing solver.

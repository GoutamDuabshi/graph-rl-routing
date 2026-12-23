Test set: 200 random TSP instances with 20 nodes (seed 1234).

| Method | Mean tour length | Gap to OR-Tools | Time / instance |
|---|---|---|---|
| Random tour | 10.34 | +170.38% | 0.0 ms |
| Nearest neighbour (heuristic) | 4.473 | +16.43% | 0.2 ms |
| Graph RL policy (greedy, 1 start) | 4.094 | +6.63% | 1.5 ms |
| Graph RL policy (greedy, best of 20 starts) | 3.905 | +1.65% | 8.7 ms |
| OR-Tools, guided local search (0.3s) | 3.84 | +0.00% | 301.6 ms |

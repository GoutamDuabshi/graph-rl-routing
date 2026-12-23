import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from baselines import nearest_neighbour_tour, ortools_tour, tour_length_np  # noqa: E402
from env import generate_instances, is_valid_tour, tour_length  # noqa: E402
from model import GraphRoutingPolicy, knn_edge_index  # noqa: E402


def test_square_tour_length():
    coords = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]])
    assert torch.isclose(tour_length(coords, torch.tensor([[0, 1, 2, 3]])), torch.tensor([4.0]))


def test_policy_returns_valid_tours():
    coords = generate_instances(8, 12, seed=1)
    policy = GraphRoutingPolicy(dim=32, layers=1, k=5)
    for greedy in (True, False):
        tours, logp = policy(coords, greedy=greedy)
        assert is_valid_tour(tours, 12)
        assert torch.all(logp <= 0)


def test_multi_start_covers_every_start_node():
    coords = generate_instances(4, 10, seed=4)
    policy = GraphRoutingPolicy(dim=32, layers=1, k=5)
    tours, logp = policy.multi_start(coords, greedy=True)
    assert tours.shape == (4, 10, 10) and logp.shape == (4, 10)
    assert is_valid_tour(tours.reshape(40, 10), 10)
    assert torch.equal(tours[:, :, 0], torch.arange(10).expand(4, 10))


def test_knn_graph_shape_and_no_self_loops():
    ei = knn_edge_index(generate_instances(3, 10, seed=2), k=4)
    assert ei.shape == (2, 3 * 10 * 4)
    assert not torch.any(ei[0] == ei[1])


def test_baselines_valid_and_ordered():
    coords = generate_instances(1, 15, seed=3)[0].numpy()
    nn_t, or_t = nearest_neighbour_tour(coords), ortools_tour(coords, time_limit_s=0.3)
    for t in (nn_t, or_t):
        assert sorted(t.tolist()) == list(range(15))
    assert tour_length_np(coords, or_t) <= tour_length_np(coords, nn_t) + 1e-9

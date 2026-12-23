"""Routing environment: random Euclidean TSP instances.

An instance is a set of n points in the unit square. A solution (tour) is a
permutation of the n nodes; its cost is the length of the closed tour.
"""
import torch


def generate_instances(batch_size: int, n_nodes: int, seed: int | None = None) -> torch.Tensor:
    """Return coordinates of shape (batch_size, n_nodes, 2), uniform in [0, 1]^2."""
    gen = torch.Generator()
    if seed is not None:
        gen.manual_seed(seed)
    else:
        gen.seed()
    return torch.rand(batch_size, n_nodes, 2, generator=gen)


def tour_length(coords: torch.Tensor, tours: torch.Tensor) -> torch.Tensor:
    """Length of each closed tour.

    coords: (B, n, 2) node coordinates
    tours:  (B, n) permutation of node indices
    returns (B,) tour lengths
    """
    ordered = coords.gather(1, tours.unsqueeze(-1).expand(-1, -1, 2))
    rolled = torch.roll(ordered, shifts=-1, dims=1)  # next node, wraps back to start
    return (ordered - rolled).norm(dim=-1).sum(dim=1)


def is_valid_tour(tours: torch.Tensor, n_nodes: int) -> bool:
    """True if every row visits each node exactly once."""
    expected = torch.arange(n_nodes).expand(tours.shape[0], -1)
    return bool(torch.equal(tours.sort(dim=1).values, expected))

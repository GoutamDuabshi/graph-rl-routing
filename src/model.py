"""Graph policy for routing: a GNN encoder (PyTorch Geometric) and an
attention-based pointer decoder that builds a tour one node at a time.

The design follows the encoder-decoder idea of Kool et al. (2019),
"Attention, Learn to Solve Routing Problems!", but uses graph attention
(GATv2) over a sparse k-nearest-neighbour graph instead of a full
Transformer encoder, so each node only exchanges messages with its
neighbours.
"""
import math

import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv


def knn_edge_index(coords: torch.Tensor, k: int) -> torch.Tensor:
    """Batched k-nearest-neighbour graph in PyG format.

    coords: (B, n, 2). Returns edge_index of shape (2, B * n * k), where node
    i of instance b has global index b * n + i (the usual PyG batching).
    Edges point from each neighbour to the node (source -> target).
    """
    B, n, _ = coords.shape
    dist = torch.cdist(coords, coords)                       # (B, n, n)
    dist.diagonal(dim1=1, dim2=2).fill_(float("inf"))         # no self loops
    nbrs = dist.topk(k, dim=-1, largest=False).indices        # (B, n, k)
    offset = (torch.arange(B) * n).view(B, 1, 1)
    target = (torch.arange(n).view(1, n, 1) + offset).expand(B, n, k)
    source = nbrs + offset
    return torch.stack([source.reshape(-1), target.reshape(-1)])


class GraphEncoder(nn.Module):
    """Stack of GATv2 layers with residual connections and layer norm."""

    def __init__(self, dim: int = 128, layers: int = 3, heads: int = 4):
        super().__init__()
        self.inp = nn.Linear(2, dim)
        self.convs = nn.ModuleList(
            [GATv2Conv(dim, dim // heads, heads=heads) for _ in range(layers)])
        self.norms1 = nn.ModuleList([nn.LayerNorm(dim) for _ in range(layers)])
        self.ffs = nn.ModuleList([
            nn.Sequential(nn.Linear(dim, 2 * dim), nn.ReLU(), nn.Linear(2 * dim, dim))
            for _ in range(layers)])
        self.norms2 = nn.ModuleList([nn.LayerNorm(dim) for _ in range(layers)])

    def forward(self, coords: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        B, n, _ = coords.shape
        h = self.inp(coords).reshape(B * n, -1)               # flat node features
        for conv, n1, ff, n2 in zip(self.convs, self.norms1, self.ffs, self.norms2):
            h = n1(h + conv(h, edge_index))
            h = n2(h + ff(h))
        return h.reshape(B, n, -1)


class PointerDecoder(nn.Module):
    """Chooses the next node given the graph, the first node and the last node."""

    def __init__(self, dim: int = 128, heads: int = 8, clip: float = 10.0):
        super().__init__()
        self.dim, self.clip = dim, clip
        self.first_placeholder = nn.Parameter(torch.randn(dim))
        self.last_placeholder = nn.Parameter(torch.randn(dim))
        self.context = nn.Linear(3 * dim, dim)
        self.glimpse = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.project_query = nn.Linear(dim, dim)
        self.project_key = nn.Linear(dim, dim)

    def forward(self, h: torch.Tensor, greedy: bool = False, start: torch.Tensor | None = None):
        """Decode a full tour.

        start: optional (B,) node index to force as the first node (used for
        multi-start rollouts); its probability is then not part of log-prob.
        Returns tours (B, n) and the summed log-probability of each tour (B,).
        """
        B, n, d = h.shape
        graph = h.mean(dim=1)
        keys = self.project_key(h)
        visited = torch.zeros(B, n, dtype=torch.bool)
        first = self.first_placeholder.expand(B, d)
        last = self.last_placeholder.expand(B, d)
        rows = torch.arange(B)
        tour, log_probs = [], []
        for step in range(n):
            q = self.context(torch.cat([graph, first, last], dim=-1)).unsqueeze(1)
            g, _ = self.glimpse(q, h, h, key_padding_mask=visited)
            logits = (self.project_query(g) @ keys.transpose(1, 2)).squeeze(1) / math.sqrt(d)
            logits = self.clip * torch.tanh(logits)
            logits = logits.masked_fill(visited, float("-inf"))
            probs = logits.log_softmax(dim=-1)
            if step == 0 and start is not None:
                nxt = start
            else:
                nxt = probs.argmax(-1) if greedy else torch.multinomial(probs.exp(), 1).squeeze(1)
                log_probs.append(probs[rows, nxt])
            tour.append(nxt)
            visited = visited.clone()
            visited[rows, nxt] = True
            if step == 0:
                first = h[rows, nxt]
            last = h[rows, nxt]
        return torch.stack(tour, dim=1), torch.stack(log_probs, dim=1).sum(dim=1)


class GraphRoutingPolicy(nn.Module):
    def __init__(self, dim: int = 128, layers: int = 3, k: int = 10):
        super().__init__()
        self.k = k
        self.encoder = GraphEncoder(dim, layers)
        self.decoder = PointerDecoder(dim)

    def forward(self, coords: torch.Tensor, greedy: bool = False):
        """One tour per instance; the policy also picks the first node."""
        k = min(self.k, coords.shape[1] - 1)
        h = self.encoder(coords, knn_edge_index(coords, k))
        return self.decoder(h, greedy=greedy)

    def multi_start(self, coords: torch.Tensor, greedy: bool = False):
        """One rollout from every start node (POMO, Kwon et al. 2020).

        The graph is encoded once and shared by all n rollouts.
        Returns tours (B, n, n) and log-probs (B, n).
        """
        B, n, _ = coords.shape
        k = min(self.k, n - 1)
        h = self.encoder(coords, knn_edge_index(coords, k))
        h_rep = h.repeat_interleave(n, dim=0)                  # (B*n, n, d)
        starts = torch.arange(n).repeat(B)                    # every node once
        tours, logp = self.decoder(h_rep, greedy=greedy, start=starts)
        return tours.view(B, n, n), logp.view(B, n)

"""Non-learned baselines that every RL result is compared against.

- random tour: a lower bar
- nearest neighbour: the classic greedy construction heuristic
- OR-Tools: an operations-research solver (guided local search), used as
  the near-optimal reference
"""
import numpy as np
from ortools.constraint_solver import pywrapcp, routing_enums_pb2


def random_tour(coords: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return rng.permutation(len(coords))


def nearest_neighbour_tour(coords: np.ndarray, start: int = 0) -> np.ndarray:
    n = len(coords)
    unvisited = set(range(n)) - {start}
    tour = [start]
    while unvisited:
        cur = coords[tour[-1]]
        nxt = min(unvisited, key=lambda j: np.linalg.norm(coords[j] - cur))
        tour.append(nxt)
        unvisited.remove(nxt)
    return np.array(tour)


def ortools_tour(coords: np.ndarray, time_limit_s: float = 0.5, scale: int = 10_000) -> np.ndarray:
    """Solve with OR-Tools routing (cheapest-arc start + guided local search)."""
    n = len(coords)
    dist = np.rint(np.linalg.norm(coords[:, None] - coords[None], axis=-1) * scale).astype(int)
    manager = pywrapcp.RoutingIndexManager(n, 1, 0)
    routing = pywrapcp.RoutingModel(manager)

    def cost(i, j):
        return int(dist[manager.IndexToNode(i), manager.IndexToNode(j)])

    routing.SetArcCostEvaluatorOfAllVehicles(routing.RegisterTransitCallback(cost))
    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    params.time_limit.FromMilliseconds(int(time_limit_s * 1000))
    solution = routing.SolveWithParameters(params)

    tour, idx = [], routing.Start(0)
    while not routing.IsEnd(idx):
        tour.append(manager.IndexToNode(idx))
        idx = solution.Value(routing.NextVar(idx))
    return np.array(tour)


def tour_length_np(coords: np.ndarray, tour: np.ndarray) -> float:
    pts = coords[tour]
    return float(np.linalg.norm(pts - np.roll(pts, -1, axis=0), axis=1).sum())

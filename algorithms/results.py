"""Result containers shared by the MST and shortest-path algorithms."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

INF = float("inf")


@dataclass
class MSTResult:
    """Minimum spanning tree / forest produced by Prim or Kruskal.

    ``edges`` holds ``(u, v, w)`` with ``u < v``. For a graph with V vertices
    and c connected components a minimum spanning *forest* has V - c edges.
    """

    algorithm: str
    edges: List[Tuple[int, int, float]]
    total_weight: float
    num_vertices: int
    num_components: int
    operations: Dict[str, int] = field(default_factory=dict)

    @property
    def num_edges(self) -> int:
        return len(self.edges)

    @property
    def is_spanning_tree(self) -> bool:
        """True when the input graph was connected (forest has one tree)."""
        return self.num_components <= 1

    def edge_set(self) -> set:
        return {(min(u, v), max(u, v)) for u, v, _ in self.edges}


@dataclass
class ShortestPathResult:
    """Single-source shortest paths (Dijkstra)."""

    algorithm: str
    source: int
    dist: List[float]
    pred: List[int]                      # -1 = no predecessor
    operations: Dict[str, int] = field(default_factory=dict)

    def reachable(self, target: int) -> bool:
        return self.dist[target] != INF

    def path_to(self, target: int) -> Optional[List[int]]:
        """Vertex sequence source → target, or ``None`` if unreachable."""
        if self.dist[target] == INF:
            return None
        path = [target]
        while path[-1] != self.source:
            p = self.pred[path[-1]]
            if p == -1:                     # defensive: broken predecessor chain
                return None
            path.append(p)
        path.reverse()
        return path

    def num_reachable(self) -> int:
        return sum(1 for d in self.dist if d != INF)


@dataclass
class AllPairsResult:
    """All-pairs shortest paths (Floyd-Warshall or repeated Dijkstra).

    ``nxt[i][j]`` is the vertex following ``i`` on a shortest i → j route
    (-1 if unreachable), enabling O(path length) route reconstruction.
    """

    algorithm: str
    dist: List[List[float]]
    nxt: List[List[int]]
    operations: Dict[str, int] = field(default_factory=dict)
    # Optional per-source predecessor rows (repeated Dijkstra). When present
    # routes are rebuilt from the source's own shortest-path tree, which stays
    # consistent even when zero-weight edges create ties between trees.
    pred: Optional[List[List[int]]] = None

    @property
    def n(self) -> int:
        return len(self.dist)

    def path(self, i: int, j: int) -> Optional[List[int]]:
        if self.dist[i][j] == INF:
            return None
        if self.pred is not None:
            row = self.pred[i]
            route = [j]
            while route[-1] != i:
                p = row[route[-1]]
                if p == -1:
                    return None
                route.append(p)
            route.reverse()
            return route
        route = [i]
        guard = 0
        while i != j:
            i = self.nxt[i][j]
            if i == -1 or guard > self.n:   # cannot happen with valid input
                return None
            route.append(i)
            guard += 1
        return route

    def reachable_pairs(self) -> int:
        """Number of ordered pairs (i, j), i ≠ j, with a finite distance."""
        n = self.n
        return sum(
            1 for i in range(n) for j in range(n) if i != j and self.dist[i][j] != INF
        )

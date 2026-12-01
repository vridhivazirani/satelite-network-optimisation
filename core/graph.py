"""Undirected weighted graph stored as an adjacency list.

Vertices are the integers ``0 .. n-1``. Each vertex may carry a human readable
label (e.g. a satellite identifier). Adjacency is stored as a list of
dictionaries ``adj[u] = {v: w(u, v)}`` which is still an adjacency list in the
classical sense (one neighbour collection per vertex, total size Θ(V + E)) while
allowing O(1) average-time edge lookup / deletion, which the dynamic simulation
needs when links are removed and restored.

The graph is *simple* (no parallel edges, no self loops) and *undirected*: the
weight of (u, v) equals the weight of (v, u). Edge weights must be finite and
non-negative because every algorithm in this project (Dijkstra in particular)
assumes non-negative weights.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

Edge = Tuple[int, int, float]


class Graph:
    """Simple undirected weighted graph with an adjacency-list representation."""

    __slots__ = ("_adj", "labels", "_m")

    def __init__(self, n: int = 0, labels: Optional[Sequence[str]] = None) -> None:
        if n < 0:
            raise ValueError("number of vertices must be non-negative")
        self._adj: List[Dict[int, float]] = [dict() for _ in range(n)]
        if labels is not None:
            if len(labels) != n:
                raise ValueError("labels must have exactly n entries")
            self.labels: List[str] = [str(x) for x in labels]
        else:
            self.labels = [str(i) for i in range(n)]
        self._m = 0

    # ------------------------------------------------------------------ build
    @classmethod
    def from_edges(
        cls, n: int, edges: Iterable[Edge], labels: Optional[Sequence[str]] = None
    ) -> "Graph":
        g = cls(n, labels)
        for u, v, w in edges:
            g.add_edge(u, v, w)
        return g

    def add_vertex(self, label: Optional[str] = None) -> int:
        self._adj.append(dict())
        idx = len(self._adj) - 1
        self.labels.append(str(idx) if label is None else str(label))
        return idx

    def _check_vertex(self, u: int) -> None:
        if not (0 <= u < len(self._adj)):
            raise IndexError(f"vertex {u} out of range 0..{len(self._adj) - 1}")

    def add_edge(self, u: int, v: int, w: float) -> None:
        """Insert (or overwrite) undirected edge {u, v} with weight ``w``."""
        self._check_vertex(u)
        self._check_vertex(v)
        if u == v:
            raise ValueError("self loops are not allowed in a communication graph")
        w = float(w)
        if math.isnan(w) or math.isinf(w) or w < 0:
            raise ValueError(f"edge weight must be finite and non-negative, got {w}")
        if v not in self._adj[u]:
            self._m += 1
        self._adj[u][v] = w
        self._adj[v][u] = w

    def remove_edge(self, u: int, v: int) -> bool:
        """Remove edge {u, v}. Returns ``True`` if the edge existed."""
        self._check_vertex(u)
        self._check_vertex(v)
        if v in self._adj[u]:
            del self._adj[u][v]
            del self._adj[v][u]
            self._m -= 1
            return True
        return False

    def isolate_vertex(self, u: int) -> int:
        """Delete every edge incident to ``u`` (models a satellite failure)."""
        self._check_vertex(u)
        nbrs = list(self._adj[u].keys())
        for v in nbrs:
            self.remove_edge(u, v)
        return len(nbrs)

    # ---------------------------------------------------------------- queries
    @property
    def n(self) -> int:
        return len(self._adj)

    @property
    def m(self) -> int:
        return self._m

    def __len__(self) -> int:
        return len(self._adj)

    def neighbors(self, u: int) -> Iterator[Tuple[int, float]]:
        return iter(self._adj[u].items())

    def adjacency(self) -> List[Dict[int, float]]:
        """Direct (read-only by convention) access to the adjacency list."""
        return self._adj

    def degree(self, u: int) -> int:
        return len(self._adj[u])

    def has_edge(self, u: int, v: int) -> bool:
        return v in self._adj[u]

    def weight(self, u: int, v: int) -> float:
        return self._adj[u][v]

    def edges(self) -> List[Edge]:
        """Every undirected edge exactly once, as ``(u, v, w)`` with ``u < v``."""
        out: List[Edge] = []
        for u, nbrs in enumerate(self._adj):
            for v, w in nbrs.items():
                if u < v:
                    out.append((u, v, w))
        return out

    def total_weight(self) -> float:
        return sum(w for _, _, w in self.edges())

    def density(self) -> float:
        """|E| / (|V|(|V|-1)/2); 0 for graphs with fewer than two vertices."""
        n = self.n
        return 0.0 if n < 2 else self._m / (n * (n - 1) / 2)

    def copy(self) -> "Graph":
        g = Graph(self.n, list(self.labels))
        g._adj = [dict(nbrs) for nbrs in self._adj]
        g._m = self._m
        return g

    def connected_components(self) -> List[List[int]]:
        """Connected components via iterative depth-first search, O(V + E)."""
        seen = [False] * self.n
        comps: List[List[int]] = []
        for s in range(self.n):
            if seen[s]:
                continue
            seen[s] = True
            stack = [s]
            comp = []
            while stack:
                u = stack.pop()
                comp.append(u)
                for v in self._adj[u]:
                    if not seen[v]:
                        seen[v] = True
                        stack.append(v)
            comps.append(sorted(comp))
        return comps

    def is_connected(self) -> bool:
        return self.n <= 1 or len(self.connected_components()) == 1

    def index_of(self, label: str) -> int:
        return self.labels.index(str(label))

    def __repr__(self) -> str:
        return f"Graph(n={self.n}, m={self.m})"

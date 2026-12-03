"""Failure and resilience analysis.

Removes satellites from a fixed graph snapshot according to a strategy and
measures how connectivity degrades. All measurements use the project's own
algorithms (DFS components, Kruskal forest, Tarjan cut vertices).

Strategies
----------
``random``    uniformly random failures (e.g. hardware faults);
``degree``    highest-degree satellites first (targeted / worst-case hubs),
              degrees recomputed after each removal (adaptive attack);
``cut``       articulation points first, then highest degree.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from algorithms.connectivity import articulation_points_and_bridges
from algorithms.kruskal import kruskal_mst
from core.graph import Graph


def remove_vertices(graph: Graph, removed: Sequence[int]) -> Graph:
    """Return a copy of ``graph`` with every edge of ``removed`` vertices cut.

    Removed vertices stay as isolated vertices so indices are preserved; the
    metrics below ignore them explicitly.
    """
    g = graph.copy()
    for v in removed:
        g.isolate_vertex(v)
    return g


def _alive_stats(g: Graph, alive: np.ndarray) -> Dict[str, float]:
    comps = [c for c in g.connected_components() if alive[c[0]]]
    n_alive = int(alive.sum())
    sizes = [len(c) for c in comps]
    largest = max(sizes, default=0)
    pairs_total = n_alive * (n_alive - 1)
    reach = sum(s * (s - 1) for s in sizes)
    msf = kruskal_mst(g)
    return {
        "alive": n_alive,
        "components": len(comps),
        "largest_component_fraction": largest / g.n if g.n else 0.0,
        "reachable_pair_fraction": reach / pairs_total if pairs_total else 0.0,
        "msf_weight": msf.total_weight,
    }


def failure_order(graph: Graph, strategy: str, seed: int = 0) -> List[int]:
    n = graph.n
    if strategy == "random":
        return np.random.default_rng(seed).permutation(n).tolist()
    g = graph.copy()
    alive = set(range(n))
    order: List[int] = []
    while alive:
        if strategy == "cut":
            cut, _ = articulation_points_and_bridges(g)
            cut &= alive
            pool = cut if cut else alive
        elif strategy == "degree":
            pool = alive
        else:
            raise ValueError(f"unknown strategy {strategy!r}")
        v = max(pool, key=lambda x: (g.degree(x), -x))
        order.append(v)
        alive.discard(v)
        g.isolate_vertex(v)
    return order


def resilience_curve_rows(
    graph: Graph, strategy: str = "random", steps: int = 20, max_fraction: float = 0.5, seed: int = 0
) -> List[Dict[str, float]]:
    """Connectivity metrics (plain dicts) after removing 0 … ``max_fraction`` of satellites."""
    n = graph.n
    order = failure_order(graph, strategy, seed)
    rows: List[Dict[str, float]] = []
    for k in sorted({int(round(f * n)) for f in np.linspace(0, max_fraction, steps + 1)}):
        removed = order[:k]
        g = remove_vertices(graph, removed)
        alive = np.ones(n, dtype=bool)
        alive[removed] = False
        row: Dict[str, float] = {"strategy": strategy, "removed": k, "removed_fraction": k / n if n else 0.0}
        row.update(_alive_stats(g, alive))
        rows.append(row)
    return rows


def resilience_curve(graph: Graph, strategy: str = "random", steps: int = 20, max_fraction: float = 0.5, seed: int = 0):
    """Connectivity metrics after removing 0 … ``max_fraction`` of satellites."""
    import pandas as pd

    return pd.DataFrame(resilience_curve_rows(graph, strategy, steps, max_fraction, seed))


def critical_elements(graph: Graph):
    """Single points of failure: (articulation points, bridges)."""
    return articulation_points_and_bridges(graph)

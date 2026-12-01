"""Network-level metrics computed with the project's own algorithms."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import List, Optional

import numpy as np

from algorithms.dijkstra import dijkstra
from algorithms.kruskal import kruskal_mst
from algorithms.results import INF
from simulation.graph_builder import GraphSnapshot


@dataclass
class NetworkMetrics:
    total_satellites: int
    active_satellites: int
    links: int
    components: int
    largest_component: int
    connected: bool
    density: float
    average_degree: float
    average_link_distance_km: float
    average_link_delay_ms: float
    msf_weight: float
    msf_edges: int
    reachable_pair_fraction: float
    average_path_cost: float
    network_diameter: float
    sampled_sources: int
    unit: str

    def to_dict(self) -> dict:
        return asdict(self)


def compute_metrics(snap: GraphSnapshot, max_sources: int = 120, seed: int = 0) -> NetworkMetrics:
    """Summarise a snapshot.

    Path statistics run Dijkstra from every vertex when V ≤ ``max_sources``
    and from a fixed random sample of sources otherwise (reported in
    ``sampled_sources``) to keep the interface responsive at V = 500.
    """
    g = snap.graph
    n = g.n
    comps = g.connected_components()
    largest = max((len(c) for c in comps), default=0)
    dists = [a.distance_km for a in snap.links.values()]
    delays = [a.delay_ms for a in snap.links.values()]
    msf = kruskal_mst(g)

    if n <= max_sources:
        sources = list(range(n))
    else:
        rng = np.random.default_rng(seed)
        sources = sorted(rng.choice(n, size=max_sources, replace=False).tolist())
    reach = total = 0
    path_sum = 0.0
    diameter = 0.0
    for s in sources:
        d = dijkstra(g, s).dist
        for t in range(n):
            if t == s:
                continue
            total += 1
            if d[t] != INF:
                reach += 1
                path_sum += d[t]
                if d[t] > diameter:
                    diameter = d[t]
    return NetworkMetrics(
        total_satellites=int(len(snap.active_mask)),
        active_satellites=n,
        links=g.m,
        components=len(comps),
        largest_component=largest,
        connected=(len(comps) == 1),
        density=g.density(),
        average_link_distance_km=float(np.mean(dists)) if dists else 0.0,
        average_link_delay_ms=float(np.mean(delays)) if delays else 0.0,
        average_degree=(2 * g.m / n) if n else 0.0,
        msf_weight=msf.total_weight,
        msf_edges=msf.num_edges,
        reachable_pair_fraction=(reach / total) if total else (1.0 if n == 1 else 0.0),
        average_path_cost=(path_sum / reach) if reach else math.nan,
        network_diameter=diameter if reach else math.nan,
        sampled_sources=len(sources),
        unit=snap.unit,
    )

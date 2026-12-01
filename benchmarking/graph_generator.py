"""Benchmark graph datasets (sparse and dense) built from satellite geometry.

Two separate families are generated for every size V ∈ {10, 25, 50, 100, 250, 500}:

``sparse``  Walker-delta constellation, each satellite limited to its 4
            mutual-nearest line-of-sight neighbours within 6,000 km
            (typical ISL terminal count). E = Θ(V), average degree ≤ 4.
``dense``   the same constellation with range, line-of-sight and terminal
            limits disabled: the *complete* geometric graph, E = V(V−1)/2.
            Physically unrealistic on purpose — it stresses the E-dependent
            terms of the complexity bounds.

Edge weights are Euclidean distances in km. Generation is deterministic for
a given seed, so every benchmark run measures identical inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List

from core.graph import Graph
from simulation.graph_builder import LinkConfig, build_graph
from simulation.satellite_generator import ConstellationConfig, generate_constellation

BENCHMARK_SIZES = (10, 25, 50, 100, 250, 500)
FAMILIES = ("sparse", "dense")


@dataclass
class BenchmarkGraph:
    family: str
    n: int
    graph: Graph
    description: str

    @property
    def m(self) -> int:
        return self.graph.m


def link_config_for(family: str) -> LinkConfig:
    if family == "sparse":
        return LinkConfig(max_range_km=6000.0, weight_model="distance", require_line_of_sight=True, max_links_per_satellite=4)
    if family == "dense":
        return LinkConfig(max_range_km=1e6, weight_model="distance", require_line_of_sight=False, max_links_per_satellite=0)
    raise ValueError(f"unknown family {family!r}")


def make_benchmark_graph(family: str, n: int, seed: int = 2024, altitude_km: float = 550.0) -> BenchmarkGraph:
    model = generate_constellation(
        ConstellationConfig(num_satellites=n, altitude_km=altitude_km, inclination_deg=53.0, seed=seed, altitude_jitter_km=20.0)
    )
    snap = build_graph(model.positions_eci(0.0), [s.sat_id for s in model.satellites], link_config_for(family))
    desc = f"{family}: Walker 53° {n} sats @ {altitude_km:.0f} km, V={snap.graph.n}, E={snap.graph.m}"
    return BenchmarkGraph(family, n, snap.graph, desc)


def make_suite(sizes: Iterable[int] = BENCHMARK_SIZES, families: Iterable[str] = FAMILIES, seed: int = 2024) -> List[BenchmarkGraph]:
    return [make_benchmark_graph(f, n, seed) for f in families for n in sizes]

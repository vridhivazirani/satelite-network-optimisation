"""Graph-generation engine: satellite positions → weighted communication graph.

Edge feasibility (all must hold)
--------------------------------
1. Both satellites are *active* (not failed) and have a valid position.
2. Euclidean distance d(u, v) ≤ ``max_range_km`` (communication range).
3. Optional line of sight: the straight segment between the satellites stays
   above Earth's surface plus an atmospheric margin (default 80 km).
4. Optional terminal limit: each satellite may keep at most ``k`` links; an
   edge survives only if each endpoint lists the other among its k nearest
   feasible neighbours (*mutual* k-NN), so no node exceeds k links.
5. The link has not been manually disabled by the user.

Edge-weight models (all non-negative, physically consistent units)
------------------------------------------------------------------
``distance``  w = d                                       [km]
``delay``     w = d / c · 1000                            [ms] (one-way, vacuum)
``cost``      w = α · d / R  +  (1 − α) · (−ln ρ)         [dimensionless]

where R is the communication range and ρ ∈ (0, 1] a *simulated* link
reliability ρ = h_u · h_v · (1 − β (d/R)²) built from per-satellite health
factors h and a distance-degradation coefficient β. Because −ln is additive
over a route, minimising Σ −ln ρ maximises the product of link reliabilities
(i.e. the end-to-end route reliability). The composite cost is a modelling
device — it is **not** a measured operational quantity.

The propagation delay is the *physical lower bound* (speed of light in vacuum
along the straight line). Real latency adds processing, queuing, switching and
pointing/acquisition delays, none of which are modelled.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

import numpy as np

from core.constants import DEFAULT_ATMOSPHERE_MARGIN_KM, EARTH_RADIUS_KM, SPEED_OF_LIGHT_KM_S
from core.graph import Graph
from simulation.geometry import segment_clears_earth

WEIGHT_MODELS = {
    "distance": ("Euclidean distance", "km"),
    "delay": ("Propagation delay (d/c)", "ms"),
    "cost": ("Composite cost (distance + reliability)", "cost units"),
}


@dataclass
class LinkConfig:
    max_range_km: float = 5000.0
    weight_model: str = "distance"
    require_line_of_sight: bool = True
    atmosphere_margin_km: float = DEFAULT_ATMOSPHERE_MARGIN_KM
    max_links_per_satellite: int = 0          # 0 = unlimited
    cost_alpha: float = 0.5                   # share of distance term in 'cost'
    reliability_decay: float = 0.3            # β in ρ = h_u h_v (1 − β (d/R)²)

    def validate(self) -> None:
        if self.max_range_km <= 0:
            raise ValueError("communication range must be positive")
        if self.weight_model not in WEIGHT_MODELS:
            raise ValueError(f"weight model must be one of {list(WEIGHT_MODELS)}")
        if not 0.0 <= self.cost_alpha <= 1.0:
            raise ValueError("cost_alpha must lie in [0, 1]")
        if not 0.0 <= self.reliability_decay < 1.0:
            raise ValueError("reliability_decay must lie in [0, 1)")
        if self.max_links_per_satellite < 0:
            raise ValueError("max_links_per_satellite must be ≥ 0")

    @property
    def unit(self) -> str:
        return WEIGHT_MODELS[self.weight_model][1]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class LinkAttributes:
    distance_km: float
    delay_ms: float
    reliability: float
    cost: float
    weight: float


@dataclass
class GraphSnapshot:
    """A frozen communication graph at one instant.

    ``graph`` vertices are 0..k−1 and correspond to *active* satellites only;
    ``vertex_to_sat[v]`` gives the global satellite index (row in the
    constellation) and ``sat_to_vertex`` the inverse map. All algorithms in a
    benchmark comparison receive the very same ``graph`` object.
    """

    graph: Graph
    vertex_to_sat: List[int]
    sat_to_vertex: Dict[int, int]
    links: Dict[Tuple[int, int], LinkAttributes]     # keyed by vertex pair (u<v)
    positions_km: np.ndarray                         # (N, 3) ECI for ALL satellites
    active_mask: np.ndarray                          # (N,) bool
    config: LinkConfig
    time_s: float = 0.0
    excluded_by_range: int = 0
    excluded_by_los: int = 0
    excluded_by_terminals: int = 0
    excluded_manually: int = 0

    @property
    def unit(self) -> str:
        return self.config.unit

    def sat_pair(self, u: int, v: int) -> Tuple[int, int]:
        a, b = self.vertex_to_sat[u], self.vertex_to_sat[v]
        return (a, b) if a < b else (b, a)

    def link(self, u: int, v: int) -> LinkAttributes:
        return self.links[(u, v) if u < v else (v, u)]

    def global_edges(self) -> Set[Tuple[int, int]]:
        return {self.sat_pair(u, v) for (u, v) in self.links}


def link_reliability(d_km: np.ndarray, h_u: np.ndarray, h_v: np.ndarray, cfg: LinkConfig) -> np.ndarray:
    ratio = np.clip(d_km / cfg.max_range_km, 0.0, 1.0)
    return np.clip(h_u * h_v * (1.0 - cfg.reliability_decay * ratio ** 2), 1e-12, 1.0)


def build_graph(
    positions_km: np.ndarray,
    labels: Sequence[str],
    config: LinkConfig,
    active_mask: Optional[np.ndarray] = None,
    health: Optional[np.ndarray] = None,
    disabled_links: Optional[Set[Tuple[int, int]]] = None,
    time_s: float = 0.0,
) -> GraphSnapshot:
    """Build the communication graph for one instant.

    ``disabled_links`` contains *global satellite index* pairs (i < j).
    """
    config.validate()
    pos = np.asarray(positions_km, dtype=float).reshape(-1, 3)
    n_all = pos.shape[0]
    if len(labels) != n_all:
        raise ValueError("labels and positions length differ")
    active = np.ones(n_all, dtype=bool) if active_mask is None else np.asarray(active_mask, dtype=bool).copy()
    active &= np.all(np.isfinite(pos), axis=1)                 # drop failed propagations
    hlt = np.ones(n_all) if health is None else np.asarray(health, dtype=float)
    disabled = disabled_links or set()

    vertex_to_sat = [int(i) for i in np.flatnonzero(active)]
    sat_to_vertex = {s: v for v, s in enumerate(vertex_to_sat)}
    k = len(vertex_to_sat)
    graph = Graph(k, [labels[s] for s in vertex_to_sat])
    snap = GraphSnapshot(graph, vertex_to_sat, sat_to_vertex, {}, pos, active, config, time_s)
    if k < 2:
        return snap

    P = pos[vertex_to_sat]
    iu, ju = np.triu_indices(k, 1)
    diff = P[iu] - P[ju]
    dist = np.sqrt(np.einsum("ij,ij->i", diff, diff))
    in_range = dist <= config.max_range_km
    snap.excluded_by_range = int((~in_range).sum())
    iu, ju, dist = iu[in_range], ju[in_range], dist[in_range]

    if config.require_line_of_sight and len(iu):
        clear = segment_clears_earth(P[iu], P[ju], EARTH_RADIUS_KM + config.atmosphere_margin_km)
        snap.excluded_by_los = int((~clear).sum())
        iu, ju, dist = iu[clear], ju[clear], dist[clear]

    if config.max_links_per_satellite > 0 and len(iu):
        kmax = config.max_links_per_satellite
        order = np.argsort(dist, kind="stable")
        chosen: List[Set[int]] = [set() for _ in range(k)]
        nearest: List[List[int]] = [[] for _ in range(k)]
        for idx in order:                          # k nearest feasible per node
            a, b = int(iu[idx]), int(ju[idx])
            if len(nearest[a]) < kmax:
                nearest[a].append(b)
            if len(nearest[b]) < kmax:
                nearest[b].append(a)
        for a in range(k):
            chosen[a] = set(nearest[a])
        keep = np.array([int(b) in chosen[int(a)] and int(a) in chosen[int(b)] for a, b in zip(iu, ju)], dtype=bool)
        snap.excluded_by_terminals = int((~keep).sum())
        iu, ju, dist = iu[keep], ju[keep], dist[keep]

    if disabled and len(iu):
        g_i = np.asarray(vertex_to_sat)[iu]
        g_j = np.asarray(vertex_to_sat)[ju]
        keep = np.array([(min(a, b), max(a, b)) not in disabled for a, b in zip(g_i, g_j)], dtype=bool)
        snap.excluded_manually = int((~keep).sum())
        iu, ju, dist = iu[keep], ju[keep], dist[keep]

    if not len(iu):
        return snap
    h = hlt[vertex_to_sat]
    delay_ms = dist / SPEED_OF_LIGHT_KM_S * 1000.0
    rel = link_reliability(dist, h[iu], h[ju], config)
    cost = config.cost_alpha * (dist / config.max_range_km) + (1.0 - config.cost_alpha) * (-np.log(rel))
    weight = {"distance": dist, "delay": delay_ms, "cost": cost}[config.weight_model]

    for a, b, d, dl, r, c, w in zip(iu.tolist(), ju.tolist(), dist.tolist(), delay_ms.tolist(), rel.tolist(), cost.tolist(), weight.tolist()):
        graph.add_edge(a, b, w)
        snap.links[(a, b)] = LinkAttributes(d, dl, r, c, w)
    return snap

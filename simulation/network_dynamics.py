"""Dynamic network simulation.

``NetworkSimulation`` owns the *mutable* state of the scenario:

* simulation clock ``time_s`` (satellites move along their orbits);
* the link configuration (communication range, weight model, …);
* the set of failed satellites and manually disabled links.

Every query builds an immutable :class:`GraphSnapshot` from that state, so
all algorithms invoked after an operation see the same, consistent graph.
After each operation the MST/forest and path metrics are recomputed from
scratch and an event is appended to ``history`` with before/after values,
which is what the dashboard plots.

Note on semantics: a manually disabled link stays disabled while the
satellites move; *restoring* it only re-allows it — it reappears only if the
geometry (range, line of sight, terminal limit) still permits it.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from simulation.graph_builder import GraphSnapshot, LinkConfig, build_graph
from simulation.metrics import NetworkMetrics, compute_metrics
from simulation.satellite_generator import ConstellationModel


@dataclass
class SimulationEvent:
    step: int
    time_s: float
    operation: str
    detail: str
    links_added: int
    links_removed: int
    metrics: NetworkMetrics


class NetworkSimulation:
    def __init__(self, model: ConstellationModel, config: LinkConfig, time_s: float = 0.0, metrics_sources: int = 120):
        config.validate()
        self.model = model
        self.config = copy.deepcopy(config)
        self.time_s = float(time_s)
        self.failed: Set[int] = set()
        self.disabled_links: Set[Tuple[int, int]] = set()
        self.history: List[SimulationEvent] = []
        self.metrics_sources = metrics_sources
        self._snapshot: Optional[GraphSnapshot] = None
        self._metrics: Optional[NetworkMetrics] = None
        self._record("initialise", f"{model.label}; range {config.max_range_km:.0f} km", set())

    # --------------------------------------------------------------- helpers
    @property
    def labels(self) -> List[str]:
        return [s.sat_id for s in self.model.satellites]

    def _health(self) -> np.ndarray:
        return np.array([s.health for s in self.model.satellites], dtype=float)

    def active_mask(self) -> np.ndarray:
        mask = np.ones(self.model.size, dtype=bool)
        if self.failed:
            mask[list(self.failed)] = False
        return mask

    def snapshot(self) -> GraphSnapshot:
        if self._snapshot is None:
            self._snapshot = build_graph(
                self.model.positions_eci(self.time_s),
                self.labels,
                self.config,
                active_mask=self.active_mask(),
                health=self._health(),
                disabled_links=self.disabled_links,
                time_s=self.time_s,
            )
        return self._snapshot

    def metrics(self) -> NetworkMetrics:
        if self._metrics is None:
            self._metrics = compute_metrics(self.snapshot(), max_sources=self.metrics_sources)
        return self._metrics

    def _invalidate(self) -> Set[Tuple[int, int]]:
        before = self.snapshot().global_edges()
        self._snapshot = None
        self._metrics = None
        return before

    def _record(self, op: str, detail: str, before_edges: Set[Tuple[int, int]]) -> SimulationEvent:
        after = self.snapshot().global_edges()
        ev = SimulationEvent(
            step=len(self.history),
            time_s=self.time_s,
            operation=op,
            detail=detail,
            links_added=len(after - before_edges) if self.history else len(after),
            links_removed=len(before_edges - after) if self.history else 0,
            metrics=self.metrics(),
        )
        self.history.append(ev)
        return ev

    def _check_sat(self, i: int) -> None:
        if not (0 <= i < self.model.size):
            raise IndexError(f"satellite index {i} out of range")

    # ------------------------------------------------------------ operations
    def step(self, dt_s: float) -> SimulationEvent:
        before = self._invalidate()
        self.time_s += float(dt_s)
        return self._record("advance time", f"+{dt_s:.0f} s → {self.model.epoch_description(self.time_s)}", before)

    def set_range(self, range_km: float) -> SimulationEvent:
        if range_km <= 0:
            raise ValueError("range must be positive")
        before = self._invalidate()
        old = self.config.max_range_km
        self.config.max_range_km = float(range_km)
        return self._record("change range", f"{old:.0f} km → {range_km:.0f} km", before)

    def update_config(self, **changes) -> SimulationEvent:
        new = copy.deepcopy(self.config)
        for k, v in changes.items():
            if not hasattr(new, k):
                raise AttributeError(k)
            setattr(new, k, v)
        new.validate()
        before = self._invalidate()
        self.config = new
        desc = ", ".join(f"{k}={v}" for k, v in changes.items())
        return self._record("reconfigure links", desc, before)

    def fail_satellite(self, i: int) -> SimulationEvent:
        self._check_sat(i)
        if i in self.failed:
            raise ValueError(f"{self.labels[i]} is already disabled")
        before = self._invalidate()
        self.failed.add(i)
        return self._record("disable satellite", self.labels[i], before)

    def restore_satellite(self, i: int) -> SimulationEvent:
        self._check_sat(i)
        if i not in self.failed:
            raise ValueError(f"{self.labels[i]} is not disabled")
        before = self._invalidate()
        self.failed.discard(i)
        return self._record("restore satellite", self.labels[i], before)

    def remove_link(self, i: int, j: int) -> SimulationEvent:
        self._check_sat(i)
        self._check_sat(j)
        pair = (min(i, j), max(i, j))
        if pair in self.disabled_links:
            raise ValueError("link already disabled")
        before = self._invalidate()
        self.disabled_links.add(pair)
        return self._record("disable link", f"{self.labels[pair[0]]} ↔ {self.labels[pair[1]]}", before)

    def restore_link(self, i: int, j: int) -> SimulationEvent:
        pair = (min(i, j), max(i, j))
        if pair not in self.disabled_links:
            raise ValueError("link is not disabled")
        before = self._invalidate()
        self.disabled_links.discard(pair)
        return self._record("restore link", f"{self.labels[pair[0]]} ↔ {self.labels[pair[1]]}", before)

    def regenerate(self) -> SimulationEvent:
        """Rebuild the graph from the current state (clears all caches)."""
        before = self._invalidate()
        return self._record("regenerate graph", "full rebuild from current positions", before)

    def reset_failures(self) -> SimulationEvent:
        before = self._invalidate()
        n_s, n_l = len(self.failed), len(self.disabled_links)
        self.failed.clear()
        self.disabled_links.clear()
        return self._record("restore all", f"{n_s} satellites, {n_l} links re-enabled", before)

    def history_table(self):
        import pandas as pd

        rows = []
        for ev in self.history:
            m = ev.metrics
            rows.append(
                {
                    "step": ev.step,
                    "time_min": ev.time_s / 60.0,
                    "operation": ev.operation,
                    "detail": ev.detail,
                    "active": m.active_satellites,
                    "links": m.links,
                    "+links": ev.links_added,
                    "-links": ev.links_removed,
                    "components": m.components,
                    "largest_comp": m.largest_component,
                    "msf_weight": m.msf_weight,
                    "reachable_pairs_%": 100 * m.reachable_pair_fraction,
                    "avg_path_cost": m.average_path_cost,
                }
            )
        return pd.DataFrame(rows)

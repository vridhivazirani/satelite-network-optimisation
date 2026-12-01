"""Unit tests for graph construction, orbital data validation, dynamics, and scale."""

from __future__ import annotations

import io
import math
import time

import numpy as np
import pytest

from algorithms.connectivity import articulation_points_and_bridges
from algorithms.dijkstra import dijkstra
from algorithms.floyd_warshall import floyd_warshall_numpy
from algorithms.kruskal import kruskal_mst
from algorithms.prim import prim_mst
from algorithms.results import INF
from core.constants import EARTH_RADIUS_KM, SPEED_OF_LIGHT_KM_S
from core.graph import Graph
from simulation.failure_simulator import resilience_curve
from simulation.graph_builder import LinkConfig, build_graph
from simulation.network_dynamics import NetworkSimulation
from simulation.orbital_propagation import TLEConstellation, fetch_tle_group, parse_tle_text, validate_tle_lines
from simulation.satellite_generator import (
    PRESET_SIZES,
    ConstellationConfig,
    generate_constellation,
    load_constellation_csv,
)


def test_graph_validation_errors():
    with pytest.raises(ValueError):
        Graph(-1)
    g = Graph(3)
    with pytest.raises(ValueError):
        g.add_edge(1, 1, 1.0)  # self loop
    with pytest.raises(ValueError):
        g.add_edge(0, 1, -0.5)  # negative weight
    with pytest.raises(ValueError):
        g.add_edge(0, 1, float("nan"))
    with pytest.raises(IndexError):
        g.add_edge(0, 5, 1.0)


def test_weight_models_and_line_of_sight_blocking():
    # Two satellites on opposite sides of Earth (blocked by Earth) and one nearby
    r = EARTH_RADIUS_KM + 550.0
    pos = np.array(
        [
            [r, 0.0, 0.0],
            [-r, 0.0, 0.0],  # antipodal -> chord passes through Earth's centre
            [r * math.cos(0.2), r * math.sin(0.2), 0.0],
        ]
    )
    labels = ["S0", "S1", "S2"]
    snap_los = build_graph(pos, labels, LinkConfig(max_range_km=20000.0, require_line_of_sight=True))
    assert not snap_los.graph.has_edge(0, 1)
    assert snap_los.excluded_by_los >= 1
    assert snap_los.graph.has_edge(0, 2)

    d02 = float(np.linalg.norm(pos[0] - pos[2]))
    snap_delay = build_graph(pos, labels, LinkConfig(max_range_km=5000.0, weight_model="delay"))
    assert math.isclose(snap_delay.graph.weight(0, 2), d02 / SPEED_OF_LIGHT_KM_S * 1000.0, rel_tol=1e-9)

    snap_cost = build_graph(pos, labels, LinkConfig(max_range_km=5000.0, weight_model="cost", cost_alpha=0.6))
    assert snap_cost.graph.weight(0, 2) > 0.0


def test_invalid_orbital_records_tle_and_csv():
    # Bad checksum, mismatched catalogue numbers, short lines, garbage lines
    bad_tle = "\n".join(
        [
            "BAD CHECKSUM",
            "1 25544U 98067A   26334.10394021  .00004567  00000+0  88986-4 0  9990",
            "2 25544  51.6306 198.9932 0007435  79.6878 280.4949 15.49657432597472",
            "MISMATCHED CATNUM",
            "1 25544U 98067A   26334.10394021  .00004567  00000+0  88986-4 0  9992",
            "2 99999  51.6306 198.9932 0007435  79.6878 280.4949 15.49657432597477",
            "SHORT LINE",
            "1 25544U short",
            "2 25544 short",
        ]
    )
    recs, errs = parse_tle_text(bad_tle)
    assert recs == []
    assert len(errs) == 3

    # Offline fallback works when network is disabled
    text, src = fetch_tle_group("iridium-NEXT", use_network=False)
    valid_recs, _ = parse_tle_text(text)
    assert len(valid_recs) >= 20
    tc = TLEConstellation(valid_recs[:15])
    df = tc.state_table(0.0)
    assert len(df) == 15 and df["altitude_km"].notna().all()

    # Invalid CSV (missing columns and out-of-range altitude)
    with pytest.raises(ValueError):
        load_constellation_csv(io.StringIO("sat_id,name\nS0,Sat0\n"))
    bad_alt = "sat_id,name,altitude_km,inclination_deg,raan_deg,arg_latitude0_deg\nS0,Sat0,-50,53,0,0\n"
    with pytest.raises(ValueError):
        load_constellation_csv(io.StringIO(bad_alt))


def test_satellite_failures_and_dynamic_updates():
    model = generate_constellation(ConstellationConfig(num_satellites=25, altitude_km=550.0, seed=7))
    sim = NetworkSimulation(model, LinkConfig(max_range_km=4500.0))
    m0 = sim.metrics()
    assert m0.active_satellites == 25

    # Disable a satellite: active vertex count drops by 1 and Prim/Kruskal still match
    sim.fail_satellite(4)
    snap1 = sim.snapshot()
    assert snap1.graph.n == 24
    assert 4 not in snap1.sat_to_vertex
    p1, k1 = prim_mst(snap1.graph), kruskal_mst(snap1.graph)
    assert math.isclose(p1.total_weight, k1.total_weight)
    fw1 = floyd_warshall_numpy(snap1.graph)
    d1 = dijkstra(snap1.graph, 0)
    for t in range(snap1.graph.n):
        assert (d1.dist[t] == INF and fw1.dist[0][t] == INF) or math.isclose(d1.dist[t], fw1.dist[0][t])

    # Disable and restore a link
    edges = sorted(snap1.global_edges())
    assert edges
    u_sat, v_sat = edges[0]
    sim.remove_link(u_sat, v_sat)
    assert (u_sat, v_sat) not in sim.snapshot().global_edges()
    sim.restore_link(u_sat, v_sat)
    assert (u_sat, v_sat) in sim.snapshot().global_edges()

    # Restore satellite and advance orbital time
    sim.restore_satellite(4)
    assert sim.snapshot().graph.n == 25
    sim.step(180.0)
    assert len(sim.history) == 6

    # Resilience curve & Tarjan critical elements
    cuts, bridges = articulation_points_and_bridges(sim.snapshot().graph)
    assert isinstance(cuts, set) and isinstance(bridges, list)
    rc = resilience_curve(sim.snapshot().graph, strategy="degree", steps=4, max_fraction=0.4)
    assert list(rc["removed"]) == sorted(rc["removed"])


def test_large_graph_performance_500_satellites():
    for n in PRESET_SIZES:
        m = generate_constellation(ConstellationConfig(num_satellites=n))
        assert m.size == n
    model = generate_constellation(ConstellationConfig(num_satellites=500, altitude_km=550.0, seed=42))
    snap = build_graph(
        model.positions_eci(0.0),
        [s.sat_id for s in model.satellites],
        LinkConfig(max_range_km=4500.0, max_links_per_satellite=4),
    )
    g = snap.graph
    assert g.n == 500 and g.m > 0
    t0 = time.perf_counter()
    p = prim_mst(g)
    k = kruskal_mst(g)
    d = dijkstra(g, 0)
    elapsed = time.perf_counter() - t0
    assert math.isclose(p.total_weight, k.total_weight, rel_tol=1e-9, abs_tol=1e-9)
    assert d.dist[0] == 0.0
    assert elapsed < 1.0  # Prim + Kruskal + Dijkstra on V=500 sparse graph runs in well under 1 s

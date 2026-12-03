"""Vercel WSGI entrypoint & JSON API for Dynamic Satellite Communication Network Optimization.

Serves the interactive monochrome web dashboard (templates/index.html + public/*)
and exposes stateless JSON endpoints powered exclusively by the project's
from-scratch graph algorithms (Prim, Kruskal, Dijkstra, Floyd-Warshall, Tarjan)
and orbital geometry / SGP4 simulation engine.

Local Streamlit dashboard remains available via:
    streamlit run streamlit_app.py
"""

from __future__ import annotations

import csv
import json
import math
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from flask import Flask, jsonify, render_template, request

from algorithms.connectivity import articulation_points_and_bridges
from algorithms.dijkstra import dijkstra
from algorithms.floyd_warshall import floyd_warshall, floyd_warshall_numpy
from algorithms.kruskal import kruskal_mst
from algorithms.prim import prim_mst
from algorithms.results import INF
from core.constants import EARTH_RADIUS_KM
from core.graph import Graph
from simulation.failure_simulator import resilience_curve_rows
from simulation.graph_builder import WEIGHT_MODELS, GraphSnapshot, LinkConfig, build_graph
from simulation.metrics import compute_metrics
from simulation.orbital_propagation import (
    CELESTRAK_GROUPS,
    TLEConstellation,
    fetch_tle_group,
    parse_tle_text,
)
from simulation.satellite_generator import (
    ConstellationConfig,
    ConstellationModel,
    PRESET_SIZES,
    generate_constellation,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
DOCS_DIR = os.path.join(BASE_DIR, "docs")

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "public"),
    static_url_path="",
)

# Simple in-memory cache for parsed bundled TLE datasets across warm invocations
_TLE_CACHE: Dict[Tuple[str, bool], Tuple[list, str]] = {}


def _clean_float(val: Any) -> Any:
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (float, np.floating)):
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, dict):
        return {k: _clean_float(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_clean_float(v) for v in val]
    return val


def _build_scenario(payload: Dict[str, Any]) -> Tuple[ConstellationModel, GraphSnapshot, Dict[str, Any]]:
    """Construct constellation + immutable GraphSnapshot from request parameters."""
    mode = str(payload.get("mode", "simulated")).lower()
    time_s = float(payload.get("time_s", 0.0))

    max_range_km = max(100.0, min(60000.0, float(payload.get("max_range_km", 5000.0))))
    weight_model = str(payload.get("weight_model", "distance"))
    if weight_model not in WEIGHT_MODELS:
        weight_model = "distance"
    require_los = bool(payload.get("require_line_of_sight", True))
    max_links = max(0, min(20, int(payload.get("max_links_per_satellite", 0))))
    cost_alpha = max(0.0, min(1.0, float(payload.get("cost_alpha", 0.5))))

    link_cfg = LinkConfig(
        max_range_km=max_range_km,
        weight_model=weight_model,
        require_line_of_sight=require_los,
        max_links_per_satellite=max_links,
        cost_alpha=cost_alpha,
    )

    provenance = "Synthetic circular-Keplerian Walker/random model"
    tle_warning: Optional[str] = None

    if mode == "tle":
        group = str(payload.get("tle_group", "iridium-NEXT"))
        if group not in CELESTRAK_GROUPS:
            group = "iridium-NEXT"
        use_network = bool(payload.get("tle_use_network", False))
        tle_max = max(5, min(250, int(payload.get("tle_max_sats", 100))))

        cache_key = (group, use_network)
        if cache_key in _TLE_CACHE and not use_network:
            records, provenance = _TLE_CACHE[cache_key]
        else:
            text, provenance = fetch_tle_group(group, timeout_s=6.0, use_network=use_network)
            records, _errors = parse_tle_text(text)
            if not use_network:
                _TLE_CACHE[cache_key] = (records, provenance)

        subset = records[:tle_max]
        # Anchor epoch to the latest TLE epoch in the subset so bundled offline
        # snapshots always propagate accurately without multi-month SGP4 drift.
        if subset:
            base_time = max(r.epoch for r in subset)
        else:
            base_time = datetime.now(timezone.utc)
        model: ConstellationModel = TLEConstellation(
            subset,
            base_time=base_time,
            label=f"{CELESTRAK_GROUPS.get(group, group)} ({len(subset)} sats)",
        )
        tle_warning = (
            "TLE records specify orbital trajectories only — they contain no inter-satellite link "
            "hardware, pointing, or routing policy data. Edges below represent a geometric visibility "
            "what-if model, not actual operational links."
        )
    else:
        num_sats = max(5, min(500, int(payload.get("num_satellites", 50))))
        layout = str(payload.get("layout", "walker_delta"))
        if layout not in ("walker_delta", "walker_star", "random"):
            layout = "walker_delta"
        altitude_km = max(200.0, min(36000.0, float(payload.get("altitude_km", 550.0))))
        inclination_deg = max(0.0, min(180.0, float(payload.get("inclination_deg", 53.0))))
        seed = int(payload.get("seed", 42))
        cfg = ConstellationConfig(
            num_satellites=num_sats,
            altitude_km=altitude_km,
            inclination_deg=inclination_deg,
            layout=layout,
            seed=seed,
        )
        model = generate_constellation(cfg)

    n_all = model.size
    failed_raw = payload.get("failed", []) or []
    failed: Set[int] = {int(i) for i in failed_raw if 0 <= int(i) < n_all}
    active_mask = np.ones(n_all, dtype=bool)
    if failed:
        active_mask[list(failed)] = False

    disabled_raw = payload.get("disabled_links", []) or []
    disabled_links: Set[Tuple[int, int]] = set()
    for pair in disabled_raw:
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            a, b = int(pair[0]), int(pair[1])
            if 0 <= a < n_all and 0 <= b < n_all and a != b:
                disabled_links.add((min(a, b), max(a, b)))

    labels = [s.sat_id for s in model.satellites]
    health = np.array([s.health for s in model.satellites], dtype=float)
    pos = model.positions_eci(time_s)

    snap = build_graph(
        pos,
        labels,
        link_cfg,
        active_mask=active_mask,
        health=health,
        disabled_links=disabled_links,
        time_s=time_s,
    )

    meta = {
        "mode": mode,
        "label": model.label,
        "epoch": model.epoch_description(time_s),
        "provenance": provenance,
        "tle_warning": tle_warning,
        "time_s": time_s,
        "weight_model": weight_model,
        "weight_model_label": WEIGHT_MODELS[weight_model][0],
        "unit": snap.unit,
        "earth_radius_km": EARTH_RADIUS_KM,
        "failed": sorted(failed),
        "disabled_links": [list(p) for p in sorted(disabled_links)],
    }
    return model, snap, meta


def _mst_route_stretch(snap: GraphSnapshot, mst_edges: List[Tuple[int, int, float]], max_sources: int = 40) -> Dict[str, Any]:
    """Compare shortest-path cost on the MST backbone vs. the full communication graph."""
    g = snap.graph
    n = g.n
    if n < 2 or not mst_edges:
        return {"mean_stretch": None, "max_stretch": None, "sampled_pairs": 0}

    tree = Graph(n, g.labels)
    for u, v, w in mst_edges:
        tree.add_edge(u, v, w)

    if n <= max_sources:
        sources = list(range(n))
    else:
        rng = np.random.default_rng(0)
        sources = sorted(rng.choice(n, size=max_sources, replace=False).tolist())

    ratios: List[float] = []
    for s in sources:
        d_full = dijkstra(g, s).dist
        d_tree = dijkstra(tree, s).dist
        for t in range(n):
            if t != s and d_full[t] != INF and d_full[t] > 0 and d_tree[t] != INF:
                ratios.append(d_tree[t] / d_full[t])

    if not ratios:
        return {"mean_stretch": None, "max_stretch": None, "sampled_pairs": 0}
    return {
        "mean_stretch": float(np.mean(ratios)),
        "max_stretch": float(np.max(ratios)),
        "median_stretch": float(np.median(ratios)),
        "sampled_pairs": len(ratios),
    }


# --------------------------------------------------------------------- Routes
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/health")
def api_health():
    return jsonify(
        {
            "status": "ok",
            "preset_sizes": list(PRESET_SIZES),
            "weight_models": WEIGHT_MODELS,
            "tle_groups": CELESTRAK_GROUPS,
        }
    )


@app.route("/api/network", methods=["POST"])
def api_network():
    try:
        payload = request.get_json(silent=True) or {}
        model, snap, meta = _build_scenario(payload)
        g = snap.graph

        # Metrics (sampled Dijkstra on large constellations to stay snappy)
        metrics_sources = 80 if g.n > 80 else g.n
        metrics = compute_metrics(snap, max_sources=max(1, metrics_sources))

        # Run BOTH from-scratch MST algorithms on the exact same snapshot
        t0 = time.perf_counter()
        prim_res = prim_mst(g)
        prim_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        kruskal_res = kruskal_mst(g)
        kruskal_ms = (time.perf_counter() - t0) * 1000.0

        # Tarjan articulation points & bridges
        art_v, bridges_v = articulation_points_and_bridges(g)
        art_sats = sorted(snap.vertex_to_sat[v] for v in art_v)
        bridge_sats = sorted([list(snap.sat_pair(u, v)) for u, v in bridges_v])

        # MST edges mapped to global satellite indices
        prim_edges_global = [
            [snap.vertex_to_sat[u], snap.vertex_to_sat[v], float(w)]
            for u, v, w in prim_res.edges
        ]
        kruskal_edges_global = [
            [snap.vertex_to_sat[u], snap.vertex_to_sat[v], float(w)]
            for u, v, w in kruskal_res.edges
        ]

        prim_set = {snap.sat_pair(u, v) for u, v, _ in prim_res.edges}
        kruskal_set = {snap.sat_pair(u, v) for u, v, _ in kruskal_res.edges}
        only_prim = [list(e) for e in sorted(prim_set - kruskal_set)]
        only_kruskal = [list(e) for e in sorted(kruskal_set - prim_set)]

        # Route stretch on MST vs full graph
        stretch = _mst_route_stretch(snap, kruskal_res.edges, max_sources=35)

        # Per-satellite telemetry rows + active status + degree
        sat_rows = model.state_rows(snap.time_s)
        art_set = set(art_sats)
        for row in sat_rows:
            s_idx = row["index"]
            active = bool(snap.active_mask[s_idx])
            v_idx = snap.sat_to_vertex.get(s_idx)
            row["active"] = active
            row["degree"] = g.degree(v_idx) if v_idx is not None else 0
            row["is_articulation"] = s_idx in art_set

        # Compact edge payload (cap non-MST edges at 3500 so dense V=500 renders smoothly)
        MAX_RENDER_EDGES = 3500
        mst_union = prim_set | kruskal_set
        edge_items = list(snap.links.items())
        edges_truncated = False
        if len(edge_items) > MAX_RENDER_EDGES:
            edges_truncated = True
            mst_items = [it for it in edge_items if snap.sat_pair(*it[0]) in mst_union]
            other_items = [it for it in edge_items if snap.sat_pair(*it[0]) not in mst_union]
            other_items.sort(key=lambda it: it[1].distance_km)
            keep_other = max(0, MAX_RENDER_EDGES - len(mst_items))
            edge_items = mst_items + other_items[:keep_other]

        # Each edge: [u_sat, v_sat, distance_km, delay_ms, reliability, weight]
        edges_compact = [
            [
                snap.vertex_to_sat[u],
                snap.vertex_to_sat[v],
                round(attr.distance_km, 2),
                round(attr.delay_ms, 3),
                round(attr.reliability, 4),
                round(attr.weight, 4),
            ]
            for (u, v), attr in edge_items
        ]

        degrees = [g.degree(v) for v in range(g.n)]

        resp = {
            "meta": meta,
            "metrics": metrics.to_dict(),
            "exclusions": {
                "range": snap.excluded_by_range,
                "los": snap.excluded_by_los,
                "terminals": snap.excluded_by_terminals,
                "manual": snap.excluded_manually,
            },
            "satellites": sat_rows,
            "edges": edges_compact,
            "total_edges": g.m,
            "edges_truncated": edges_truncated,
            "degrees": degrees,
            "mst": {
                "prim": {
                    "algorithm": prim_res.algorithm,
                    "total_weight": prim_res.total_weight,
                    "num_edges": prim_res.num_edges,
                    "num_components": prim_res.num_components,
                    "is_spanning_tree": prim_res.is_spanning_tree,
                    "runtime_ms": round(prim_ms, 4),
                    "operations": prim_res.operations,
                    "edges": prim_edges_global,
                },
                "kruskal": {
                    "algorithm": kruskal_res.algorithm,
                    "total_weight": kruskal_res.total_weight,
                    "num_edges": kruskal_res.num_edges,
                    "num_components": kruskal_res.num_components,
                    "is_spanning_tree": kruskal_res.is_spanning_tree,
                    "runtime_ms": round(kruskal_ms, 4),
                    "operations": kruskal_res.operations,
                    "edges": kruskal_edges_global,
                },
                "weight_diff": abs(prim_res.total_weight - kruskal_res.total_weight),
                "identical_edge_set": prim_set == kruskal_set,
                "only_prim": only_prim,
                "only_kruskal": only_kruskal,
                "stretch": stretch,
            },
            "critical": {
                "articulation_points": art_sats,
                "bridges": bridge_sats,
            },
        }
        return jsonify(_clean_float(resp))
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/shortest-path", methods=["POST"])
def api_shortest_path():
    try:
        payload = request.get_json(silent=True) or {}
        model, snap, meta = _build_scenario(payload)
        g = snap.graph

        src_sat = int(payload.get("source_sat", 0))
        dst_sat = int(payload.get("target_sat", min(1, max(0, model.size - 1))))
        algo = str(payload.get("algorithm", "dijkstra")).lower()

        if src_sat not in snap.sat_to_vertex or dst_sat not in snap.sat_to_vertex:
            return jsonify({"error": "Selected source or destination satellite is currently disabled or invalid."}), 400

        s_v = snap.sat_to_vertex[src_sat]
        t_v = snap.sat_to_vertex[dst_sat]

        note: Optional[str] = None
        if algo == "floyd_warshall" and g.n > 150:
            algo = "floyd_warshall_numpy"
            note = (
                f"Pure-Python Floyd-Warshall is Θ(V³) (~{g.n**3:,} iterations); automatically "
                f"dispatched to the vectorised NumPy Floyd-Warshall implementation for V = {g.n}."
            )

        t0 = time.perf_counter()
        if algo == "floyd_warshall":
            apsp = floyd_warshall(g)
            runtime_ms = (time.perf_counter() - t0) * 1000.0
            dist_val = apsp.dist[s_v][t_v]
            path_v = apsp.path(s_v, t_v)
            ops = apsp.operations
            algo_name = apsp.algorithm
            num_reachable = sum(1 for j in range(g.n) if apsp.dist[s_v][j] != INF)
        elif algo == "floyd_warshall_numpy":
            apsp = floyd_warshall_numpy(g)
            runtime_ms = (time.perf_counter() - t0) * 1000.0
            dist_val = apsp.dist[s_v][t_v]
            path_v = apsp.path(s_v, t_v)
            ops = apsp.operations
            algo_name = apsp.algorithm
            num_reachable = sum(1 for j in range(g.n) if apsp.dist[s_v][j] != INF)
        else:
            sp = dijkstra(g, s_v)
            runtime_ms = (time.perf_counter() - t0) * 1000.0
            dist_val = sp.dist[t_v]
            path_v = sp.path_to(t_v)
            ops = sp.operations
            algo_name = sp.algorithm
            num_reachable = sp.num_reachable()

        # Cross-check against Dijkstra (or Floyd-Warshall when small)
        cross_check_diff: Optional[float] = None
        cross_check_algo: Optional[str] = None
        if algo != "dijkstra":
            ref = dijkstra(g, s_v).dist[t_v]
            cross_check_algo = "Dijkstra"
            if ref == INF and dist_val == INF:
                cross_check_diff = 0.0
            elif ref != INF and dist_val != INF:
                cross_check_diff = abs(ref - dist_val)
        elif g.n <= 100:
            ref = floyd_warshall_numpy(g).dist[s_v][t_v]
            cross_check_algo = "Floyd-Warshall (NumPy)"
            if ref == INF and dist_val == INF:
                cross_check_diff = 0.0
            elif ref != INF and dist_val != INF:
                cross_check_diff = abs(ref - dist_val)

        if path_v is None or dist_val == INF:
            return jsonify(
                _clean_float(
                    {
                        "reachable": False,
                        "algorithm": algo_name,
                        "runtime_ms": round(runtime_ms, 4),
                        "operations": ops,
                        "num_reachable": num_reachable,
                        "active_satellites": g.n,
                        "unit": snap.unit,
                        "note": note,
                        "cross_check_algo": cross_check_algo,
                        "cross_check_diff": cross_check_diff,
                    }
                )
            )

        path_sats = [snap.vertex_to_sat[v] for v in path_v]
        path_labels = [model.satellites[s].sat_id for s in path_sats]

        hops: List[Dict[str, Any]] = []
        total_dist = 0.0
        total_delay = 0.0
        total_rel = 1.0
        total_weight = 0.0
        for idx in range(len(path_v) - 1):
            u, v = path_v[idx], path_v[idx + 1]
            attr = snap.link(u, v)
            total_dist += attr.distance_km
            total_delay += attr.delay_ms
            total_rel *= attr.reliability
            total_weight += attr.weight
            hops.append(
                {
                    "hop": idx + 1,
                    "from_sat": snap.vertex_to_sat[u],
                    "to_sat": snap.vertex_to_sat[v],
                    "from_id": model.satellites[snap.vertex_to_sat[u]].sat_id,
                    "to_id": model.satellites[snap.vertex_to_sat[v]].sat_id,
                    "distance_km": round(attr.distance_km, 2),
                    "delay_ms": round(attr.delay_ms, 3),
                    "reliability": round(attr.reliability, 4),
                    "weight": round(attr.weight, 4),
                }
            )

        return jsonify(
            _clean_float(
                {
                    "reachable": True,
                    "algorithm": algo_name,
                    "runtime_ms": round(runtime_ms, 4),
                    "operations": ops,
                    "num_reachable": num_reachable,
                    "active_satellites": g.n,
                    "path_sats": path_sats,
                    "path_labels": path_labels,
                    "hop_count": len(hops),
                    "total_cost": dist_val,
                    "unit": snap.unit,
                    "hops": hops,
                    "totals": {
                        "distance_km": round(total_dist, 2),
                        "delay_ms": round(total_delay, 3),
                        "reliability": round(total_rel, 4),
                        "weight": round(total_weight, 4),
                    },
                    "note": note,
                    "cross_check_algo": cross_check_algo,
                    "cross_check_diff": cross_check_diff,
                }
            )
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/resilience", methods=["POST"])
def api_resilience():
    try:
        payload = request.get_json(silent=True) or {}
        _model, snap, _meta = _build_scenario(payload)
        g = snap.graph

        if g.n < 3:
            return jsonify({"error": "Need at least 3 active satellites to compute resilience curves."}), 400

        strategies = payload.get("strategies", ["random", "degree", "cut"])
        allowed = {"random", "degree", "cut"}
        strategies = [s for s in strategies if s in allowed] or ["random", "degree", "cut"]

        steps = max(4, min(20, int(payload.get("steps", 12))))
        max_fraction = max(0.1, min(0.8, float(payload.get("max_fraction", 0.5))))
        seed = int(payload.get("seed", 0))

        # Keep serverless response snappy for very large constellations
        note = None
        if g.n > 150 and "cut" in strategies:
            strategies = [s for s in strategies if s != "cut"]
            note = f"Adaptive Tarjan cut-vertex removal skipped for V = {g.n} (> 150) to stay within serverless timeout; showing random and degree-targeted attacks."

        curves: Dict[str, List[Dict[str, Any]]] = {}
        t0 = time.perf_counter()
        for strat in strategies:
            curves[strat] = resilience_curve_rows(g, strategy=strat, steps=steps, max_fraction=max_fraction, seed=seed)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return jsonify(_clean_float({"curves": curves, "elapsed_ms": round(elapsed_ms, 2), "note": note}))
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


def _read_csv_dicts(path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(path):
        return []
    rows: List[Dict[str, Any]] = []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            parsed: Dict[str, Any] = {}
            for k, v in row.items():
                if v in ("True", "true"):
                    parsed[k] = True
                elif v in ("False", "false"):
                    parsed[k] = False
                else:
                    try:
                        parsed[k] = int(v)
                    except ValueError:
                        try:
                            parsed[k] = float(v)
                        except ValueError:
                            parsed[k] = v
            rows.append(parsed)
    return rows


@app.route("/api/benchmarks")
def api_benchmarks():
    summary = _read_csv_dicts(os.path.join(RESULTS_DIR, "benchmark_summary.csv"))
    fits = _read_csv_dicts(os.path.join(RESULTS_DIR, "complexity_fit.csv"))
    checks = _read_csv_dicts(os.path.join(RESULTS_DIR, "correctness_checks.csv"))
    env_path = os.path.join(RESULTS_DIR, "environment.json")
    environment = {}
    if os.path.exists(env_path):
        with open(env_path, encoding="utf-8") as fh:
            environment = json.load(fh)
    return jsonify(
        _clean_float(
            {
                "summary": summary,
                "fits": fits,
                "checks": checks,
                "environment": environment,
            }
        )
    )


@app.route("/api/docs")
def api_docs():
    files = {
        "algorithm_analysis": "algorithm_analysis.md",
        "methodology": "methodology.md",
        "limitations": "limitations.md",
    }
    docs: Dict[str, str] = {}
    for key, fname in files.items():
        path = os.path.join(DOCS_DIR, fname)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                docs[key] = fh.read()
        else:
            docs[key] = f"Documentation file `{fname}` not found."
    return jsonify(docs)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    app.run(host="0.0.0.0", port=port, debug=True)

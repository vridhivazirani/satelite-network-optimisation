"""Dynamic Satellite Communication Network Optimization — Streamlit interface.

Run with:  streamlit run app.py

Every MST / shortest-path result shown here is computed by the project's own
implementations in ``algorithms/``. NetworkX is used only for one optional
force-directed drawing layout.
"""

from __future__ import annotations

import io
import json
import math
import os
import statistics
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from algorithms.connectivity import articulation_points_and_bridges
from algorithms.dijkstra import dijkstra
from algorithms.floyd_warshall import floyd_warshall, floyd_warshall_numpy
from algorithms.kruskal import kruskal_mst
from algorithms.prim import prim_mst
from algorithms.results import INF
from core.constants import DEFAULT_ATMOSPHERE_MARGIN_KM, EARTH_RADIUS_KM
from core.graph import Graph
from simulation.failure_simulator import resilience_curve
from simulation.graph_builder import WEIGHT_MODELS, LinkConfig
from simulation.network_dynamics import NetworkSimulation
from simulation.orbital_propagation import CELESTRAK_GROUPS, TLEConstellation, fetch_tle_group, parse_tle_text
from simulation.satellite_generator import PRESET_SIZES, ConstellationConfig, generate_constellation, load_constellation_csv
from visualization import theme, ui
from visualization.benchmark_visualizer import (
    MST_ALGOS,
    SP_ALGOS,
    memory_figure,
    mst_weight_comparison,
    normalised_ratio,
    theory_overlay,
    time_vs_size,
)
from visualization.network_visualizer import route_breakdown_figure, topology_figure
from visualization.orbital_visualizer import globe_figure, ground_map_figure

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(ROOT, "results")
DOCS_DIR = os.path.join(ROOT, "docs")

st.set_page_config(page_title="Satellite Network Optimization", page_icon="🛰️", layout="wide", initial_sidebar_state="expanded")
st.markdown(ui.CSS, unsafe_allow_html=True)

SECTIONS = [
    "Dashboard",
    "Network Explorer",
    "MST Comparison",
    "Shortest Path Explorer",
    "Dynamic Simulation",
    "Algorithm Benchmarking",
    "Theory & Documentation",
]


# =============================================================================
# Data loading (cached)
# =============================================================================
@st.cache_data(ttl=3600, show_spinner=False)
def load_tle_group(group: str, use_network: bool):
    text, provenance = fetch_tle_group(group, use_network=use_network)
    return text, provenance


def max_los_range_km(alt_km: float, margin_km: float = DEFAULT_ATMOSPHERE_MARGIN_KM) -> float:
    r, m = EARTH_RADIUS_KM + alt_km, EARTH_RADIUS_KM + margin_km
    return 2 * math.sqrt(max(r * r - m * m, 0.0))


# =============================================================================
# Sidebar: scenario definition
# =============================================================================
def sidebar():
    sb = st.sidebar
    sb.markdown('<div class="section-title" style="margin-top:0">Navigation</div>', unsafe_allow_html=True)
    page = sb.radio("Section", SECTIONS, label_visibility="collapsed", key="page")

    sb.markdown(ui.section("Scenario"), unsafe_allow_html=True)
    mode = sb.radio("Data mode", ["Simulated constellation", "Real orbital data (TLE)"], key="mode")
    spec = {"mode": mode}
    if mode == "Simulated constellation":
        source = sb.radio("Source", ["Generator", "Upload CSV"], horizontal=True, key="sim_source")
        spec["sim_source"] = source
        if source == "Generator":
            spec["n"] = sb.select_slider("Satellites", options=list(PRESET_SIZES), value=100, key="n")
            spec["layout"] = sb.selectbox("Layout", ["walker_delta", "walker_star", "random"], key="layout",
                                          format_func=lambda s: {"walker_delta": "Walker-delta", "walker_star": "Walker-star (polar)", "random": "Random orbits"}[s])
            c1, c2 = sb.columns(2)
            spec["alt"] = c1.number_input("Altitude (km)", 300.0, 36000.0, 550.0, 10.0, key="alt")
            spec["inc"] = c2.number_input("Inclination (°)", 0.0, 180.0, 53.0 if spec["layout"] != "walker_star" else 87.0, 0.5, key="inc")
            c3, c4 = sb.columns(2)
            spec["planes"] = c3.number_input("Planes (0 = auto)", 0, 100, 0, 1, key="planes")
            spec["seed"] = c4.number_input("Seed", 0, 10_000, 42, 1, key="seed")
            spec["jitter"] = sb.slider("Altitude spread ± (km)", 0.0, 200.0, 0.0, 5.0, key="jitter")
        else:
            spec["csv"] = sb.file_uploader("Constellation CSV", type=["csv"], key="csv",
                                           help="Columns: sat_id,name,altitude_km,inclination_deg,raan_deg,arg_latitude0_deg[,plane,health]. See data/sample_satellites.csv")
    else:
        spec["group"] = sb.selectbox("CelesTrak group", list(CELESTRAK_GROUPS), format_func=lambda g: CELESTRAK_GROUPS[g], key="group")
        spec["live"] = sb.toggle("Download live from CelesTrak", value=True, key="live",
                                 help="Falls back to cached / bundled snapshots in data/ when offline.")
        spec["tle_upload"] = sb.file_uploader("…or upload a TLE file", type=["txt", "tle"], key="tle_upload")
        spec["max_sats"] = sb.number_input("Max satellites (first N valid records)", 2, 500, 120, 1, key="max_sats")

    sb.markdown(ui.section("Link model"), unsafe_allow_html=True)
    spec["range"] = sb.number_input("Communication range (km)", 100.0, 100_000.0, 4000.0, 100.0, key="range")
    if mode == "Simulated constellation" and spec.get("sim_source") == "Generator":
        sb.caption(f"Max line-of-sight distance at {spec['alt']:.0f} km: {max_los_range_km(spec['alt']):,.0f} km")
    spec["weight"] = sb.selectbox("Edge weight model", list(WEIGHT_MODELS), format_func=lambda w: f"{WEIGHT_MODELS[w][0]} [{WEIGHT_MODELS[w][1]}]", key="weight")
    spec["los"] = sb.toggle("Require line of sight (Earth + 80 km)", value=True, key="los")
    spec["kmax"] = sb.number_input("Max links per satellite (0 = unlimited)", 0, 50, 0, 1, key="kmax")
    if spec["weight"] == "cost":
        spec["alpha"] = sb.slider("α — weight of distance term", 0.0, 1.0, 0.5, 0.05, key="alpha")
        spec["beta"] = sb.slider("β — reliability decay with distance", 0.0, 0.95, 0.3, 0.05, key="beta")
    build = sb.button("Build network", type="primary", use_container_width=True)
    return page, spec, build


def build_simulation(spec) -> NetworkSimulation:
    cfg = LinkConfig(
        max_range_km=float(spec["range"]),
        weight_model=spec["weight"],
        require_line_of_sight=bool(spec["los"]),
        max_links_per_satellite=int(spec["kmax"]),
        cost_alpha=float(spec.get("alpha", 0.5)),
        reliability_decay=float(spec.get("beta", 0.3)),
    )
    provenance = ""
    errors: list = []
    if spec["mode"] == "Simulated constellation":
        if spec.get("sim_source") == "Upload CSV":
            if spec.get("csv") is None:
                raise ValueError("Upload a constellation CSV first.")
            model = load_constellation_csv(spec["csv"])
            provenance = f"uploaded CSV ({spec['csv'].name})"
        else:
            model = generate_constellation(ConstellationConfig(
                num_satellites=int(spec["n"]), altitude_km=float(spec["alt"]), inclination_deg=float(spec["inc"]),
                layout=spec["layout"], num_planes=int(spec["planes"]), seed=int(spec["seed"]), altitude_jitter_km=float(spec["jitter"]),
            ))
            provenance = "synthetic Walker / random generator"
    else:
        if spec.get("tle_upload") is not None:
            text = spec["tle_upload"].getvalue().decode("utf-8", errors="replace")
            provenance = f"uploaded TLE file ({spec['tle_upload'].name})"
        else:
            text, provenance = load_tle_group(spec["group"], bool(spec["live"]))
        records, errors = parse_tle_text(text)
        if len(records) < 2:
            raise ValueError(f"Fewer than two valid TLE records ({len(errors)} invalid).")
        records = records[: int(spec["max_sats"])]
        model = TLEConstellation(records, base_time=datetime.now(timezone.utc), label=f"{len(records)} satellites from {provenance}")
    sim = NetworkSimulation(model, cfg)
    st.session_state.provenance = provenance
    st.session_state.tle_errors = errors
    return sim


# =============================================================================
# Helpers bound to the current snapshot
# =============================================================================
def cached(name: str, fn):
    """Memoise a computation for the *current* snapshot object only."""
    snap = st.session_state.sim.snapshot()
    store = st.session_state.setdefault("snap_cache", {})
    hit = store.get(name)
    if hit is not None and hit[0] is snap:
        return hit[1]
    value = fn(snap)
    store[name] = (snap, value)
    return value


def timed(fn, repeats: int = 5):
    times = []
    out = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    return out, statistics.median(times), times


def sat_label(sim: NetworkSimulation, i: int) -> str:
    s = sim.model.satellites[i]
    return f"{s.sat_id} · {s.name}" if s.name != s.sat_id else s.sat_id


def state_table(sim: NetworkSimulation) -> pd.DataFrame:
    def compute(snap):
        df = sim.model.state_table(sim.time_s)
        deg = {snap.vertex_to_sat[v]: snap.graph.degree(v) for v in range(snap.graph.n)}
        df["status"] = ["disabled" if i in sim.failed else ("no valid position" if not snap.active_mask[i] else "active") for i in df["index"]]
        df["links"] = [deg.get(i, 0) for i in df["index"]]
        return df

    return cached("state_table", compute)


def mst_results():
    def compute(snap):
        g = snap.graph
        reps = 5 if g.m < 20_000 else 3
        prim, tp, _ = timed(lambda: prim_mst(g), reps)
        kru, tk, _ = timed(lambda: kruskal_mst(g), reps)
        return prim, tp, kru, tk

    return cached("mst", compute)


def to_global_edges(snap, edges):
    return [snap.sat_pair(u, v) for u, v, *_ in edges]


def view_figure(kind: str, sim: NetworkSimulation, highlight=None, path=None, source=None, target=None, selected=None, height=600, show_links=True):
    snap = sim.snapshot()
    table = state_table(sim)
    if kind == "3D orbital view":
        return globe_figure(snap, table, sim.model.sidereal_angle(sim.time_s), highlight_edges=highlight, path=path, source=source,
                            target=target, selected=selected, failed=sim.failed, show_links=show_links, height=height,
                            show_labels=len(table) <= 30)
    if kind == "Ground map":
        return ground_map_figure(snap, table, highlight_edges=highlight, path=path, failed=sim.failed, show_links=show_links, height=height)
    layout = "force" if kind == "Topology (force-directed)" else "geographic"
    return topology_figure(snap, table, layout=layout, highlight_edges=highlight, path=path, source=source, target=target,
                           selected=selected, failed=sim.failed, height=height)


VIEWS = ["3D orbital view", "Topology (geographic)", "Topology (force-directed)", "Ground map"]


def flash(msg: str, kind: str = "info"):
    st.session_state.flash = (msg, kind)


def show_flash():
    item = st.session_state.pop("flash", None)
    if item:
        msg, kind = item
        (st.success if kind == "ok" else st.warning if kind == "warn" else st.info)(msg)


def disclaimer():
    st.markdown(ui.note(
        "<b>Modelling scope.</b> Links are <i>geometric what-if links</i> (range + line of sight), not operational "
        "inter-satellite links. Delay weights are the vacuum speed-of-light lower bound d/c; the composite cost is a "
        "dimensionless simulated quantity. TLE data provides orbits only — it says nothing about real link hardware."),
        unsafe_allow_html=True)


# =============================================================================
# Pages
# =============================================================================
def page_dashboard(sim: NetworkSimulation):
    snap = sim.snapshot()
    m = sim.metrics()
    unit = snap.unit
    src, dst = st.session_state.get("src"), st.session_state.get("dst")
    sp_value, sp_sub = ui.fmt(m.average_path_cost), f"mean over reachable pairs ({unit})"
    if src is not None and dst is not None and src in snap.sat_to_vertex and dst in snap.sat_to_vertex and src != dst:
        d = dijkstra(snap.graph, snap.sat_to_vertex[src], snap.sat_to_vertex[dst]).dist[snap.sat_to_vertex[dst]]
        sp_value = ui.fmt(d)
        sp_sub = f"{sim.model.satellites[src].sat_id} → {sim.model.satellites[dst].sat_id} ({unit})"
    conn_cls = "ok" if m.connected else ("warn" if m.largest_component >= 0.8 * max(m.active_satellites, 1) else "bad")
    st.markdown(ui.kpi_strip([
        ("Total satellites", f"{m.total_satellites}", sim.model.label[:38], None),
        ("Active", f"{m.active_satellites}", f"{len(sim.failed)} disabled", None),
        ("Links", f"{m.links:,}", f"density {m.density:.3f} · avg deg {m.average_degree:.1f}", None),
        ("Connectivity", "connected" if m.connected else f"{m.components} components", f"largest {m.largest_component} sats", conn_cls),
        ("Avg link distance", f"{ui.fmt(m.average_link_distance_km)} km", f"≥ {ui.fmt(m.average_link_delay_ms)} ms one-way", None),
        ("MST total weight", ui.fmt(m.msf_weight), f"{m.msf_edges} edges ({unit})", None),
        ("Shortest-path cost", sp_value, sp_sub, None),
    ]), unsafe_allow_html=True)

    left, right = st.columns([3.2, 1.25], gap="medium")
    with left:
        view = st.radio("View", VIEWS, horizontal=True, key="dash_view", label_visibility="collapsed")
        hl = None
        if st.session_state.get("dash_mst", True):
            prim, *_ = mst_results()
            hl = to_global_edges(snap, prim.edges)
        st.plotly_chart(view_figure(view, sim, highlight=hl, source=src, target=dst, height=620), use_container_width=True)
    with right:
        st.toggle("Highlight MST", value=True, key="dash_mst")
        st.markdown(ui.section("Snapshot"), unsafe_allow_html=True)
        cfg = sim.config
        info = pd.DataFrame({
            "parameter": ["epoch", "data source", "weight model", "range", "line of sight", "max links / sat", "pairs reachable", "network diameter", "path stats from"],
            "value": [sim.model.epoch_description(sim.time_s), st.session_state.get("provenance", "—"), WEIGHT_MODELS[cfg.weight_model][0],
                      f"{cfg.max_range_km:,.0f} km", "required" if cfg.require_line_of_sight else "ignored",
                      cfg.max_links_per_satellite or "unlimited", f"{100 * m.reachable_pair_fraction:.1f} %",
                      f"{ui.fmt(m.network_diameter)} {unit}", f"{m.sampled_sources} sources (Dijkstra)"],
        })
        st.dataframe(info, hide_index=True, use_container_width=True)
        st.markdown(ui.section("Link exclusion"), unsafe_allow_html=True)
        st.dataframe(pd.DataFrame({
            "reason": ["out of range", "no line of sight", "terminal limit", "manually disabled"],
            "pairs": [snap.excluded_by_range, snap.excluded_by_los, snap.excluded_by_terminals, snap.excluded_manually],
        }), hide_index=True, use_container_width=True)
        deg = [snap.graph.degree(v) for v in range(snap.graph.n)]
        if deg:
            fig = go.Figure(go.Histogram(x=deg, marker_color=theme.ACCENT, nbinsx=min(30, max(deg) + 1)))
            theme.base_layout(fig, title="Degree distribution", height=210)
            fig.update_layout(margin=dict(l=35, r=10, t=35, b=30))
            st.plotly_chart(fig, use_container_width=True)
    disclaimer()
    errs = st.session_state.get("tle_errors") or []
    if errs:
        with st.expander(f"{len(errs)} TLE records rejected during validation"):
            st.code("\n".join(errs[:200]))
    if isinstance(sim.model, TLEConstellation):
        ages = sim.model.epoch_ages_days(sim.time_s)
        st.caption(f"TLE epoch age: median {np.median(ages):.1f} days, max {np.max(ages):.1f} days. SGP4 accuracy degrades by roughly 1–3 km/day for LEO.")


def page_explorer(sim: NetworkSimulation):
    snap = sim.snapshot()
    table = state_table(sim)
    unit = snap.unit
    c1, c2, c3 = st.columns([1.3, 1.6, 1.1])
    view = c1.selectbox("View", VIEWS, index=1, key="exp_view")
    options = list(range(sim.model.size))
    selected = c2.selectbox("Select satellite", options, format_func=lambda i: sat_label(sim, i), key="exp_sel")
    crit = c3.toggle("Show single points of failure", value=False, key="exp_crit")

    highlight = None
    cut_sats, bridge_pairs = set(), []
    if crit:
        cuts, bridges = cached("critical", lambda s: articulation_points_and_bridges(s.graph))
        cut_sats = {snap.vertex_to_sat[v] for v in cuts}
        bridge_pairs = to_global_edges(snap, bridges)
        highlight = bridge_pairs
    left, right = st.columns([2.6, 1.3], gap="medium")
    with left:
        src, dst = st.session_state.get("src"), st.session_state.get("dst")
        st.plotly_chart(view_figure(view, sim, highlight=highlight, source=src, target=dst, selected=selected, height=620), use_container_width=True)
        if crit:
            st.markdown(ui.note(f"Tarjan low-link DFS: <b>{len(cut_sats)}</b> articulation-point satellites and <b>{len(bridge_pairs)}</b> bridge links "
                                f"(highlighted amber). Losing any one of them disconnects part of the network.", "info"), unsafe_allow_html=True)
    with right:
        row = table.iloc[selected]
        st.markdown(ui.section("Satellite"), unsafe_allow_html=True)
        st.dataframe(pd.DataFrame({
            "field": ["ID", "name", "source", "status", "altitude", "inclination", "latitude", "longitude", "orbital speed", "links", "health factor (sim.)"],
            "value": [row.sat_id, row["name"], row.source, row.status, f"{row.altitude_km:,.1f} km", f"{row.inclination_deg:.2f}°", f"{row.latitude_deg:+.3f}°",
                      f"{row.longitude_deg:+.3f}°", f"{row.velocity_km_s:.3f} km/s", int(row.links), f"{row.health:.3f}"],
        }), hide_index=True, use_container_width=True)
        if selected in snap.sat_to_vertex:
            v = snap.sat_to_vertex[selected]
            rows = []
            for w_, wt in snap.graph.neighbors(v):
                a = snap.link(v, w_)
                rows.append({"neighbour": snap.graph.labels[w_], "distance_km": a.distance_km, "delay_ms": a.delay_ms, "reliability": a.reliability, f"weight [{unit}]": a.weight})
            st.markdown(ui.section(f"Links of {row.sat_id} ({len(rows)})"), unsafe_allow_html=True)
            if rows:
                st.dataframe(pd.DataFrame(rows).sort_values("distance_km"), hide_index=True, use_container_width=True, height=280)
            else:
                st.caption("No feasible links (isolated satellite).")
        if crit and selected in cut_sats:
            st.markdown(ui.note("This satellite is an <b>articulation point</b>.", "bad"), unsafe_allow_html=True)
    with st.expander("All satellites"):
        cols = ["sat_id", "name", "status", "links", "altitude_km", "inclination_deg", "latitude_deg", "longitude_deg", "velocity_km_s", "source"]
        st.dataframe(table[cols], hide_index=True, use_container_width=True)
    with st.expander("All links in this snapshot"):
        rows = [{"from": snap.graph.labels[u], "to": snap.graph.labels[v], "distance_km": a.distance_km, "delay_ms": a.delay_ms, "reliability": a.reliability,
                 "cost": a.cost, f"weight [{unit}]": a.weight} for (u, v), a in snap.links.items()]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


def page_mst(sim: NetworkSimulation):
    snap = sim.snapshot()
    g = snap.graph
    unit = snap.unit
    prim, tp, kru, tk = mst_results()
    same_w = math.isclose(prim.total_weight, kru.total_weight, rel_tol=1e-9, abs_tol=1e-9)
    same_e = prim.edge_set() == kru.edge_set()
    st.markdown(ui.kpi_strip([
        ("Graph", f"V={g.n}  E={g.m}", f"weights in {unit}", None),
        ("Prim weight", ui.fmt(prim.total_weight), f"{prim.num_edges} edges", None),
        ("Kruskal weight", ui.fmt(kru.total_weight), f"{kru.num_edges} edges", None),
        ("Cost agreement", "equal" if same_w else "MISMATCH", "edge sets identical" if same_e else "different edge sets (ties)", "ok" if same_w else "bad"),
        ("Prim time", f"{tp * 1e3:.3f} ms", "median of repeated runs", None),
        ("Kruskal time", f"{tk * 1e3:.3f} ms", "merge sort + DSU", None),
        ("Spanning", "tree" if prim.is_spanning_tree else f"forest ({prim.num_components})", f"V − c = {g.n - prim.num_components} edges", "ok" if prim.is_spanning_tree else "warn"),
    ]), unsafe_allow_html=True)
    if not prim.is_spanning_tree:
        st.markdown(ui.note(f"The graph has {prim.num_components} connected components, so no spanning tree exists. Both algorithms return a "
                            f"<b>minimum spanning forest</b>: one MST per component, V − c = {prim.num_edges} edges."), unsafe_allow_html=True)

    c1, c2 = st.columns([1.2, 1])
    show = c1.radio("Highlight", ["Prim", "Kruskal", "Edges where they differ"], horizontal=True, key="mst_show")
    view = c2.selectbox("View", VIEWS, index=0, key="mst_view")
    if show == "Prim":
        hl = to_global_edges(snap, prim.edges)
    elif show == "Kruskal":
        hl = to_global_edges(snap, kru.edges)
    else:
        diff = prim.edge_set() ^ kru.edge_set()
        hl = to_global_edges(snap, list(diff))
        st.caption(f"{len(diff)} edges differ — " + ("none: the MST is unique for these weights." if not diff else "equal-weight ties produce alternative optimal trees with identical total cost."))
    left, right = st.columns([2.4, 1.3], gap="medium")
    with left:
        base_links = st.toggle("Show non-MST links", value=True, key="mst_base")
        st.plotly_chart(view_figure(view, sim, highlight=hl, height=580, show_links=base_links), use_container_width=True)
    with right:
        fig = go.Figure()
        fig.add_trace(go.Bar(x=["Prim", "Kruskal"], y=[tp * 1e3, tk * 1e3], marker_color=[theme.ACCENT, theme.MST], text=[f"{tp*1e3:.3f}", f"{tk*1e3:.3f}"], textposition="outside"))
        theme.base_layout(fig, title="Execution time (ms, median)", height=250)
        st.plotly_chart(fig, use_container_width=True)
        ops = pd.DataFrame([
            {"metric": "total weight", "Prim": ui.fmt(prim.total_weight), "Kruskal": ui.fmt(kru.total_weight)},
            {"metric": "selected edges", "Prim": prim.num_edges, "Kruskal": kru.num_edges},
            {"metric": "components", "Prim": prim.num_components, "Kruskal": kru.num_components},
            {"metric": "time (ms)", "Prim": f"{tp*1e3:.3f}", "Kruskal": f"{tk*1e3:.3f}"},
            {"metric": "heap extract-min", "Prim": prim.operations["extract_min"], "Kruskal": "—"},
            {"metric": "heap key updates", "Prim": prim.operations["key_updates"], "Kruskal": "—"},
            {"metric": "edges sorted", "Prim": "—", "Kruskal": kru.operations["edges_sorted"]},
            {"metric": "edges examined", "Prim": prim.operations["edge_scans"] // 2, "Kruskal": kru.operations["edges_examined"]},
            {"metric": "complexity", "Prim": "O((V+E) log V)", "Kruskal": "O(E log E)"},
        ])
        st.dataframe(ops.astype(str), hide_index=True, use_container_width=True)

    st.markdown(ui.section("Why an MST is not a routing solution"), unsafe_allow_html=True)
    stretch = cached("stretch", lambda s: mst_stretch(s, prim))
    if stretch is not None:
        a, b, c = st.columns(3)
        a.metric("Mean route stretch on MST", f"{stretch['mean']:.3f}×")
        b.metric("Worst route stretch", f"{stretch['max']:.2f}×")
        c.metric("Pairs whose MST route is optimal", f"{100 * stretch['optimal']:.1f} %")
        st.markdown(ui.note(
            "The MST minimises the <b>sum</b> of selected link weights (cheapest infrastructure that keeps every satellite "
            "connected). Routing over that tree only is generally <b>not</b> shortest: stretch = (path cost inside the MST) / "
            f"(shortest-path cost in the full graph), computed with Dijkstra on both graphs over {stretch['pairs']:,} source–destination pairs.", "info"),
            unsafe_allow_html=True)
    with st.expander("Selected communication links (Prim)"):
        rows = [{"from": g.labels[u], "to": g.labels[v], f"weight [{unit}]": w, "distance_km": snap.link(u, v).distance_km} for u, v, w in prim.edges]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    with st.expander("Selected communication links (Kruskal, in acceptance order)"):
        rows = [{"order": i + 1, "from": g.labels[u], "to": g.labels[v], f"weight [{unit}]": w} for i, (u, v, w) in enumerate(kru.edges)]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


def mst_stretch(snap, mst, max_sources: int = 60):
    g = snap.graph
    if g.n < 2 or not mst.edges:
        return None
    tree = Graph.from_edges(g.n, [(u, v, w) for u, v, w in mst.edges])
    rng = np.random.default_rng(1)
    sources = range(g.n) if g.n <= max_sources else rng.choice(g.n, max_sources, replace=False)
    ratios, optimal = [], 0
    for s in sources:
        full = dijkstra(g, int(s)).dist
        tr = dijkstra(tree, int(s)).dist
        for t in range(g.n):
            if t == s or full[t] == INF or full[t] == 0:
                continue
            r = tr[t] / full[t]
            ratios.append(r)
            optimal += r <= 1 + 1e-9
    if not ratios:
        return None
    return {"mean": float(np.mean(ratios)), "max": float(np.max(ratios)), "optimal": optimal / len(ratios), "pairs": len(ratios)}


def page_paths(sim: NetworkSimulation):
    snap = sim.snapshot()
    g = snap.graph
    unit = snap.unit
    active = snap.vertex_to_sat
    if len(active) < 2:
        st.warning("At least two active satellites are required.")
        return
    c1, c2, c3 = st.columns([1.3, 1.3, 1.4])
    def_src = st.session_state.get("src") if st.session_state.get("src") in snap.sat_to_vertex else active[0]
    def_dst = st.session_state.get("dst") if st.session_state.get("dst") in snap.sat_to_vertex else active[len(active) // 2]
    src = c1.selectbox("Source satellite", active, index=active.index(def_src), format_func=lambda i: sat_label(sim, i))
    dst = c2.selectbox("Destination satellite", active, index=active.index(def_dst), format_func=lambda i: sat_label(sim, i))
    algo_opts = ["Dijkstra (binary heap)", "Floyd-Warshall (pure Python)", "Floyd-Warshall (vectorised)"]
    algo = c3.radio("Algorithm", algo_opts, index=0, key="sp_algo")
    st.session_state.src, st.session_state.dst = src, dst
    s, t = snap.sat_to_vertex[src], snap.sat_to_vertex[dst]

    if algo.startswith("Dijkstra"):
        res, secs, _ = timed(lambda: dijkstra(g, s), 3)
        dist, path = res.dist[t], res.path_to(t)
        note = f"single-source run from {g.labels[s]} · {res.operations['successful_relaxations']} successful relaxations"
    else:
        vec = "vectorised" in algo
        if not vec and g.n > 300:
            st.markdown(ui.note(f"Pure-Python Floyd-Warshall performs V³ = {g.n**3:,} relaxations (≈ {g.n**3/1.2e7:.0f} s here). It runs once per snapshot and is then cached."), unsafe_allow_html=True)
        key = "fw_vec" if vec else "fw_pure"
        def run_fw(snap_):
            t0 = time.perf_counter()
            r = (floyd_warshall_numpy if vec else floyd_warshall)(snap_.graph)
            return r, time.perf_counter() - t0
        with st.spinner("Running Floyd-Warshall on the full distance matrix…"):
            res, secs = cached(key, run_fw)
        dist, path = res.dist[s][t], res.path(s, t)
        note = f"all-pairs matrix V×V = {g.n}×{g.n}; {res.reachable_pairs():,} reachable ordered pairs (computed once, then cached)"

    # Cross-validation against the other family on this exact snapshot
    d_check = dijkstra(g, s, t).dist[t]
    agree = (dist == INF and d_check == INF) or (dist != INF and math.isclose(dist, d_check, rel_tol=1e-9, abs_tol=1e-9))

    if path is None:
        st.markdown(ui.kpi_strip([
            ("Route", "UNREACHABLE", f"{g.labels[s]} and {g.labels[t]} are in different components", "bad"),
            ("Algorithm time", f"{secs*1e3:.3f} ms", note[:60], None),
        ]), unsafe_allow_html=True)
        hops = None
    else:
        hops = pd.DataFrame([
            {"hop": i + 1, "link": f"{g.labels[a]}→{g.labels[b]}", "distance_km": snap.link(a, b).distance_km, "delay_ms": snap.link(a, b).delay_ms,
             "reliability": snap.link(a, b).reliability, "weight": g.weight(a, b)}
            for i, (a, b) in enumerate(zip(path[:-1], path[1:]))
        ])
        rel = float(np.prod(hops.reliability)) if len(hops) else 1.0
        st.markdown(ui.kpi_strip([
            ("Total path cost", ui.fmt(dist), unit, None),
            ("Hops", f"{len(path) - 1}", f"{len(path)} satellites", None),
            ("Path length", f"{ui.fmt(hops.distance_km.sum())} km", "sum of link distances", None),
            ("Propagation delay", f"{hops.delay_ms.sum():.3f} ms", "physical lower bound d/c", None),
            ("Route reliability", f"{rel:.4f}", "∏ simulated ρ", None),
            ("Algorithm time", f"{secs*1e3:.3f} ms", algo.split(" (")[0], None),
            ("Cross-check", "agrees" if agree else "MISMATCH", "vs. independent Dijkstra", "ok" if agree else "bad"),
        ]), unsafe_allow_html=True)
    st.caption(note)

    left, right = st.columns([2.4, 1.3], gap="medium")
    gpath = [snap.vertex_to_sat[v] for v in path] if path else None
    with left:
        view = st.selectbox("View", VIEWS, index=0, key="sp_view")
        st.plotly_chart(view_figure(view, sim, path=gpath, source=src, target=dst, height=580), use_container_width=True)
    with right:
        if hops is not None and len(hops):
            st.markdown(ui.section("Route"), unsafe_allow_html=True)
            st.markdown('<div class="route">' + ' <span class="hop">→</span> '.join(g.labels[v] for v in path) + "</div>", unsafe_allow_html=True)
            st.markdown(ui.section("Individual links"), unsafe_allow_html=True)
            st.dataframe(hops.rename(columns={"weight": f"weight [{unit}]"}), hide_index=True, use_container_width=True)
            st.plotly_chart(route_breakdown_figure(hops, unit), use_container_width=True)
        elif hops is not None:
            st.info("Source and destination are the same satellite (cost 0).")
    with st.expander("Reachability from the source (Dijkstra)"):
        res_all = dijkstra(g, s)
        rows = [{"destination": g.labels[v], "cost": res_all.dist[v], "hops": (len(res_all.path_to(v)) - 1) if res_all.dist[v] != INF else None,
                 "status": "reachable" if res_all.dist[v] != INF else "unreachable"} for v in range(g.n) if v != s]
        df = pd.DataFrame(rows)
        st.caption(f"{(df.status == 'reachable').sum()} of {len(df)} satellites reachable from {g.labels[s]}.")
        st.dataframe(df.sort_values("cost"), hide_index=True, use_container_width=True)


def page_dynamic(sim: NetworkSimulation):
    snap = sim.snapshot()
    show_flash()
    labels = sim.labels

    st.markdown(ui.section("Controls"), unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.caption("Time")
        dt = st.number_input("Step (s)", 10, 6000, 120, 10, key="dyn_dt")
        steps = st.number_input("Number of steps", 1, 30, 1, 1, key="dyn_steps")
        if st.button("Advance simulation ▶", use_container_width=True):
            for _ in range(int(steps)):
                ev = sim.step(float(dt))
            flash(f"Advanced {steps}×{dt} s → {sim.model.epoch_description(sim.time_s)}: +{ev.links_added} / −{ev.links_removed} links in last step", "ok")
            st.rerun()
    with c2:
        st.caption("Communication range")
        rng = st.slider("Range (km)", 200, 20000, int(sim.config.max_range_km), 100, key="dyn_range")
        if st.button("Apply range", use_container_width=True):
            ev = sim.set_range(float(rng))
            flash(f"Range set to {rng} km: +{ev.links_added} / −{ev.links_removed} links", "ok")
            st.rerun()
        if st.button("Regenerate graph", use_container_width=True):
            sim.regenerate()
            flash("Graph rebuilt from current orbital positions.", "ok")
            st.rerun()
    with c3:
        st.caption("Satellites")
        alive = [i for i in range(sim.model.size) if i not in sim.failed]
        tgt = st.selectbox("Disable", alive, format_func=lambda i: sat_label(sim, i), key="dyn_fail") if alive else None
        if st.button("Disable satellite", use_container_width=True, disabled=tgt is None):
            ev = sim.fail_satellite(int(tgt))
            flash(f"{labels[tgt]} disabled: {ev.links_removed} links lost; components → {ev.metrics.components}", "warn")
            st.rerun()
        failed = sorted(sim.failed)
        rs = st.selectbox("Restore", failed, format_func=lambda i: sat_label(sim, i), key="dyn_restore") if failed else None
        if st.button("Restore satellite", use_container_width=True, disabled=rs is None):
            ev = sim.restore_satellite(int(rs))
            flash(f"{labels[rs]} restored: +{ev.links_added} links", "ok")
            st.rerun()
        k = st.number_input("Random failures", 1, max(1, len(alive)), min(5, max(1, len(alive))), 1, key="dyn_k")
        if st.button("Inject random failures", use_container_width=True, disabled=not alive):
            pick = np.random.default_rng().choice(alive, size=min(int(k), len(alive)), replace=False)
            for i in pick:
                sim.fail_satellite(int(i))
            flash(f"Disabled {len(pick)} random satellites: {', '.join(labels[i] for i in pick)}", "warn")
            st.rerun()
    with c4:
        st.caption("Links")
        cur = sorted(snap.global_edges())
        lk = st.selectbox("Remove link", cur, format_func=lambda p: f"{labels[p[0]]} ↔ {labels[p[1]]}", key="dyn_link") if cur else None
        if st.button("Remove link", use_container_width=True, disabled=lk is None):
            ev = sim.remove_link(*lk)
            flash(f"Link {labels[lk[0]]} ↔ {labels[lk[1]]} disabled; components → {ev.metrics.components}", "warn")
            st.rerun()
        dis = sorted(sim.disabled_links)
        rl = st.selectbox("Restore link", dis, format_func=lambda p: f"{labels[p[0]]} ↔ {labels[p[1]]}", key="dyn_rlink") if dis else None
        if st.button("Restore link", use_container_width=True, disabled=rl is None):
            ev = sim.restore_link(*rl)
            msg = "re-allowed and present" if ev.links_added else "re-allowed, but geometry currently excludes it"
            flash(f"Link {labels[rl[0]]} ↔ {labels[rl[1]]} {msg}.", "ok")
            st.rerun()
        if st.button("Restore everything", use_container_width=True, disabled=not (sim.failed or sim.disabled_links)):
            sim.reset_failures()
            flash("All satellites and links re-enabled.", "ok")
            st.rerun()

    m = sim.metrics()
    last = sim.history[-1]
    st.markdown(ui.kpi_strip([
        ("Clock", sim.model.epoch_description(sim.time_s)[:24], f"step {last.step}", None),
        ("Active", f"{m.active_satellites}/{m.total_satellites}", f"{len(sim.failed)} disabled", None),
        ("Links", f"{m.links:,}", f"+{last.links_added} / −{last.links_removed} last op", None),
        ("Components", f"{m.components}", f"largest {m.largest_component}", "ok" if m.connected else "warn"),
        ("MST weight", ui.fmt(m.msf_weight), f"{m.msf_edges} edges · recomputed", None),
        ("Reachable pairs", f"{100*m.reachable_pair_fraction:.1f} %", "Dijkstra, recomputed", None),
        ("Avg path cost", ui.fmt(m.average_path_cost), snap.unit, None),
    ]), unsafe_allow_html=True)

    left, right = st.columns([2.2, 1.5], gap="medium")
    with left:
        view = st.selectbox("View", VIEWS, index=1, key="dyn_view")
        prim, *_ = mst_results()
        st.plotly_chart(view_figure(view, sim, highlight=to_global_edges(snap, prim.edges), height=560), use_container_width=True)
    with right:
        hist = sim.history_table()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hist.step, y=hist.links, name="links", line=dict(color=theme.ACCENT)))
        fig.add_trace(go.Scatter(x=hist.step, y=hist.components, name="components", yaxis="y2", line=dict(color=theme.PATH)))
        theme.base_layout(fig, title="Links and components per operation", height=270)
        fig.update_layout(yaxis2=dict(overlaying="y", side="right", showgrid=False, tickfont=dict(color=theme.MUTED)), legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(fig, use_container_width=True)
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=hist.step, y=hist.msf_weight, name="MST weight", line=dict(color=theme.MST)))
        fig2.add_trace(go.Scatter(x=hist.step, y=hist["reachable_pairs_%"], name="reachable %", yaxis="y2", line=dict(color=theme.SOURCE)))
        theme.base_layout(fig2, title="MST weight and reachability", height=270)
        fig2.update_layout(yaxis2=dict(overlaying="y", side="right", showgrid=False, range=[0, 105], tickfont=dict(color=theme.MUTED)), legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(fig2, use_container_width=True)
    st.markdown(ui.section("Event log (metrics recomputed after every operation)"), unsafe_allow_html=True)
    st.dataframe(hist.iloc[::-1], hide_index=True, use_container_width=True, height=260)

    with st.expander("Resilience analysis — progressive failures on the current snapshot"):
        a, b, c = st.columns(3)
        frac = a.slider("Max fraction removed", 0.1, 0.9, 0.5, 0.05, key="res_frac")
        nsteps = b.slider("Steps", 5, 30, 15, key="res_steps")
        strategies = c.multiselect("Strategies", ["random", "degree", "cut"], default=["random", "degree", "cut"], key="res_strat")
        if st.button("Run resilience analysis"):
            dfs = [resilience_curve(snap.graph, s_, nsteps, frac, seed=0) for s_ in strategies]
            st.session_state.resilience = pd.concat(dfs) if dfs else None
        res = st.session_state.get("resilience")
        if res is not None:
            fig = go.Figure()
            for i, s_ in enumerate(res.strategy.unique()):
                d = res[res.strategy == s_]
                fig.add_trace(go.Scatter(x=100 * d.removed_fraction, y=100 * d.reachable_pair_fraction, name=f"{s_} — reachable pairs", line=dict(color=theme.SEQUENCE[i])))
                fig.add_trace(go.Scatter(x=100 * d.removed_fraction, y=100 * d.largest_component_fraction, name=f"{s_} — largest component", line=dict(color=theme.SEQUENCE[i], dash="dot")))
            theme.base_layout(fig, title="Connectivity vs. satellites removed", height=380)
            fig.update_xaxes(title="satellites removed (%)")
            fig.update_yaxes(title="%", range=[0, 102])
            st.plotly_chart(fig, use_container_width=True)
            st.caption("random = uniform failures; degree = adaptive removal of the highest-degree satellite; cut = articulation points first (Tarjan). Components via DFS, forest weight via Kruskal.")
            st.dataframe(res, hide_index=True, use_container_width=True)


def load_benchmark_results(folder: str):
    paths = {k: os.path.join(folder, f) for k, f in (("summary", "benchmark_summary.csv"), ("fit", "complexity_fit.csv"), ("checks", "correctness_checks.csv"), ("raw", "benchmark_raw.csv"))}
    if not all(os.path.exists(p) for p in paths.values()):
        return None
    out = {k: pd.read_csv(p) for k, p in paths.items()}
    env_path = os.path.join(folder, "environment.json")
    out["env"] = json.load(open(env_path)) if os.path.exists(env_path) else {}
    return out


def page_benchmarks():
    st.markdown(ui.note(
        "All numbers below are <b>measured</b> by <code>benchmarking/benchmark_runner.py</code> with <code>time.perf_counter()</code> "
        "(graph generation excluded, warm-up run, GC disabled during timing, identical graph object for every algorithm). "
        "Re-run with <code>python -m benchmarking.benchmark_runner</code> to regenerate them on your machine.", "info"), unsafe_allow_html=True)
    src = st.radio("Results", ["Saved results (results/)", "Run a live benchmark now"], horizontal=True, key="bench_src")
    data = None
    if src.startswith("Saved"):
        data = load_benchmark_results(RESULTS_DIR)
        if data is None:
            st.warning("No saved results found. Run `python -m benchmarking.benchmark_runner` or use the live option.")
            return
    else:
        a, b, c = st.columns([2, 1, 1])
        sizes = a.multiselect("Sizes V", [10, 25, 50, 100, 250, 500], default=[10, 25, 50, 100], key="live_sizes")
        trials = b.number_input("Trials", 1, 15, 3, key="live_trials")
        algos = c.multiselect("Algorithms", list(MST_ALGOS + SP_ALGOS), default=["prim", "kruskal", "dijkstra", "floyd_warshall", "floyd_warshall_numpy"], key="live_algos")
        if max(sizes or [0]) >= 250 and "floyd_warshall" in algos:
            st.caption("Pure-Python Floyd-Warshall at V ≥ 250 takes several seconds per trial.")
        if st.button("Run benchmark", type="primary"):
            from benchmarking.benchmark_runner import environment_info, run_benchmarks
            log = st.empty()
            lines = []
            def progress(msg):
                lines.append(msg)
                log.code("\n".join(lines[-14:]))
            raw, summary, fit, checks = run_benchmarks(sorted(sizes), algorithms=algos, trials=int(trials), heavy_trials=int(trials), measure_memory=False, progress=progress)
            st.session_state.live_bench = {"raw": raw, "summary": summary, "fit": fit, "checks": checks, "env": environment_info({"sizes": sizes, "trials": trials})}
        data = st.session_state.get("live_bench")
        if data is None:
            return
    summary, fit, checks, env = data["summary"], data["fit"], data["checks"], data.get("env", {})
    if env:
        st.caption(f"Measured {env.get('timestamp_utc', '?')} · Python {env.get('python', '?')} · {env.get('platform', '?')} · {env.get('processor', '')}")
    ok_mst = bool(checks.mst_match.all())
    ok_sp = bool((checks.sp_match.dropna() == True).all())  # noqa: E712
    st.markdown(ui.kpi_strip([
        ("Graphs benchmarked", f"{len(checks)}", "sparse + dense families", None),
        ("Timed runs", f"{len(data['raw']):,}", "individual perf_counter samples", None),
        ("Prim = Kruskal cost", "all equal" if ok_mst else "MISMATCH", "minimum spanning forest weight", "ok" if ok_mst else "bad"),
        ("Dijkstra = Floyd-Warshall", "all equal" if ok_sp else "MISMATCH", "sampled distance rows", "ok" if ok_sp else "bad"),
        ("Largest graph", f"V={int(summary.V.max())}", f"E={int(summary.E.max()):,}", None),
    ]), unsafe_allow_html=True)

    log_axes = st.toggle("Logarithmic axes", value=True, key="bench_log")
    c1, c2 = st.columns(2)
    c1.plotly_chart(time_vs_size(summary, MST_ALGOS, log=log_axes, title="MST: input size vs execution time"), use_container_width=True)
    c2.plotly_chart(time_vs_size(summary, SP_ALGOS, log=log_axes, title="Shortest paths: input size vs execution time"), use_container_width=True)
    c3, c4 = st.columns(2)
    c3.plotly_chart(time_vs_size(summary, ["prim", "kruskal", "dijkstra"], x="E", log=log_axes, title="Edge count E vs time (sparse solid, dense dashed)"), use_container_width=True)
    c4.plotly_chart(mst_weight_comparison(checks), use_container_width=True)

    st.markdown(ui.section("Theoretical vs observed growth"), unsafe_allow_html=True)
    a, b = st.columns(2)
    algo = a.selectbox("Algorithm", [x for x in ["prim", "kruskal", "kruskal_timsort", "dijkstra", "dijkstra_apsp", "floyd_warshall", "floyd_warshall_numpy"] if x in set(summary.algorithm)], key="th_algo")
    fam = b.radio("Family", ["sparse", "dense"], horizontal=True, key="th_fam")
    c5, c6 = st.columns(2)
    c5.plotly_chart(theory_overlay(summary, fit, algo, fam), use_container_width=True)
    c6.plotly_chart(normalised_ratio(summary, [x for x in ["prim", "kruskal", "dijkstra", "floyd_warshall"] if x in set(summary.algorithm)], fam), use_container_width=True)
    st.dataframe(fit.style.format({"fitted_constant_s": "{:.3e}", "log_r2": "{:.4f}", "loglog_slope_vs_V": "{:.2f}", "loglog_slope_V_ge_100": "{:.2f}"}), hide_index=True, use_container_width=True)
    if "peak_mem_kib" in summary and summary.peak_mem_kib.notna().any():
        c7, c8 = st.columns(2)
        c7.plotly_chart(memory_figure(summary, "sparse"), use_container_width=True)
        c8.plotly_chart(memory_figure(summary, "dense"), use_container_width=True)
    with st.expander("Summary table (mean / median / std per algorithm and size)"):
        st.dataframe(summary, hide_index=True, use_container_width=True)
        st.download_button("Download summary CSV", summary.to_csv(index=False), "benchmark_summary.csv", "text/csv")
    with st.expander("Correctness cross-checks"):
        st.dataframe(checks, hide_index=True, use_container_width=True)


def page_docs():
    docs = {
        "Algorithm analysis (pseudocode, complexity, correctness)": "algorithm_analysis.md",
        "Methodology": "methodology.md",
        "Limitations and future scope": "limitations.md",
    }
    choice = st.radio("Document", list(docs), horizontal=True, key="doc_choice")
    path = os.path.join(DOCS_DIR, docs[choice])
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            st.markdown(fh.read())
    else:
        st.warning(f"{path} not found.")


# =============================================================================
# Main
# =============================================================================
def main():
    page, spec, build = sidebar()
    if build or "sim" not in st.session_state:
        try:
            with st.spinner("Building constellation and communication graph…"):
                st.session_state.sim = build_simulation(spec)
            st.session_state.snap_cache = {}
            st.session_state.pop("resilience", None)
            st.session_state.pop("src", None)
            st.session_state.pop("dst", None)
        except Exception as exc:  # surfaced to the user instead of a stack trace
            st.error(f"Could not build the network: {exc}")
            if "sim" not in st.session_state:
                return
    sim: NetworkSimulation = st.session_state.sim
    m = sim.metrics()
    st.markdown(ui.header(
        "Dynamic Satellite Communication Network Optimization",
        "Minimum spanning trees and shortest paths on time-varying satellite graphs · academic simulation",
        [("mode", "TLE / SGP4" if isinstance(sim.model, TLEConstellation) else "simulated"), ("epoch", sim.model.epoch_description(sim.time_s)),
         ("graph", f"V={sim.snapshot().graph.n} E={m.links}")],
    ), unsafe_allow_html=True)

    if page == "Dashboard":
        page_dashboard(sim)
    elif page == "Network Explorer":
        page_explorer(sim)
    elif page == "MST Comparison":
        page_mst(sim)
    elif page == "Shortest Path Explorer":
        page_paths(sim)
    elif page == "Dynamic Simulation":
        page_dynamic(sim)
    elif page == "Algorithm Benchmarking":
        page_benchmarks()
    else:
        page_docs()


main()

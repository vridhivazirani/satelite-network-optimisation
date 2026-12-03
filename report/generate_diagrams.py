"""Generate all publication-grade diagrams and empirical figures (300 DPI, white academic theme)."""

from __future__ import annotations

import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from algorithms.dijkstra import dijkstra
from algorithms.prim import prim_mst
from algorithms.results import INF
from benchmarking.complexity_analysis import COMPLEXITY_MODELS, predicted_curve
from core.constants import EARTH_RADIUS_KM
from core.graph import Graph
from simulation.graph_builder import LinkConfig, build_graph
from simulation.orbital_propagation import TLEConstellation, fetch_tle_group, parse_tle_text
from simulation.satellite_generator import ConstellationConfig, generate_constellation

OUT = os.path.join(ROOT, "report", "assets")
os.makedirs(OUT, exist_ok=True)

# Clean IEEE / Woxsen publication palette (matches the crisp academic look)
NAVY = "#1B365D"
BLUE = "#2E6EA6"
CRIMSON = "#C84B31"
TEAL = "#1F8A70"
AMBER = "#C77C1B"
SLATE = "#5C6B73"
LIGHT_GREY = "#E8ECEF"
MID_GREY = "#B0BEC5"
DARK = "#1A1A1A"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Georgia"],
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "axes.labelcolor": DARK,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 7.8,
    "legend.framealpha": 0.94,
    "legend.edgecolor": "#CCCCCC",
    "grid.color": "#DDDDDD",
    "grid.linestyle": "--",
    "grid.linewidth": 0.55,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def _box(ax, x, y, w, h, title, body="", fc="#F4F7FA", ec=NAVY, lw=1.2, title_color=NAVY):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.02",
                       facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3)
    ax.add_patch(p)
    if body:
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center",
                fontsize=8.3, fontweight="bold", color=title_color, zorder=4)
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center",
                fontsize=6.9, color="#333333", zorder=4, linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=8.3, fontweight="bold", color=title_color, zorder=4)


def _arrow(ax, x1, y1, x2, y2, color="#444444", lw=1.1, rad=0.0):
    arr = FancyArrowPatch((x1, y1), (x2, y2),
                          arrowstyle="-|>,head_length=5,head_width=3",
                          connectionstyle=f"arc3,rad={rad}",
                          color=color, linewidth=lw, zorder=2)
    ax.add_patch(arr)


# ---------------------------------------------------------------------------
# Figure 1: System Architecture & Data-Flow Diagram
# ---------------------------------------------------------------------------
def make_fig01_architecture():
    fig, ax = plt.subplots(figsize=(9.2, 5.1))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.75)
    ax.axis("off")

    # Layer bands (extra top padding so layer headers never touch box edges)
    bands = [
        (0.15, 4.35, 9.7, 1.25, "LAYER 1: ORBITAL DATA SOURCES", "#F8FAFC"),
        (0.15, 2.88, 9.7, 1.25, "LAYER 2: GEOMETRY & GRAPH ENGINE", "#FBF9F6"),
        (0.15, 1.40, 9.7, 1.25, "LAYER 3: FROM-SCRATCH ALGORITHM CORE", "#F4F8F6"),
        (0.15, 0.08, 9.7, 1.08, "LAYER 4: SIMULATION, BENCHMARKING & VISUALIZATION", "#F8F6FA"),
    ]
    for x, y, w, h, lbl, fc in bands:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.03",
                                    facecolor=fc, edgecolor="#CBD5E1", linewidth=0.8, zorder=1))
        ax.text(x + 0.14, y + h - 0.11, lbl, fontsize=6.7, fontweight="bold", color=SLATE, va="top", zorder=2)

    # Layer 1 boxes
    _box(ax, 0.35, 4.46, 2.8, 0.78, "Mode 1: Simulated Constellations",
         "Walker-Delta / Walker-Star / Random\n10 to 500 sats, Circular Keplerian ECI", fc="#EDF2F7", ec=NAVY)
    _box(ax, 3.55, 4.46, 2.9, 0.78, "Mode 2: CelesTrak TLE + SGP4",
         "Live gp.php + offline fallback (125 sats)\nChecksum validation, SatrecArray (WGS-72)", fc="#EDF2F7", ec=NAVY)
    _box(ax, 6.85, 4.46, 2.8, 0.78, "Custom CSV / Dynamic State",
         "Orbital elements CSV loader, clock t,\nfailed nodes & manually disabled links", fc="#EDF2F7", ec=NAVY)

    # Layer 2 boxes
    _box(ax, 0.35, 2.99, 2.8, 0.78, "Coordinate & LOS Geometry",
         "ECI -> ECEF (GMST), lat/lon,\nEarth-limb clearance (R_E + 80 km)", fc="#FFF7ED", ec=AMBER, title_color="#8A4F08")
    _box(ax, 3.55, 2.99, 2.9, 0.78, "Graph Builder (GraphSnapshot)",
         "Range R_max, mutual k-NN terminal limit,\n3 weight models: dist / delay / cost", fc="#FFF7ED", ec=AMBER, title_color="#8A4F08")
    _box(ax, 6.85, 2.99, 2.8, 0.78, "Adjacency-List Graph Core",
         "core/graph.py: List[Dict[int, float]]\nTheta(V+E), non-negative w, iter. DFS", fc="#FFF7ED", ec=AMBER, title_color="#8A4F08")

    # Layer 3 boxes
    _box(ax, 0.35, 1.51, 2.15, 0.78, "Prim's MST / MSF",
         "Indexed Binary Min-Heap\nO((V+E) log V), Theta(V)", fc="#ECFDF5", ec=TEAL, title_color="#115E4B")
    _box(ax, 2.72, 1.51, 2.20, 0.78, "Kruskal's MST / MSF",
         "Merge Sort + DSU (size/comp)\nO(E log E), Theta(E+V)", fc="#ECFDF5", ec=TEAL, title_color="#115E4B")
    _box(ax, 5.14, 1.51, 2.15, 0.78, "Dijkstra Shortest Path",
         "Indexed Heap + early exit\nO((V+E) log V) & V x Dijk.", fc="#ECFDF5", ec=TEAL, title_color="#115E4B")
    _box(ax, 7.50, 1.51, 2.15, 0.78, "Floyd-Warshall & Tarjan",
         "V x V DP Matrix Theta(V^3)\nArticulation pts & Bridges", fc="#ECFDF5", ec=TEAL, title_color="#115E4B")

    # Layer 4 boxes
    _box(ax, 0.35, 0.19, 2.85, 0.64, "Dynamic & Failure Simulator",
         "Time stepping, resilience curves (random/degree/cut)", fc="#F5F3FF", ec="#5B4B8A", title_color="#43346E")
    _box(ax, 3.55, 0.19, 2.90, 0.64, "Empirical Benchmark Suite",
         "perf_counter, tracemalloc, log-space R^2, CSV + PNG", fc="#F5F3FF", ec="#5B4B8A", title_color="#43346E")
    _box(ax, 6.80, 0.19, 2.85, 0.64, "Streamlit + Plotly Interface",
         "3D Globe, 2D Topology, 7 interactive research modules", fc="#F5F3FF", ec="#5B4B8A", title_color="#43346E")

    # Arrows Layer 1 -> Layer 2
    _arrow(ax, 1.75, 4.46, 1.75, 3.79)
    _arrow(ax, 5.00, 4.46, 5.00, 3.79)
    _arrow(ax, 8.25, 4.46, 6.45, 3.62)
    _arrow(ax, 3.15, 3.38, 3.55, 3.38)
    _arrow(ax, 6.45, 3.38, 6.85, 3.38)

    # Arrows Layer 2 -> Layer 3
    ax.plot([8.25, 8.25], [2.99, 2.75], color="#444444", lw=1.1, zorder=2)
    ax.plot([1.42, 8.57], [2.75, 2.75], color="#444444", lw=1.1, zorder=2)
    for cx in (1.42, 3.82, 6.21, 8.57):
        _arrow(ax, cx, 2.75, cx, 2.31)

    # Arrows Layer 3 -> Layer 4
    ax.plot([1.42, 8.57], [1.27, 1.27], color="#444444", lw=1.1, zorder=2)
    for cx in (1.42, 3.82, 6.21, 8.57):
        ax.plot([cx, cx], [1.51, 1.27], color="#444444", lw=1.1, zorder=2)
    for cx in (1.77, 5.00, 8.22):
        _arrow(ax, cx, 1.27, cx, 0.85)

    fig.tight_layout(pad=0.2)
    fig.savefig(os.path.join(OUT, "fig01_architecture.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Orbital Geometry & Earth-Limb Line-of-Sight Occultation
# ---------------------------------------------------------------------------
def make_fig02_los_geometry():
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.set_aspect("equal")
    R_e = 6.371   # scaled units (1000 km)
    R_a = 6.371 + 0.55  # exaggerated visual margin for clarity, labelled R_E + 80 km
    R_o = 6.371 + 2.30  # exaggerated orbit altitude for clarity, labelled R_E + h

    # Earth & atmosphere
    earth = Circle((0, 0), R_e, facecolor="#D6E4F0", edgecolor=NAVY, linewidth=1.4, zorder=2)
    atm = Circle((0, 0), R_a, facecolor="none", edgecolor=AMBER, linewidth=1.1, linestyle="--", zorder=3)
    orb = Circle((0, 0), R_o, facecolor="none", edgecolor="#94A3B8", linewidth=0.9, linestyle=":", zorder=1)
    ax.add_patch(orb)
    ax.add_patch(earth)
    ax.add_patch(atm)
    ax.plot(0, 0, "ko", ms=4, zorder=5)
    ax.text(0.25, -0.55, "Earth Center\n$O=(0,0,0)$", fontsize=8, color=NAVY)

    # Radius arrows
    ang_r = math.radians(-130)
    ax.annotate("", xy=(R_e * math.cos(ang_r), R_e * math.sin(ang_r)), xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.0))
    ax.text(-3.6, -2.5, "$R_\\oplus = 6371$ km", fontsize=8, color=NAVY, fontweight="bold")
    ang_a = math.radians(-42)
    ax.annotate("", xy=(R_a * math.cos(ang_a), R_a * math.sin(ang_a)), xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.0, ls="--"))
    ax.text(2.4, -3.6, "$R_\\oplus + h_{\\mathrm{atm}}$\n($6451$ km)", fontsize=7.8, color="#8A4F08")

    # Satellites
    angles = {"u": 132, "v": 68, "w": 8}
    pts = {k: np.array([R_o * math.cos(math.radians(a)), R_o * math.sin(math.radians(a))]) for k, a in angles.items()}
    labels = {"u": "Sat $u$ ($\\mathbf{r}_u$)", "v": "Sat $v$ ($\\mathbf{r}_v$)", "w": "Sat $w$ ($\\mathbf{r}_w$)"}
    offsets = {"u": (-1.7, 0.8), "v": (0.4, 0.7), "w": (0.5, 0.6)}
    for k, p in pts.items():
        ax.plot(p[0], p[1], "o", ms=7.5, color=NAVY, markeredgecolor="white", markeredgewidth=1.0, zorder=6)
        dx, dy = offsets[k]
        ax.text(p[0] + dx, p[1] + dy, labels[k], fontsize=8.5, fontweight="bold", color=DARK)

    # Clear link u <-> v
    ax.plot([pts["u"][0], pts["v"][0]], [pts["u"][1], pts["v"][1]], color=TEAL, lw=2.3, zorder=4, label="Clear LOS Link (Valid Edge)")
    mid_uv = 0.5 * (pts["u"] + pts["v"])
    ax.annotate("", xy=mid_uv, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.0, ls=":"))
    ax.text(mid_uv[0] - 0.5, mid_uv[1] + 0.65, "$d(u,v) \\leq R_{\\max}$\n$\\|\\mathbf{p}(s^*)\\| \\geq R_\\oplus + h_{\\mathrm{atm}}$",
            fontsize=7.8, color="#115E4B", ha="center", bbox=dict(boxstyle="round,pad=0.25", fc="#ECFDF5", ec=TEAL, lw=0.7))

    # Occluded link u <-> w
    ax.plot([pts["u"][0], pts["w"][0]], [pts["u"][1], pts["w"][1]], color=CRIMSON, lw=2.1, ls="--", zorder=4, label="Occluded Chord (Rejected)")
    d_uw = pts["w"] - pts["u"]
    s_star = np.clip(-np.dot(pts["u"], d_uw) / np.dot(d_uw, d_uw), 0.0, 1.0)
    p_star = pts["u"] + s_star * d_uw
    ax.plot(p_star[0], p_star[1], "x", ms=8, mew=2.0, color=CRIMSON, zorder=6)
    ax.annotate("", xy=p_star, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=1.1))
    ax.text(p_star[0] + 0.65, p_star[1] + 0.35, "Closest point $\\mathbf{p}(s^*)$\n$\\|\\mathbf{p}(s^*)\\| < R_\\oplus + h_{\\mathrm{atm}}$",
            fontsize=7.8, color=CRIMSON, bbox=dict(boxstyle="round,pad=0.25", fc="#FEF2F2", ec=CRIMSON, lw=0.7))

    # Formula box
    ax.text(-9.2, -8.3,
            "Segment parameterization: $\\mathbf{p}(s) = \\mathbf{r}_u + s(\\mathbf{r}_w - \\mathbf{r}_u),\\; s \\in [0, 1]$\n"
            "Exact projection: $s^* = \\mathrm{clip}\\!\\left(-\\frac{\\mathbf{r}_u \\cdot (\\mathbf{r}_w - \\mathbf{r}_u)}{\\|\\mathbf{r}_w - \\mathbf{r}_u\\|^2},\\, 0,\\, 1\\right)$",
            fontsize=7.8, color=DARK, bbox=dict(boxstyle="round,pad=0.35", fc="#F8FAFC", ec=SLATE, lw=0.8))

    ax.set_xlim(-9.8, 12.6)
    ax.set_ylim(-9.5, 11.8)
    ax.axis("off")
    ax.legend(loc="upper right", frameon=True, bbox_to_anchor=(1.0, 1.0))
    fig.tight_layout(pad=0.15)
    fig.savefig(os.path.join(OUT, "fig02_los_geometry.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Custom Data Structures Diagram
# ---------------------------------------------------------------------------
def make_fig03_data_structures():
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.6))
    for ax in axes:
        ax.axis("off")

    # Panel A: Adjacency List
    ax = axes[0]
    ax.set_xlim(0, 10); ax.set_ylim(0, 10)
    ax.set_title("A. Adjacency List (core/graph.py)", fontsize=9.2, color=NAVY, pad=4)
    rows = [("0", "{1: 1820, 4: 2140}"), ("1", "{0: 1820, 2: 1950}"),
            ("2", "{1: 1950, 3: 2410}"), ("3", "{2: 2410, 4: 1760}"), ("4", "{0: 2140, 3: 1760}")]
    for i, (u, nbrs) in enumerate(rows):
        y = 8.0 - i * 1.55
        _box(ax, 0.4, y, 1.5, 1.1, f"adj[{u}]", fc="#E8EEF5", ec=NAVY, lw=1.0)
        _arrow(ax, 1.9, y + 0.55, 2.7, y + 0.55, color=NAVY, lw=1.0)
        _box(ax, 2.75, y, 6.85, 1.1, nbrs, fc="#FFFFFF", ec=SLATE, lw=0.9, title_color=DARK)
    ax.text(5.0, 0.35, "Space: $\\Theta(V + E)$  |  Edge lookup: $O(1)$ avg", ha="center", fontsize=7.6, color=SLATE)

    # Panel B: Indexed Binary Min-Heap
    ax = axes[1]
    ax.set_xlim(0, 10); ax.set_ylim(0, 10)
    ax.set_title("B. Indexed Min-Heap (priority_queue.py)", fontsize=9.2, color=NAVY, pad=4)
    # Tree nodes (vertex, key)
    nodes = [(5.0, 8.4, "v=2\n1420"), (2.6, 6.1, "v=0\n1820"), (7.4, 6.1, "v=4\n2140"),
             (1.4, 3.8, "v=1\n2350"), (3.8, 3.8, "v=3\n2910")]
    edges_t = [(0, 1), (0, 2), (1, 3), (1, 4)]
    for p, c in edges_t:
        ax.plot([nodes[p][0], nodes[c][0]], [nodes[p][1], nodes[c][1]], color=SLATE, lw=1.1, zorder=1)
    for x, y, txt in nodes:
        ax.add_patch(Circle((x, y), 0.92, facecolor="#ECFDF5", edgecolor=TEAL, lw=1.1, zorder=3))
        ax.text(x, y, txt, ha="center", va="center", fontsize=6.8, fontweight="bold", color="#115E4B", zorder=4)
    # Backing arrays
    ax.text(0.4, 2.25, "heap[]: [2, 0, 4, 1, 3]", fontsize=7.5, family="monospace", color=DARK)
    ax.text(0.4, 1.45, "pos[]:  [1, 3, 0, 4, 2]  <- O(1) locate", fontsize=7.5, family="monospace", color=CRIMSON)
    ax.text(5.0, 0.35, "push / pop / decrease_key: $O(\\log V)$", ha="center", fontsize=7.6, color=SLATE)

    # Panel C: DSU Path Compression
    ax = axes[2]
    ax.set_xlim(0, 10); ax.set_ylim(0, 10)
    ax.set_title("C. Disjoint Set Union (dsu.py)", fontsize=9.2, color=NAVY, pad=4)
    # Before chain on left
    ax.text(2.1, 9.1, "Before find(3)", ha="center", fontsize=7.5, fontweight="bold", color=SLATE)
    chain = [(2.1, 7.8, "0"), (2.1, 6.0, "1"), (2.1, 4.2, "2"), (2.1, 2.4, "3")]
    for i in range(3):
        _arrow(ax, chain[i+1][0], chain[i+1][1]+0.55, chain[i][0], chain[i][1]-0.55, color=SLATE, lw=1.0)
    for x, y, lbl in chain:
        ax.add_patch(Circle((x, y), 0.55, facecolor="#FFF7ED", edgecolor=AMBER, lw=1.1, zorder=3))
        ax.text(x, y, lbl, ha="center", va="center", fontsize=8, fontweight="bold", color="#8A4F08", zorder=4)

    _arrow(ax, 3.3, 5.1, 5.1, 5.1, color=CRIMSON, lw=1.4)
    ax.text(4.2, 5.65, "compress", ha="center", fontsize=7.0, color=CRIMSON)

    # After compressed on right
    ax.text(7.5, 9.1, "After find(3)", ha="center", fontsize=7.5, fontweight="bold", color=TEAL)
    root = (7.5, 7.6)
    leaves = [(5.7, 4.2, "1"), (7.5, 4.2, "2"), (9.3, 4.2, "3")]
    for x, y, lbl in leaves:
        _arrow(ax, x, y + 0.55, root[0], root[1] - 0.58, color=TEAL, lw=1.1)
        ax.add_patch(Circle((x, y), 0.55, facecolor="#ECFDF5", edgecolor=TEAL, lw=1.1, zorder=3))
        ax.text(x, y, lbl, ha="center", va="center", fontsize=8, fontweight="bold", color="#115E4B", zorder=4)
    ax.add_patch(Circle(root, 0.62, facecolor="#E8EEF5", edgecolor=NAVY, lw=1.3, zorder=3))
    ax.text(root[0], root[1], "0\n(s=4)", ha="center", va="center", fontsize=6.6, fontweight="bold", color=NAVY, zorder=4)
    ax.text(5.0, 0.35, "Amortized find / union: $O(\\alpha(V))$", ha="center", fontsize=7.6, color=SLATE)

    fig.tight_layout(pad=0.35)
    fig.savefig(os.path.join(OUT, "fig03_data_structures.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: MST vs. Shortest-Path Routing & Empirical Route Stretch
# ---------------------------------------------------------------------------
def make_fig04_mst_vs_sp():
    m = generate_constellation(ConstellationConfig(num_satellites=100, altitude_km=550.0, inclination_deg=53.0, seed=42))
    snap = build_graph(m.positions_eci(0.0), [s.sat_id for s in m.satellites], LinkConfig(max_range_km=4000.0))
    tbl = m.state_table(0.0)
    g = snap.graph
    mst = prim_mst(g)
    tree = Graph.from_edges(g.n, mst.edges)

    # Pick a clear pair with high stretch
    best_pair, best_ratio = (0, 50), 1.0
    ratios = []
    for s in range(g.n):
        df = dijkstra(g, s).dist
        dt = dijkstra(tree, s).dist
        for t in range(g.n):
            if t != s and df[t] < INF and df[t] > 0:
                r = dt[t] / df[t]
                ratios.append(r)
                if 4.0 <= r <= 12.0 and df[t] > 4000 and best_ratio == 1.0:
                    best_pair, best_ratio = (s, t), r

    s, t = best_pair
    sp_res = dijkstra(g, s)
    tr_res = dijkstra(tree, s)
    sp_path = sp_res.path_to(t)
    tr_path = tr_res.path_to(t)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.0), gridspec_kw={"width_ratios": [1.45, 1.0]})
    lon = tbl["longitude_deg"].to_numpy()
    lat = tbl["latitude_deg"].to_numpy()

    def draw_edges(ax, pairs, color, lw, alpha=1.0, ls="-", label=None, z=2):
        first = True
        for u, v in pairs:
            if abs(lon[u] - lon[v]) > 180:
                continue
            ax.plot([lon[u], lon[v]], [lat[u], lat[v]], color=color, lw=lw, alpha=alpha, ls=ls,
                    label=label if first else None, zorder=z)
            first = False

    draw_edges(ax1, [(u, v) for (u, v) in snap.links], "#CBD5E1", 0.55, 0.7, label=f"Feasible links (E={g.m})", z=1)
    draw_edges(ax1, [(u, v) for u, v, _ in mst.edges], NAVY, 1.25, 0.85, label=f"Prim MST ({mst.num_edges} edges)", z=2)
    draw_edges(ax1, list(zip(tr_path[:-1], tr_path[1:])), AMBER, 2.5, 0.95, ls="--",
               label=f"MST detour ({tr_res.dist[t]:,.0f} km)", z=4)
    draw_edges(ax1, list(zip(sp_path[:-1], sp_path[1:])), CRIMSON, 2.6, 1.0,
               label=f"Dijkstra shortest ({sp_res.dist[t]:,.0f} km)", z=5)

    ax1.scatter(lon, lat, s=14, color=NAVY, edgecolor="white", lw=0.4, zorder=6)
    ax1.scatter([lon[s], lon[t]], [lat[s], lat[t]], s=52, color=[TEAL, CRIMSON], edgecolor="black", lw=0.8, zorder=7)
    ax1.set_xlim(-185, 185); ax1.set_ylim(-65, 65)
    ax1.set_xlabel("Longitude (°)"); ax1.set_ylabel("Latitude (°)")
    ax1.set_title("A. 100-Sat Walker-Delta Topology: MST vs. Shortest Path")
    ax1.grid(True)
    ax1.legend(loc="lower left", fontsize=7.0, ncol=2)

    # Panel B: Stretch distribution
    clipped = np.clip(ratios, 1.0, 10.0)
    ax2.hist(clipped, bins=30, color=BLUE, edgecolor="white", alpha=0.88)
    ax2.axvline(np.mean(ratios), color=CRIMSON, lw=1.8, ls="--", label=f"Mean = {np.mean(ratios):.2f}x")
    ax2.axvline(np.median(ratios), color=AMBER, lw=1.8, ls=":", label=f"Median = {np.median(ratios):.2f}x")
    ax2.axvline(1.0, color=TEAL, lw=1.4, label=f"Optimal (1.0x): {100*np.mean(np.array(ratios)<=1+1e-9):.1f}% pairs")
    ax2.set_xlabel("Route Stretch $\\delta_T(u,v) / \\delta_G(u,v)$ (capped at 10x)")
    ax2.set_ylabel("Number of Satellite Pairs")
    ax2.set_title("B. MST Route Stretch Across All 9,900 Pairs")
    ax2.grid(True)
    ax2.legend(loc="upper right", fontsize=7.3)

    fig.tight_layout(pad=0.5)
    fig.savefig(os.path.join(OUT, "fig04_mst_vs_sp.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 5: Real Orbital Data (CelesTrak Iridium-NEXT + Altitude Distribution)
# ---------------------------------------------------------------------------
def make_fig05_tle_iridium():
    text, _ = fetch_tle_group("iridium-NEXT", use_network=False)
    recs, _ = parse_tle_text(text)
    tc = TLEConstellation(recs)
    snap = build_graph(tc.positions_eci(0.0), [s.sat_id for s in tc.satellites], LinkConfig(max_range_km=4500.0))
    tbl = tc.state_table(0.0)
    mst = prim_mst(snap.graph)

    # Also read bundled sample_tle.txt (125 sats across stations, iridium-NEXT, gps-ops)
    all_recs, _ = parse_tle_text(open(os.path.join(ROOT, "data", "sample_tle.txt")).read())
    all_tc = TLEConstellation(all_recs)
    all_df = all_tc.state_table(0.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.9), gridspec_kw={"width_ratios": [1.45, 1.0]})
    lon = tbl["longitude_deg"].to_numpy()
    lat = tbl["latitude_deg"].to_numpy()

    for idx, (u, v) in enumerate(snap.links):
        if abs(lon[u] - lon[v]) <= 180:
            ax1.plot([lon[u], lon[v]], [lat[u], lat[v]], color="#CBD5E1", lw=0.55,
                     label=f"LOS links (E={snap.graph.m})" if idx == 0 else None, zorder=1)
    for idx, (u, v, _) in enumerate(mst.edges):
        if abs(lon[u] - lon[v]) <= 180:
            ax1.plot([lon[u], lon[v]], [lat[u], lat[v]], color=CRIMSON, lw=1.35,
                     label=f"Prim MST ({mst.num_edges} edges, {mst.total_weight:,.0f} km)" if idx == 0 else None, zorder=3)
    ax1.scatter(lon, lat, s=18, color=NAVY, edgecolor="white", lw=0.4, zorder=5, label=f"Iridium-NEXT (V={snap.graph.n})")
    ax1.set_xlim(-185, 185); ax1.set_ylim(-92, 92)
    ax1.set_xlabel("Longitude (°)"); ax1.set_ylabel("Latitude (°)")
    ax1.set_title("A. SGP4-Propagated Iridium-NEXT Geometric Graph (R = 4,500 km)")
    ax1.grid(True)
    ax1.legend(loc="lower left", fontsize=7.0)

    # Panel B: Orbital shell comparison in bundled TLE dataset
    shells = {
        "Stations\n(LEO ~400 km)": all_df[all_df["altitude_km"] < 550]["altitude_km"],
        "Iridium-NEXT\n(LEO ~780 km)": all_df[(all_df["altitude_km"] >= 550) & (all_df["altitude_km"] < 2000)]["altitude_km"],
        "GPS Operational\n(MEO ~20,200 km)": all_df[all_df["altitude_km"] >= 2000]["altitude_km"],
    }
    names = list(shells.keys())
    counts = [len(v) for v in shells.values()]
    means = [float(v.mean()) for v in shells.values()]
    bars = ax2.bar(names, counts, color=[TEAL, NAVY, AMBER], width=0.52, edgecolor="#222222", lw=0.7)
    for b, c, mn in zip(bars, counts, means):
        ax2.text(b.get_x() + b.get_width() / 2, c + 2.2, f"n={c}\n({mn:,.0f} km)", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax2.set_ylim(0, max(counts) + 18)
    ax2.set_ylabel("Valid SGP4 Satellites")
    ax2.set_title("B. Bundled CelesTrak TLE Fallback Dataset (n = 125)")
    ax2.grid(True, axis="y")

    fig.tight_layout(pad=0.5)
    fig.savefig(os.path.join(OUT, "fig05_tle_iridium.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 6 & 7: MST and Shortest-Path Benchmark Curves
# ---------------------------------------------------------------------------
def make_fig06_07_benchmarks(summary: pd.DataFrame):
    styles = {
        "prim": ("Prim (Indexed Binary Heap)", NAVY, "o", "-"),
        "kruskal": ("Kruskal (Merge Sort + DSU)", CRIMSON, "s", "-"),
        "kruskal_timsort": ("Kruskal (Timsort + DSU)", AMBER, "^", "--"),
        "dijkstra": ("Dijkstra (Single-Source)", TEAL, "o", "-"),
        "dijkstra_apsp": ("Dijkstra x V (All-Pairs)", BLUE, "s", "-"),
        "floyd_warshall": ("Floyd-Warshall (Pure Python)", CRIMSON, "D", "-"),
        "floyd_warshall_numpy": ("Floyd-Warshall (NumPy DP)", SLATE, "^", "--"),
    }

    for fname, algos, suptitle in (
        ("fig06_mst_bench.png", ["prim", "kruskal", "kruskal_timsort"], "MST Execution Time"),
        ("fig07_sp_bench.png", ["dijkstra", "dijkstra_apsp", "floyd_warshall", "floyd_warshall_numpy"], "Shortest-Path Execution Time"),
    ):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.8))
        for ax, fam, title in ((ax1, "sparse", f"A. {suptitle} — Sparse Graphs (k <= 4)"),
                               (ax2, "dense", f"B. {suptitle} — Dense Graphs (Complete)")):
            for algo in algos:
                d = summary[(summary.algorithm == algo) & (summary.family == fam)].sort_values("V")
                if d.empty:
                    continue
                lbl, col, mk, ls = styles[algo]
                ax.errorbar(d.V, d.median_s * 1e3, yerr=d.std_s * 1e3, marker=mk, ms=5.0, lw=1.7,
                            ls=ls, capsize=2.5, color=col, label=lbl)
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.set_xlabel("Number of Satellites $V$ (log scale)")
            ax.set_ylabel("Median Execution Time, ms (log scale)")
            ax.set_title(title)
            ax.grid(True, which="both")
            ax.legend(loc="upper left")
        fig.tight_layout(pad=0.5)
        fig.savefig(os.path.join(OUT, fname), dpi=300, bbox_inches="tight")
        plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 8: Theoretical Complexity Fit (2x4 grid)
# ---------------------------------------------------------------------------
def make_fig08_theory_fit(summary: pd.DataFrame, fit: pd.DataFrame):
    core = [("prim", "Prim", NAVY), ("kruskal", "Kruskal", CRIMSON),
            ("dijkstra", "Dijkstra", TEAL), ("floyd_warshall", "Floyd-Warshall", BLUE)]
    fig, axes = plt.subplots(2, 4, figsize=(10.5, 5.1))
    for col_i, (algo, name, color) in enumerate(core):
        for row_i, fam in enumerate(("sparse", "dense")):
            ax = axes[row_i, col_i]
            d = summary[(summary.algorithm == algo) & (summary.family == fam)].sort_values("V")
            fr = fit[(fit.algorithm == algo) & (fit.family == fam)]
            c = float(fr.fitted_constant_s.iloc[0])
            r2 = float(fr.log_r2.iloc[0])
            slope = float(fr.loglog_slope_V_ge_100.iloc[0])
            pred = predicted_curve(algo, d.V.to_numpy(float), d.E.to_numpy(float), c)
            ax.plot(d.V, d.median_s * 1e3, "o", ms=5.0, color=color, label="Measured")
            ax.plot(d.V, pred * 1e3, "--", lw=1.4, color=DARK, label=f"$c\\cdot${COMPLEXITY_MODELS[algo][0]}")
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.grid(True, which="both")
            ax.set_title(f"{name} ({fam})\n$R^2={r2:.3f}$, slope$_{{V\\geq 100}}={slope:.2f}$", fontsize=8.0)
            if row_i == 1:
                ax.set_xlabel("$V$")
            if col_i == 0:
                ax.set_ylabel("Median time (ms)")
            ax.legend(loc="upper left", fontsize=6.4)
    fig.tight_layout(pad=0.45)
    fig.savefig(os.path.join(OUT, "fig08_theory_fit.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 9: Peak Traced Memory Consumption (tracemalloc)
# ---------------------------------------------------------------------------
def make_fig09_memory(summary: pd.DataFrame):
    algos = [
        ("prim", "Prim (Theta(V))", NAVY, "o", "-"),
        ("kruskal", "Kruskal MergeSort (Theta(E+V))", CRIMSON, "s", "-"),
        ("dijkstra", "Dijkstra 1-Source (Theta(V))", TEAL, "^", "-"),
        ("floyd_warshall", "Floyd-Warshall Pure (Theta(V^2))", BLUE, "D", "--"),
        ("floyd_warshall_numpy", "Floyd-Warshall NumPy (Theta(V^2))", AMBER, "v", ":"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.7))
    for ax, fam, title in ((ax1, "sparse", "A. Peak Traced Memory — Sparse Graphs"),
                           (ax2, "dense", "B. Peak Traced Memory — Dense Graphs")):
        for algo, lbl, col, mk, ls in algos:
            d = summary[(summary.algorithm == algo) & (summary.family == fam)].sort_values("V")
            if d.empty:
                continue
            ax.plot(d.V, d.peak_mem_kib, marker=mk, ms=4.8, lw=1.6, ls=ls, color=col, label=lbl)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("Number of Satellites $V$ (log scale)")
        ax.set_ylabel("Peak Allocated Memory, KiB (log scale)")
        ax.set_title(title)
        ax.grid(True, which="both")
        ax.legend(loc="upper left", fontsize=7.0)
    fig.tight_layout(pad=0.5)
    fig.savefig(os.path.join(OUT, "fig09_memory.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 10: Dynamic Network Resilience & Event Timeline
# ---------------------------------------------------------------------------
def make_fig10_resilience():
    rc = pd.read_csv(os.path.join(OUT, "resilience_curves.csv"))
    hist = pd.read_csv(os.path.join(OUT, "dynamic_history.csv"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.85))
    strat_style = {
        "random": ("Random failures", TEAL, "o", "-"),
        "degree": ("Targeted degree attack", AMBER, "s", "--"),
        "cut": ("Articulation-point attack (Tarjan)", CRIMSON, "D", "-."),
    }
    for strat, (lbl, col, mk, ls) in strat_style.items():
        d = rc[rc.strategy == strat]
        ax1.plot(100 * d.removed_fraction, 100 * d.reachable_pair_fraction,
                 marker=mk, ms=4.8, lw=1.8, ls=ls, color=col, label=lbl)
    ax1.set_xlabel("Satellites Removed (%)")
    ax1.set_ylabel("Reachable Satellite Pairs (%)")
    ax1.set_ylim(-2, 105)
    ax1.set_title("A. Resilience Under Progressive Satellite Failures (V = 100, k <= 4)")
    ax1.grid(True)
    ax1.legend(loc="lower left", fontsize=7.4)

    # Panel B: Dynamic operations timeline
    steps = hist["step"].to_numpy()
    ax2.plot(steps, hist["links"], "o-", color=NAVY, lw=1.8, ms=5, label="Active Links |E|")
    ax2.set_xlabel("Dynamic Simulation Event Step")
    ax2.set_ylabel("Active Communication Links |E|", color=NAVY)
    ax2.tick_params(axis="y", labelcolor=NAVY)
    ax2.set_xticks(steps)
    short_ops = ["Init", "+5m", "+10m", "Fail\nS03", "Fail\nS15", "Cut\nLink", "Rest.\nLink", "Rest.\nS03", "Rest.\nS15", "Range\n5.5k"]
    ax2.set_xticklabels(short_ops[:len(steps)], fontsize=6.8)
    ax2.grid(True)

    ax2b = ax2.twinx()
    ax2b.plot(steps, hist["msf_weight"] / 1000.0, "s--", color=CRIMSON, lw=1.6, ms=4.8, label="MST Weight (x10^3 km)")
    ax2b.set_ylabel("MST Total Weight (x10^3 km)", color=CRIMSON)
    ax2b.tick_params(axis="y", labelcolor=CRIMSON)
    ax2.set_title("B. Dynamic Re-Optimization Across Network Events")
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2b.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="lower right", fontsize=7.2)

    fig.tight_layout(pad=0.5)
    fig.savefig(os.path.join(OUT, "fig10_resilience_dynamics.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    summary = pd.read_csv(os.path.join(ROOT, "results", "benchmark_summary.csv"))
    fit = pd.read_csv(os.path.join(ROOT, "results", "complexity_fit.csv"))
    make_fig01_architecture()
    make_fig02_los_geometry()
    make_fig03_data_structures()
    make_fig04_mst_vs_sp()
    make_fig05_tle_iridium()
    make_fig06_07_benchmarks(summary)
    make_fig08_theory_fit(summary, fit)
    make_fig09_memory(summary)
    make_fig10_resilience()
    print("Generated all 10 publication figures in", OUT)

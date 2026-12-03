"""Generate true IEEE-dimensioned figures (exact 3.5 in single-column and 7.16 in double-column).

In authentic IEEE Transactions / Conference papers, figure text must render at
7.5-9 pt at final print size (never shrunk 2.5x from a 10-inch canvas into a
3.5-inch column). Every figure here is generated at its exact IEEE print width.
"""

from __future__ import annotations

import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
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

OUT = os.path.join(ROOT, "report", "assets", "ieee")
os.makedirs(OUT, exist_ok=True)

# IEEE print palette (high contrast in both color and grayscale print)
C_NAVY = "#003366"
C_RED = "#B22222"
C_TEAL = "#006D5B"
C_AMBER = "#A65E00"
C_SLATE = "#4A5568"
C_BLACK = "#111111"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Georgia"],
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.8,
    "axes.linewidth": 0.7,
    "axes.edgecolor": C_BLACK,
    "grid.color": "#D5D5D5",
    "grid.linestyle": ":",
    "grid.linewidth": 0.5,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def _save(fig, name: str):
    fig.savefig(os.path.join(OUT, name), dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig 1 (Double-column 7.16 x 2.65 in): System Architecture
# ---------------------------------------------------------------------------
def fig1_architecture():
    fig, ax = plt.subplots(figsize=(7.16, 2.95))
    ax.set_xlim(0, 10); ax.set_ylim(0, 4.35); ax.axis("off")

    def box(x, y, w, h, title, body, fc="#F8F9FA", ec=C_BLACK):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.04",
                                    facecolor=fc, edgecolor=ec, lw=0.8, zorder=3))
        ax.text(x + w/2, y + h*0.68, title, ha="center", va="center", fontsize=7.1, fontweight="bold", color=C_BLACK, zorder=4)
        ax.text(x + w/2, y + h*0.28, body, ha="center", va="center", fontsize=5.9, color="#333333", zorder=4, linespacing=1.18)

    def arr(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=4,head_width=2.3",
                                     color=C_BLACK, lw=0.8, zorder=5))

    # 3 cleanly spaced tiers; labels sit in right-aligned pill tags clear of vertical arrows
    tiers = [
        (0.08, 3.16, 9.84, 1.12, "TIER I: ORBITAL DATA & GEOMETRIC GRAPH ENGINE"),
        (0.08, 1.62, 9.84, 1.12, "TIER II: FROM-SCRATCH ALGORITHM CORE (ZERO LIBRARY SOLVERS)"),
        (0.08, 0.08, 9.84, 1.12, "TIER III: DYNAMIC SIMULATION, BENCHMARKING & VISUALIZATION"),
    ]
    for x, y, w, h, lbl in tiers:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.03",
                                    facecolor="#FCFCFC", edgecolor="#BDBDBD", lw=0.65, ls="--", zorder=1))
        ax.text(x + 0.14, y + h - 0.12, lbl, fontsize=5.9, fontweight="bold", color=C_SLATE, va="top",
                bbox=dict(boxstyle="square,pad=0.12", fc="#FCFCFC", ec="none"), zorder=6)

    box(0.22, 3.26, 2.25, 0.68, "Mode 1: Synthetic Walker", "10–500 sats, Keplerian ECI\nDelta / Star / Random shells", fc="#F0F4F8", ec=C_NAVY)
    box(2.68, 3.26, 2.30, 0.68, "Mode 2: CelesTrak TLE", "SGP4 (WGS-72), checksum\nvalidation, offline fallback", fc="#F0F4F8", ec=C_NAVY)
    box(5.20, 3.26, 2.20, 0.68, "LOS & Weight Builder", "R_max, Earth+80 km LOS,\nmutual k-NN, dist/delay/cost", fc="#F9F6F0", ec=C_AMBER)
    box(7.60, 3.26, 2.18, 0.68, "GraphSnapshot Core", "Adjacency List Theta(V+E)\nNon-negative w, iter. DFS", fc="#F9F6F0", ec=C_AMBER)

    box(0.22, 1.72, 2.25, 0.68, "Prim's MSF", "Indexed Binary Min-Heap\nO((V+E) log V), Theta(V)", fc="#F0F8F5", ec=C_TEAL)
    box(2.68, 1.72, 2.28, 0.68, "Kruskal's MSF", "Bottom-Up Merge Sort + DSU\nO(E log E), Theta(E+V)", fc="#F0F8F5", ec=C_TEAL)
    box(5.16, 1.72, 2.26, 0.68, "Dijkstra Shortest Path", "Single-Source & All-Pairs\nO((V+E) log V), early exit", fc="#F0F8F5", ec=C_TEAL)
    box(7.62, 1.72, 2.16, 0.68, "Floyd-Warshall & Tarjan", "V x V Matrix DP Theta(V^3)\nCut vertices & Bridges", fc="#F0F8F5", ec=C_TEAL)

    box(0.22, 0.18, 3.05, 0.68, "Dynamic & Failure Simulator", "Orbital stepping, node/link faults,\nrandom / degree / cut-vertex curves", fc="#F7F5FA", ec=C_SLATE)
    box(3.48, 0.18, 3.08, 0.68, "Reproducible Benchmark Suite", "perf_counter (GC off), tracemalloc,\nlog-space R^2 fit, 27 pytest checks", fc="#F7F5FA", ec=C_SLATE)
    box(6.76, 0.18, 3.02, 0.68, "Interactive Streamlit + Plotly UI", "3D orbital globe, 2D topology,\n7 monochrome research modules", fc="#F7F5FA", ec=C_SLATE)

    arr(2.47, 3.60, 2.68, 3.60)
    arr(4.98, 3.60, 5.20, 3.60)
    arr(7.40, 3.60, 7.60, 3.60)

    # Bus 1 sits cleanly in the gap between Tier I (y=3.16) and Tier II (y=2.74): bus at y=2.95
    ax.plot([8.69, 8.69], [3.26, 2.95], color=C_BLACK, lw=0.8, zorder=2)
    ax.plot([1.34, 8.69], [2.95, 2.95], color=C_BLACK, lw=0.8, zorder=2)
    for cx in (1.34, 3.82, 6.29, 8.69):
        arr(cx, 2.95, cx, 2.42)

    # Bus 2 sits cleanly in the gap between Tier II (y=1.62) and Tier III (y=1.20): bus at y=1.41
    ax.plot([1.34, 8.69], [1.41, 1.41], color=C_BLACK, lw=0.8, zorder=2)
    for cx in (1.34, 3.82, 6.29, 8.69):
        ax.plot([cx, cx], [1.72, 1.41], color=C_BLACK, lw=0.8, zorder=2)
    for cx in (1.74, 5.02, 8.27):
        arr(cx, 1.41, cx, 0.88)

    _save(fig, "fig1_arch.png")


# ---------------------------------------------------------------------------
# Fig 2 (Single-column 3.48 x 2.65 in): Earth-Limb LOS Geometry
# ---------------------------------------------------------------------------
def fig2_los():
    fig, ax = plt.subplots(figsize=(3.48, 2.70))
    ax.set_aspect("equal")
    Re, Ra, Ro = 6.371, 6.95, 8.70
    ax.add_patch(Circle((0, 0), Ro, fc="none", ec="#999999", lw=0.7, ls=":", zorder=1))
    ax.add_patch(Circle((0, 0), Re, fc="#E4EDF5", ec=C_NAVY, lw=1.1, zorder=2))
    ax.add_patch(Circle((0, 0), Ra, fc="none", ec=C_AMBER, lw=0.9, ls="--", zorder=3))
    ax.plot(0, 0, "ko", ms=3, zorder=5)
    ax.text(0.3, -0.9, "$O$", fontsize=7.5, fontweight="bold", color=C_NAVY)

    ang_r = math.radians(-135)
    ax.annotate("", xy=(Re*math.cos(ang_r), Re*math.sin(ang_r)), xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.8))
    ax.text(-5.2, -3.5, "$R_\\oplus=6371$ km", fontsize=6.6, color=C_NAVY, fontweight="bold")
    ang_a = math.radians(-42)
    ax.annotate("", xy=(Ra*math.cos(ang_a), Ra*math.sin(ang_a)), xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=0.8, ls="--"))
    ax.text(1.5, -5.2, "$R_\\oplus+h_{\\mathrm{atm}}$\n($6451$ km)", fontsize=6.4, color=C_AMBER)

    pts = {k: np.array([Ro*math.cos(math.radians(a)), Ro*math.sin(math.radians(a))])
           for k, a in (("u", 136), ("v", 68), ("w", 6))}
    offs = {"u": (-2.8, 0.7), "v": (0.4, 0.6), "w": (0.4, 0.5)}
    for k, p in pts.items():
        ax.plot(p[0], p[1], "o", ms=5.0, color=C_NAVY, mec="white", mew=0.6, zorder=6)
        ax.text(p[0]+offs[k][0], p[1]+offs[k][1], f"Sat ${k}$", fontsize=7.3, fontweight="bold")

    # Clear link
    ax.plot([pts["u"][0], pts["v"][0]], [pts["u"][1], pts["v"][1]], color=C_TEAL, lw=1.7, zorder=4, label="Clear LOS")
    # Occluded link
    ax.plot([pts["u"][0], pts["w"][0]], [pts["u"][1], pts["w"][1]], color=C_RED, lw=1.5, ls="--", zorder=4, label="Occluded")
    d = pts["w"] - pts["u"]
    s = np.clip(-np.dot(pts["u"], d) / np.dot(d, d), 0.0, 1.0)
    ps = pts["u"] + s * d
    ax.plot(ps[0], ps[1], "x", ms=6, mew=1.5, color=C_RED, zorder=6)
    ax.annotate("", xy=ps, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.9))
    ax.text(ps[0]+0.6, ps[1]+0.4, "$\\mathbf{p}(s^*)$\nblocked", fontsize=6.7, color=C_RED,
            bbox=dict(boxstyle="round,pad=0.2", fc="#FFF5F5", ec=C_RED, lw=0.5))

    ax.set_xlim(-10.2, 12.0); ax.set_ylim(-9.4, 10.6); ax.axis("off")
    ax.legend(loc="lower right", frameon=True, fontsize=6.8)
    _save(fig, "fig2_los.png")


# ---------------------------------------------------------------------------
# Fig 3 (Double-column 7.16 x 2.35 in): Custom Data Structures
# ---------------------------------------------------------------------------
def fig3_ds():
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.35))
    for ax in axes:
        ax.axis("off")

    ax = axes[0]; ax.set_xlim(0, 10); ax.set_ylim(0, 10)
    ax.set_title("(a) Adjacency List", fontsize=8.0, pad=2)
    for i, (u, nbrs) in enumerate([("0", "{1: 1820, 4: 2140}"), ("1", "{0: 1820, 2: 1950}"),
                                   ("2", "{1: 1950, 3: 2410}"), ("3", "{2: 2410, 4: 1760}")]):
        y = 7.7 - i * 2.0
        ax.add_patch(FancyBboxPatch((0.3, y), 1.9, 1.3, boxstyle="round,pad=0.05", fc="#EEF2F6", ec=C_NAVY, lw=0.8))
        ax.text(1.25, y+0.65, f"adj[{u}]", ha="center", va="center", fontsize=6.7, fontweight="bold")
        ax.add_patch(FancyArrowPatch((2.25, y+0.65), (3.1, y+0.65), arrowstyle="-|>,head_length=3.5,head_width=2", color=C_NAVY, lw=0.8))
        ax.add_patch(FancyBboxPatch((3.15, y), 6.5, 1.3, boxstyle="round,pad=0.05", fc="white", ec=C_SLATE, lw=0.7))
        ax.text(6.4, y+0.65, nbrs, ha="center", va="center", fontsize=6.5, family="monospace")
    ax.text(5.0, 0.4, "Space $\\Theta(V+E)$; lookup $O(1)$ avg", ha="center", fontsize=6.8, color=C_SLATE)

    ax = axes[1]; ax.set_xlim(0, 10); ax.set_ylim(0, 10)
    ax.set_title("(b) Indexed Binary Min-Heap", fontsize=8.0, pad=2)
    nodes = [(5.0, 8.2, "v=2\n1420"), (2.6, 5.7, "v=0\n1820"), (7.4, 5.7, "v=4\n2140"), (1.4, 3.2, "v=1\n2350"), (3.8, 3.2, "v=3\n2910")]
    for p, c in ((0,1),(0,2),(1,3),(1,4)):
        ax.plot([nodes[p][0], nodes[c][0]], [nodes[p][1], nodes[c][1]], color=C_SLATE, lw=0.9)
    for x, y, txt in nodes:
        ax.add_patch(Circle((x, y), 1.05, fc="#F0F8F5", ec=C_TEAL, lw=0.9, zorder=3))
        ax.text(x, y, txt, ha="center", va="center", fontsize=5.8, fontweight="bold", color=C_TEAL, zorder=4)
    ax.text(0.3, 1.6, "heap:[2,0,4,1,3]  pos:[1,3,0,4,2]", fontsize=6.2, family="monospace", color=C_RED)
    ax.text(5.0, 0.4, "push / pop / decrease_key: $O(\\log V)$", ha="center", fontsize=6.8, color=C_SLATE)

    ax = axes[2]; ax.set_xlim(0, 10); ax.set_ylim(0, 10)
    ax.set_title("(c) DSU Path Compression", fontsize=8.0, pad=2)
    ax.text(1.9, 9.2, "Before find(3)", ha="center", fontsize=6.5, color=C_SLATE)
    chain = [(1.9, 7.6, "0"), (1.9, 5.7, "1"), (1.9, 3.8, "2"), (1.9, 1.9, "3")]
    for i in range(3):
        ax.add_patch(FancyArrowPatch((1.9, chain[i+1][1]+0.6), (1.9, chain[i][1]-0.6), arrowstyle="-|>,head_length=3,head_width=2", color=C_SLATE, lw=0.8))
    for x, y, l in chain:
        ax.add_patch(Circle((x, y), 0.6, fc="#FFF7ED", ec=C_AMBER, lw=0.9, zorder=3))
        ax.text(x, y, l, ha="center", va="center", fontsize=7.0, fontweight="bold", zorder=4)
    ax.add_patch(FancyArrowPatch((3.1, 5.0), (4.8, 5.0), arrowstyle="-|>,head_length=4,head_width=2.5", color=C_RED, lw=1.1))
    ax.text(7.5, 9.2, "After find(3)", ha="center", fontsize=6.5, color=C_TEAL)
    root = (7.5, 7.4)
    for x, y, l in ((5.7, 3.7, "1"), (7.5, 3.7, "2"), (9.3, 3.7, "3")):
        ax.add_patch(FancyArrowPatch((x, y+0.62), (root[0], root[1]-0.68), arrowstyle="-|>,head_length=3,head_width=2", color=C_TEAL, lw=0.9))
        ax.add_patch(Circle((x, y), 0.6, fc="#F0F8F5", ec=C_TEAL, lw=0.9, zorder=3))
        ax.text(x, y, l, ha="center", va="center", fontsize=7.0, fontweight="bold", zorder=4)
    ax.add_patch(Circle(root, 0.72, fc="#EEF2F6", ec=C_NAVY, lw=1.0, zorder=3))
    ax.text(root[0], root[1], "0\ns=4", ha="center", va="center", fontsize=5.8, fontweight="bold", zorder=4)
    ax.text(5.0, 0.4, "Amortized find / union: $O(\\alpha(V))$", ha="center", fontsize=6.8, color=C_SLATE)

    fig.tight_layout(pad=0.25)
    _save(fig, "fig3_ds.png")


# ---------------------------------------------------------------------------
# Fig 4 (Double-column 7.16 x 2.60 in): MST vs Shortest-Path Route Stretch
# ---------------------------------------------------------------------------
def fig4_mst_stretch():
    m = generate_constellation(ConstellationConfig(num_satellites=100, altitude_km=550.0, inclination_deg=53.0, seed=42))
    snap = build_graph(m.positions_eci(0.0), [s.sat_id for s in m.satellites], LinkConfig(max_range_km=4000.0))
    tbl = m.state_table(0.0)
    g = snap.graph; mst = prim_mst(g); tree = Graph.from_edges(g.n, mst.edges)

    best_pair, best_ratio = (0, 50), 1.0
    ratios = []
    for s in range(g.n):
        df = dijkstra(g, s).dist; dt = dijkstra(tree, s).dist
        for t in range(g.n):
            if t != s and df[t] < INF and df[t] > 0:
                r = dt[t] / df[t]; ratios.append(r)
                if 4.0 <= r <= 12.0 and df[t] > 4000 and best_ratio == 1.0:
                    best_pair, best_ratio = (s, t), r
    s, t = best_pair
    sp_res = dijkstra(g, s); tr_res = dijkstra(tree, s)
    sp_path = sp_res.path_to(t); tr_path = tr_res.path_to(t)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.55), gridspec_kw={"width_ratios": [1.45, 1.0]})
    lon, lat = tbl["longitude_deg"].to_numpy(), tbl["latitude_deg"].to_numpy()

    def draw(pairs, color, lw, alpha=1.0, ls="-", lbl=None, z=2):
        first = True
        for u, v in pairs:
            if abs(lon[u] - lon[v]) > 180: continue
            ax1.plot([lon[u], lon[v]], [lat[u], lat[v]], color=color, lw=lw, alpha=alpha, ls=ls, label=lbl if first else None, zorder=z)
            first = False

    draw([(u, v) for (u, v) in snap.links], "#CBD5E1", 0.45, 0.75, lbl=f"Feasible ({g.m})", z=1)
    draw([(u, v) for u, v, _ in mst.edges], C_NAVY, 1.0, 0.85, lbl="Prim MST (99)", z=2)
    draw(list(zip(tr_path[:-1], tr_path[1:])), C_AMBER, 2.0, 0.95, ls="--", lbl=f"MST ({tr_res.dist[t]:,.0f} km)", z=4)
    draw(list(zip(sp_path[:-1], sp_path[1:])), C_RED, 2.1, 1.0, lbl=f"Dijkstra ({sp_res.dist[t]:,.0f} km)", z=5)
    ax1.scatter(lon, lat, s=9, color=C_NAVY, edgecolor="white", lw=0.3, zorder=6)
    ax1.scatter([lon[s], lon[t]], [lat[s], lat[t]], s=32, color=[C_TEAL, C_RED], edgecolor="black", lw=0.6, zorder=7)
    ax1.set_xlim(-185, 185); ax1.set_ylim(-64, 64)
    ax1.set_xlabel("Longitude (°)"); ax1.set_ylabel("Latitude (°)")
    ax1.set_title("(a) 100-Sat Walker-Delta: MST vs. Shortest Route")
    ax1.grid(True); ax1.legend(loc="lower left", fontsize=6.0, ncol=2)

    ax2.hist(np.clip(ratios, 1.0, 10.0), bins=28, color=C_NAVY, edgecolor="white", alpha=0.85)
    ax2.axvline(np.mean(ratios), color=C_RED, lw=1.4, ls="--", label=f"Mean = {np.mean(ratios):.2f}x")
    ax2.axvline(np.median(ratios), color=C_AMBER, lw=1.4, ls=":", label=f"Median = {np.median(ratios):.2f}x")
    ax2.axvline(1.0, color=C_TEAL, lw=1.2, label=f"Optimal: {100*np.mean(np.array(ratios)<=1+1e-9):.1f}%")
    ax2.set_xlabel("Route Stretch $\\delta_T(u,v)/\\delta_G(u,v)$ (capped 10x)")
    ax2.set_ylabel("Satellite Pairs")
    ax2.set_title("(b) Route Stretch Distribution (9,900 Pairs)")
    ax2.grid(True); ax2.legend(loc="upper right", fontsize=6.4)
    fig.tight_layout(pad=0.35)
    _save(fig, "fig4_stretch.png")


# ---------------------------------------------------------------------------
# Fig 5 (Single-column 3.48 x 2.25 in): Real CelesTrak Iridium-NEXT SGP4 Graph
# ---------------------------------------------------------------------------
def fig5_iridium_sc():
    text, _ = fetch_tle_group("iridium-NEXT", use_network=False)
    recs, _ = parse_tle_text(text)
    tc = TLEConstellation(recs)
    snap = build_graph(tc.positions_eci(0.0), [s.sat_id for s in tc.satellites], LinkConfig(max_range_km=4500.0))
    tbl = tc.state_table(0.0); mst = prim_mst(snap.graph)
    lon, lat = tbl["longitude_deg"].to_numpy(), tbl["latitude_deg"].to_numpy()

    fig, ax = plt.subplots(figsize=(3.48, 2.20))
    for i, (u, v) in enumerate(snap.links):
        if abs(lon[u] - lon[v]) <= 180:
            ax.plot([lon[u], lon[v]], [lat[u], lat[v]], color="#CBD5E1", lw=0.45, label=f"LOS links (E={snap.graph.m})" if i == 0 else None, zorder=1)
    for i, (u, v, _) in enumerate(mst.edges):
        if abs(lon[u] - lon[v]) <= 180:
            ax.plot([lon[u], lon[v]], [lat[u], lat[v]], color=C_RED, lw=1.05, label=f"Prim MST ({mst.total_weight:,.0f} km)" if i == 0 else None, zorder=3)
    ax.scatter(lon, lat, s=10, color=C_NAVY, ec="white", lw=0.3, zorder=5, label=f"Iridium-NEXT (V={snap.graph.n})")
    ax.set_xlim(-185, 185); ax.set_ylim(-92, 92)
    ax.set_xlabel("Longitude (°)"); ax.set_ylabel("Latitude (°)")
    ax.grid(True); ax.legend(loc="lower left", fontsize=6.0)
    fig.tight_layout(pad=0.25)
    _save(fig, "fig5_iridium.png")


# ---------------------------------------------------------------------------
# Fig 6 (Double-column 7.16 x 2.45 in): MST & Shortest-Path Timing (Sparse vs Dense)
# ---------------------------------------------------------------------------
def fig6_timing_mst_sp(summary: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.45))
    # Panel (a): MST Sparse & Dense
    ax = axes[0]
    for algo, lbl, col, mk in (("prim", "Prim (Heap)", C_NAVY, "o"),
                               ("kruskal", "Kruskal (MergeSort)", C_RED, "s"),
                               ("kruskal_timsort", "Kruskal (Timsort)", C_AMBER, "^")):
        for fam, ls in (("sparse", "-"), ("dense", "--")):
            d = summary[(summary.algorithm == algo) & (summary.family == fam)].sort_values("V")
            ax.errorbar(d.V, d.median_s*1e3, yerr=d.std_s*1e3, marker=mk, ms=3.8, lw=1.25, ls=ls, capsize=1.8,
                        color=col, label=f"{lbl} ({fam[0].upper()})")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(True, which="both")
    ax.set_xlabel("Satellites $V$"); ax.set_ylabel("Median Time (ms)")
    ax.set_title("(a) MST Scaling: Sparse (solid) vs. Dense (dashed)")
    ax.legend(loc="upper left", fontsize=5.8, ncol=1)

    # Panel (b): Shortest Paths Sparse & Dense
    ax = axes[1]
    for algo, lbl, col, mk in (("dijkstra", "Dijkstra 1-Src", C_TEAL, "o"),
                               ("dijkstra_apsp", "Dijkstra APSP", C_NAVY, "s"),
                               ("floyd_warshall", "FW Pure Python", C_RED, "D"),
                               ("floyd_warshall_numpy", "FW NumPy DP", C_SLATE, "^")):
        for fam, ls in (("sparse", "-"), ("dense", "--")):
            d = summary[(summary.algorithm == algo) & (summary.family == fam)].sort_values("V")
            ax.errorbar(d.V, d.median_s*1e3, yerr=d.std_s*1e3, marker=mk, ms=3.5, lw=1.2, ls=ls, capsize=1.6,
                        color=col, label=f"{lbl} ({fam[0].upper()})")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(True, which="both")
    ax.set_xlabel("Satellites $V$"); ax.set_ylabel("Median Time (ms)")
    ax.set_title("(b) Shortest-Path Scaling: Sparse (S) vs. Dense (D)")
    ax.legend(loc="upper left", fontsize=5.5, ncol=2)
    fig.tight_layout(pad=0.35)
    _save(fig, "fig6_timing.png")


# ---------------------------------------------------------------------------
# Fig 7 (Double-column 7.16 x 3.25 in): Theoretical Fit Grid (2 x 4)
# ---------------------------------------------------------------------------
def fig7_theory(summary: pd.DataFrame, fit: pd.DataFrame):
    core = [("prim", "Prim", C_NAVY), ("kruskal", "Kruskal", C_RED),
            ("dijkstra", "Dijkstra", C_TEAL), ("floyd_warshall", "Floyd–Warshall", C_AMBER)]
    fig, axes = plt.subplots(2, 4, figsize=(7.16, 3.25))
    for ci, (algo, name, col) in enumerate(core):
        for ri, fam in enumerate(("sparse", "dense")):
            ax = axes[ri, ci]
            d = summary[(summary.algorithm == algo) & (summary.family == fam)].sort_values("V")
            fr = fit[(fit.algorithm == algo) & (fit.family == fam)]
            c = float(fr.fitted_constant_s.iloc[0]); r2 = float(fr.log_r2.iloc[0])
            pred = predicted_curve(algo, d.V.to_numpy(float), d.E.to_numpy(float), c)
            ax.plot(d.V, d.median_s*1e3, "o", ms=3.6, color=col, label="Meas.")
            ax.plot(d.V, pred*1e3, "--", lw=1.1, color=C_BLACK, label="Fit")
            ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(True, which="both")
            ax.set_title(f"{name} ({fam[0].upper()})\n$R^2={r2:.3f}$", fontsize=7.0)
            if ri == 1: ax.set_xlabel("$V$", fontsize=7.2)
            if ci == 0: ax.set_ylabel("Time (ms)", fontsize=7.2)
            ax.tick_params(labelsize=6.4)
            if ci == 0 and ri == 0: ax.legend(loc="upper left", fontsize=6.0)
    fig.tight_layout(pad=0.35)
    _save(fig, "fig7_theory.png")


# ---------------------------------------------------------------------------
# Fig 8 (Single-column 3.48 x 2.25 in): Peak Memory (Dense, tracemalloc)
# ---------------------------------------------------------------------------
def fig8_memory_sc(summary: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(3.48, 2.20))
    for algo, lbl, col, mk, ls in (
        ("prim", "Prim $\\Theta(V)$", C_NAVY, "o", "-"),
        ("kruskal", "Kruskal $\\Theta(E+V)$", C_RED, "s", "-"),
        ("dijkstra", "Dijkstra 1-Src $\\Theta(V)$", C_TEAL, "^", "--"),
        ("floyd_warshall", "FW Pure $\\Theta(V^2)$", C_AMBER, "D", "-."),
        ("floyd_warshall_numpy", "FW NumPy $\\Theta(V^2)$", C_SLATE, "v", ":"),
    ):
        d = summary[(summary.algorithm == algo) & (summary.family == "dense")].sort_values("V")
        ax.plot(d.V, d.peak_mem_kib, marker=mk, ms=3.8, lw=1.35, ls=ls, color=col, label=lbl)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(True, which="both")
    ax.set_xlabel("Satellites $V$ (Dense Graphs)")
    ax.set_ylabel("Peak Memory, KiB (tracemalloc)")
    ax.legend(loc="upper left", fontsize=6.2)
    fig.tight_layout(pad=0.25)
    _save(fig, "fig8_memory.png")


# ---------------------------------------------------------------------------
# Fig 9 (Double-column 7.16 x 2.45 in): Resilience & Dynamic Event Timeline
# ---------------------------------------------------------------------------
def fig9_resilience():
    rc = pd.read_csv(os.path.join(ROOT, "report", "assets", "resilience_curves.csv"))
    hist = pd.read_csv(os.path.join(ROOT, "report", "assets", "dynamic_history.csv"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.45))

    for strat, lbl, col, mk, ls in (
        ("random", "Random failures", C_TEAL, "o", "-"),
        ("degree", "Degree-targeted attack", C_AMBER, "s", "--"),
        ("cut", "Articulation-point attack", C_RED, "D", "-."),
    ):
        d = rc[rc.strategy == strat]
        ax1.plot(100*d.removed_fraction, 100*d.reachable_pair_fraction, marker=mk, ms=3.8, lw=1.4, ls=ls, color=col, label=lbl)
    ax1.set_xlabel("Satellites Removed (%)"); ax1.set_ylabel("Reachable Pairs (%)")
    ax1.set_ylim(-2, 105); ax1.grid(True); ax1.legend(loc="lower left", fontsize=6.4)
    ax1.set_title("(a) Progressive Failure Resilience (V = 100, k ≤ 4)")

    steps = hist["step"].to_numpy()
    ax2.plot(steps, hist["links"], "o-", color=C_NAVY, lw=1.4, ms=3.8, label="Active Links |E|")
    ax2.set_xlabel("Dynamic Event Step"); ax2.set_ylabel("Links |E|", color=C_NAVY)
    ax2.tick_params(axis="y", labelcolor=C_NAVY)
    ax2.set_xticks(steps)
    ax2.set_xticklabels(["Init", "+5m", "+10m", "F-3", "F-15", "Cut", "R-L", "R-3", "R-15", "5.5k"][:len(steps)], fontsize=6.4)
    ax2.grid(True)
    ax2b = ax2.twinx()
    ax2b.plot(steps, hist["msf_weight"]/1000.0, "s--", color=C_RED, lw=1.3, ms=3.5, label="MST (×10³ km)")
    ax2b.set_ylabel("MST Weight (×10³ km)", color=C_RED)
    ax2b.tick_params(axis="y", labelcolor=C_RED)
    l1, lb1 = ax2.get_legend_handles_labels(); l2, lb2 = ax2b.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="lower right", fontsize=6.2)
    ax2.set_title("(b) Dynamic Re-Optimization Across Events")
    fig.tight_layout(pad=0.35)
    _save(fig, "fig9_resilience.png")


if __name__ == "__main__":
    summary = pd.read_csv(os.path.join(ROOT, "results", "benchmark_summary.csv"))
    fit = pd.read_csv(os.path.join(ROOT, "results", "complexity_fit.csv"))
    fig1_architecture()
    fig2_los()
    fig3_ds()
    fig4_mst_stretch()
    fig5_iridium_sc()
    fig6_timing_mst_sp(summary)
    fig7_theory(summary, fit)
    fig8_memory_sc(summary)
    fig9_resilience()
    print("Generated 9 exact-print-size IEEE figures in", OUT)

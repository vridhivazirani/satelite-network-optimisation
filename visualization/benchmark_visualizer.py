"""Benchmark plots: interactive (Plotly, for the app) and static (Matplotlib PNG)."""

from __future__ import annotations

import os
from typing import Iterable, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from benchmarking.complexity_analysis import ALGORITHM_LABELS, COMPLEXITY_MODELS, predicted_curve
from visualization import theme

COLORS = {
    "prim": "#FFFFFF",
    "kruskal": "#CFCFCF",
    "kruskal_timsort": "#9E9E9E",
    "dijkstra": "#FFFFFF",
    "dijkstra_apsp": "#CFCFCF",
    "floyd_warshall": "#A8A8A8",
    "floyd_warshall_numpy": "#757575",
}
DASH = {"sparse": "solid", "dense": "dash"}
MST_ALGOS = ["prim", "kruskal", "kruskal_timsort"]
SP_ALGOS = ["dijkstra", "dijkstra_apsp", "floyd_warshall", "floyd_warshall_numpy"]


def time_vs_size(summary: pd.DataFrame, algorithms: Iterable[str], families: Iterable[str] = ("sparse", "dense"), x: str = "V", log: bool = True, title: str = "") -> go.Figure:
    fig = go.Figure()
    for fam in families:
        for algo in algorithms:
            d = summary[(summary.algorithm == algo) & (summary.family == fam)].sort_values(x)
            if d.empty:
                continue
            fig.add_trace(
                go.Scatter(
                    x=d[x], y=d["median_s"] * 1e3,
                    error_y=dict(type="data", array=d["std_s"] * 1e3, visible=True, thickness=1),
                    mode="lines+markers", line=dict(color=COLORS.get(algo), dash=DASH.get(fam, "solid"), width=2),
                    marker=dict(size=7, symbol="circle" if fam == "sparse" else "diamond"),
                    name=f"{ALGORITHM_LABELS.get(algo, algo)} · {fam}",
                    hovertemplate=f"{algo} ({fam})<br>{x}=%{{x}}<br>median %{{y:.3f}} ms<extra></extra>",
                )
            )
    theme.base_layout(fig, title=title, height=460)
    fig.update_xaxes(title="vertices V" if x == "V" else "edges E", type="log" if log else "linear")
    fig.update_yaxes(title="median time (ms)", type="log" if log else "linear")
    return fig


def theory_overlay(summary: pd.DataFrame, fit: pd.DataFrame, algo: str, family: str) -> go.Figure:
    d = summary[(summary.algorithm == algo) & (summary.family == family)].sort_values("V")
    row = fit[(fit.algorithm == algo) & (fit.family == family)]
    fig = go.Figure()
    if d.empty or row.empty:
        return theme.base_layout(fig, title="no data", height=380)
    c = float(row.fitted_constant_s.iloc[0])
    pred = predicted_curve(algo, d.V.to_numpy(float), d.E.to_numpy(float), c)
    fig.add_trace(go.Scatter(x=d.V, y=d.median_s * 1e3, mode="markers", marker=dict(size=10, color=COLORS.get(algo)), name="measured median",
                             error_y=dict(type="data", array=d.std_s * 1e3)))
    fig.add_trace(go.Scatter(x=d.V, y=pred * 1e3, mode="lines", line=dict(color=theme.MUTED, dash="dot"), name=f"c · {COMPLEXITY_MODELS[algo][0]}"))
    theme.base_layout(fig, title=f"{ALGORITHM_LABELS[algo]} — {family} (R²(log) = {row.log_r2.iloc[0]:.3f})", height=380)
    fig.update_xaxes(type="log", title="V")
    fig.update_yaxes(type="log", title="time (ms)")
    return fig


def normalised_ratio(summary: pd.DataFrame, algorithms: Iterable[str], family: str) -> go.Figure:
    """time / f(V,E) — flat lines mean the model captures the growth."""
    fig = go.Figure()
    for algo in algorithms:
        d = summary[(summary.algorithm == algo) & (summary.family == family)].sort_values("V")
        if d.empty or algo not in COMPLEXITY_MODELS:
            continue
        f = COMPLEXITY_MODELS[algo][1]
        ratio = d.median_s.to_numpy() / np.array([f(v, e) for v, e in zip(d.V, d.E)])
        fig.add_trace(go.Scatter(x=d.V, y=ratio * 1e9, mode="lines+markers", line=dict(color=COLORS.get(algo)), name=ALGORITHM_LABELS[algo]))
    theme.base_layout(fig, title=f"Normalised cost t / f(V,E) — {family} graphs", height=380)
    fig.update_xaxes(type="log", title="V")
    fig.update_yaxes(type="log", title="ns per model unit")
    return fig


def mst_weight_comparison(checks: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for fam, sym in (("sparse", "circle"), ("dense", "diamond")):
        d = checks[checks.family == fam].sort_values("V")
        fig.add_trace(go.Bar(x=[f"{fam} V={v}" for v in d.V], y=d.prim_weight, name=f"Prim · {fam}", marker_color=COLORS["prim"]))
        fig.add_trace(go.Bar(x=[f"{fam} V={v}" for v in d.V], y=d.kruskal_weight, name=f"Kruskal · {fam}", marker_color=COLORS["kruskal"]))
    theme.base_layout(fig, title="Minimum spanning forest weight (km) — Prim vs Kruskal", height=400, barmode="group")
    fig.update_yaxes(type="log", title="total weight (km)")
    return fig


def memory_figure(summary: pd.DataFrame, family: str) -> go.Figure:
    fig = go.Figure()
    d0 = summary[summary.family == family]
    for algo in d0.algorithm.unique():
        d = d0[d0.algorithm == algo].sort_values("V")
        if d.peak_mem_kib.isna().all():
            continue
        fig.add_trace(go.Scatter(x=d.V, y=d.peak_mem_kib, mode="lines+markers", line=dict(color=COLORS.get(algo)), name=ALGORITHM_LABELS.get(algo, algo)))
    theme.base_layout(fig, title=f"Peak traced memory — {family} graphs", height=380)
    fig.update_xaxes(type="log", title="V")
    fig.update_yaxes(type="log", title="peak KiB (tracemalloc)")
    return fig


# ----------------------------------------------------------------- static PNG
def save_static_figures(summary: pd.DataFrame, fit: pd.DataFrame, out_dir: str) -> List[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    plt.rcParams.update({
        "figure.facecolor": "#000000", "axes.facecolor": "#080808", "axes.edgecolor": "#262626",
        "axes.labelcolor": "#F2F2F2", "xtick.color": "#8E8E8E", "ytick.color": "#8E8E8E", "text.color": "#F2F2F2",
        "grid.color": "#222222", "legend.facecolor": "#080808", "legend.edgecolor": "#262626", "font.size": 9,
    })
    paths = []

    def panel(ax, algos, fam, title):
        for algo in algos:
            d = summary[(summary.algorithm == algo) & (summary.family == fam)].sort_values("V")
            if d.empty:
                continue
            ax.errorbar(d.V, d.median_s * 1e3, yerr=d.std_s * 1e3, marker="o", ms=4, lw=1.5, capsize=2, color=COLORS[algo], label=ALGORITHM_LABELS[algo])
        ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(True, which="both", lw=0.4)
        ax.set_xlabel("vertices V"); ax.set_ylabel("median time (ms)"); ax.set_title(title)
        ax.legend(fontsize=7)

    for name, algos, label in (("mst_time.png", MST_ALGOS, "MST"), ("shortest_path_time.png", SP_ALGOS, "Shortest path")):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        panel(axes[0], algos, "sparse", f"{label} — sparse graphs")
        panel(axes[1], algos, "dense", f"{label} — dense graphs")
        fig.tight_layout(); p = os.path.join(out_dir, name); fig.savefig(p, dpi=140); plt.close(fig); paths.append(p)

    # Sparse vs dense for each core algorithm
    core = ["prim", "kruskal", "dijkstra", "floyd_warshall"]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    for ax, algo in zip(axes, core):
        for fam, ls in (("sparse", "-"), ("dense", "--")):
            d = summary[(summary.algorithm == algo) & (summary.family == fam)].sort_values("V")
            ax.plot(d.V, d.median_s * 1e3, ls, marker="o", ms=4, color=COLORS[algo], label=fam)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(True, which="both", lw=0.4)
        ax.set_title(ALGORITHM_LABELS[algo], fontsize=9); ax.set_xlabel("V"); ax.legend(fontsize=7)
    axes[0].set_ylabel("median time (ms)")
    fig.tight_layout(); p = os.path.join(out_dir, "sparse_vs_dense.png"); fig.savefig(p, dpi=140); plt.close(fig); paths.append(p)

    # Theory fit overlays
    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    for col, algo in enumerate(core):
        for row, fam in enumerate(("sparse", "dense")):
            ax = axes[row, col]
            d = summary[(summary.algorithm == algo) & (summary.family == fam)].sort_values("V")
            fr = fit[(fit.algorithm == algo) & (fit.family == fam)]
            if d.empty or fr.empty:
                ax.axis("off"); continue
            c = float(fr.fitted_constant_s.iloc[0])
            pred = predicted_curve(algo, d.V.to_numpy(float), d.E.to_numpy(float), c)
            ax.plot(d.V, d.median_s * 1e3, "o", color=COLORS[algo], label="measured")
            ax.plot(d.V, pred * 1e3, ":", color="#D7E3F4", label=f"c·{COMPLEXITY_MODELS[algo][0]}")
            ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(True, which="both", lw=0.4)
            ax.set_title(f"{algo} · {fam}  R²={fr.log_r2.iloc[0]:.3f}", fontsize=9); ax.legend(fontsize=7)
    fig.tight_layout(); p = os.path.join(out_dir, "theory_fit.png"); fig.savefig(p, dpi=140); plt.close(fig); paths.append(p)

    if "peak_mem_kib" in summary and summary.peak_mem_kib.notna().any():
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for ax, fam in zip(axes, ("sparse", "dense")):
            for algo in summary.algorithm.unique():
                d = summary[(summary.algorithm == algo) & (summary.family == fam)].sort_values("V")
                if not d.empty:
                    ax.plot(d.V, d.peak_mem_kib, marker="o", ms=3, color=COLORS.get(algo), label=ALGORITHM_LABELS.get(algo, algo))
            ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(True, which="both", lw=0.4)
            ax.set_title(f"Peak memory — {fam}"); ax.set_xlabel("V"); ax.set_ylabel("KiB"); ax.legend(fontsize=6)
        fig.tight_layout(); p = os.path.join(out_dir, "memory.png"); fig.savefig(p, dpi=140); plt.close(fig); paths.append(p)
    return paths

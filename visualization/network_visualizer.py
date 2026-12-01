"""2-D topology view of the communication graph (Plotly).

Layouts
-------
``geographic``  x = longitude, y = latitude of the sub-satellite point;
``force``       force-directed layout computed by NetworkX ``spring_layout``
                (NetworkX is used *only* for drawing coordinates here).

Edge weights are drawn as midpoint labels for small graphs and are always
available on hover.
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from simulation.graph_builder import GraphSnapshot
from visualization import theme

Pair = Tuple[int, int]


def _layout(snap: GraphSnapshot, table: pd.DataFrame, mode: str, seed: int = 7) -> np.ndarray:
    n_all = len(table)
    if mode == "force":
        import networkx as nx

        G = nx.Graph()
        G.add_nodes_from(range(n_all))
        G.add_edges_from(snap.global_edges())
        pos = nx.spring_layout(G, seed=seed, k=1.6 / max(np.sqrt(max(n_all, 1)), 1), iterations=60)
        return np.array([pos[i] for i in range(n_all)])
    return np.column_stack((table.longitude_deg.to_numpy(), table.latitude_deg.to_numpy()))


def topology_figure(
    snap: GraphSnapshot,
    table: pd.DataFrame,
    layout: str = "geographic",
    highlight_edges: Optional[Iterable[Pair]] = None,
    path: Optional[Sequence[int]] = None,
    source: Optional[int] = None,
    target: Optional[int] = None,
    selected: Optional[int] = None,
    failed: Optional[Set[int]] = None,
    show_weights: Optional[bool] = None,
    show_labels: Optional[bool] = None,
    height: int = 560,
) -> go.Figure:
    failed = failed or set()
    xy = _layout(snap, table, layout)
    unit = snap.unit
    hl = {(min(a, b), max(a, b)) for a, b in (highlight_edges or [])}
    path_pairs = {(min(a, b), max(a, b)) for a, b in zip(path[:-1], path[1:])} if path and len(path) > 1 else set()
    edges = []                               # (global a, global b, weight)
    for (u, v), attr in snap.links.items():
        a, b = snap.sat_pair(u, v)
        edges.append((a, b, attr.weight))
    n_edges = len(edges)
    if show_weights is None:
        show_weights = n_edges <= 120
    if show_labels is None:
        show_labels = len(table) <= 60

    fig = go.Figure()
    geo = layout == "geographic"

    def add(pairs, color, width, name):
        xs, ys = [], []
        for a, b, _ in pairs:
            if geo and abs(xy[a, 0] - xy[b, 0]) > 180:     # wraps the antimeridian
                continue
            xs += [xy[a, 0], xy[b, 0], None]
            ys += [xy[a, 1], xy[b, 1], None]
        if xs:
            fig.add_trace(go.Scattergl(x=xs, y=ys, mode="lines", line=dict(color=color, width=width), hoverinfo="skip", name=name))

    add([e for e in edges if (e[0], e[1]) not in hl and (e[0], e[1]) not in path_pairs], "rgba(255,255,255,0.25)", 1, f"links ({n_edges})")
    add([e for e in edges if (e[0], e[1]) in hl and (e[0], e[1]) not in path_pairs], theme.MST, 2.6, "MST / highlighted")
    add([e for e in edges if (e[0], e[1]) in path_pairs], theme.PATH, 4.5, "shortest route")

    # Edge midpoints carry the weight (hover always; text for small graphs).
    mids = [e for e in edges if not (geo and abs(xy[e[0], 0] - xy[e[1], 0]) > 180)]
    if mids:
        mx = [(xy[a, 0] + xy[b, 0]) / 2 for a, b, _ in mids]
        my = [(xy[a, 1] + xy[b, 1]) / 2 for a, b, _ in mids]
        fig.add_trace(
            go.Scatter(
                x=mx, y=my, mode="text+markers" if show_weights else "markers",
                marker=dict(size=6, color="rgba(0,0,0,0)"),
                text=[f"{w:.3g}" for *_, w in mids] if show_weights else None,
                textfont=dict(size=8, color=theme.MUTED, family=theme.MONO),
                hovertext=[f"{table.sat_id.iloc[a]} ↔ {table.sat_id.iloc[b]}<br>w = {w:.4g} {unit}" for a, b, w in mids],
                hoverinfo="text", showlegend=False,
            )
        )

    deg: Dict[int, int] = {}
    for a, b, _ in edges:
        deg[a] = deg.get(a, 0) + 1
        deg[b] = deg.get(b, 0) + 1
    act = [i for i in range(len(table)) if snap.active_mask[i]]
    fig.add_trace(
        go.Scatter(
            x=xy[act, 0], y=xy[act, 1], mode="markers+text" if show_labels else "markers",
            text=[table.sat_id.iloc[i] for i in act] if show_labels else None, textposition="top center",
            textfont=dict(size=9, color=theme.MUTED),
            marker=dict(size=[6 + min(deg.get(i, 0), 10) * 0.6 for i in act], color=theme.NODE, line=dict(color=theme.BG, width=1)),
            hovertext=[f"<b>{table.name.iloc[i]}</b><br>{table.sat_id.iloc[i]}<br>links: {deg.get(i, 0)}" for i in act],
            hoverinfo="text", name="active satellites",
        )
    )
    if failed:
        fl = sorted(failed)
        fig.add_trace(go.Scatter(x=xy[fl, 0], y=xy[fl, 1], mode="markers", marker=dict(size=10, color=theme.FAILED, symbol="x"), hovertext=[f"{table.sat_id.iloc[i]} (disabled)" for i in fl], hoverinfo="text", name="disabled"))
    for idx, color, name in ((source, theme.SOURCE, "source"), (target, theme.TARGET, "destination"), (selected, "#FFFFFF", "selected")):
        if idx is not None and 0 <= idx < len(table):
            fig.add_trace(go.Scatter(x=[xy[idx, 0]], y=[xy[idx, 1]], mode="markers+text", text=[table.sat_id.iloc[idx]], textposition="bottom center", textfont=dict(color=color, size=11), marker=dict(size=15, color=color, symbol="circle-open", line=dict(width=3)), hoverinfo="skip", name=name))

    theme.base_layout(fig, height=height)
    if geo:
        fig.update_xaxes(range=[-185, 185], dtick=30, title="longitude (°)")
        fig.update_yaxes(range=[-90, 90], dtick=30, title="latitude (°)", scaleanchor="x", scaleratio=1)
    else:
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)
    fig.update_layout(uirevision=f"topo-{layout}", legend=dict(orientation="h", y=1.02, x=0, yanchor="bottom"))
    return fig


def route_breakdown_figure(hops: pd.DataFrame, unit: str) -> go.Figure:
    """Bar chart of per-link costs along a route."""
    fig = go.Figure(go.Bar(x=hops["link"], y=hops["weight"], marker_color=theme.PATH, text=[f"{w:.3g}" for w in hops["weight"]], textposition="outside"))
    theme.base_layout(fig, height=300)
    fig.update_yaxes(title=f"link weight ({unit})")
    return fig

"""3-D orbital view and 2-D ground-track map of a communication graph."""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from core.constants import EARTH_RADIUS_KM
from simulation.geometry import ecef_to_latlon, eci_to_ecef
from simulation.graph_builder import GraphSnapshot
from visualization import theme

Pair = Tuple[int, int]


def _norm(edges: Optional[Iterable[Pair]]) -> Set[Pair]:
    return {(min(a, b), max(a, b)) for a, b in (edges or [])}


def _segments(points: np.ndarray, pairs: Sequence[Pair]):
    xs, ys, zs = [], [], []
    for a, b in pairs:
        xs += [points[a, 0], points[b, 0], None]
        ys += [points[a, 1], points[b, 1], None]
        zs += [points[a, 2], points[b, 2], None]
    return xs, ys, zs


def _earth_traces(radius: float = EARTH_RADIUS_KM) -> List[go.BaseTraceType]:
    u = np.linspace(0, 2 * np.pi, 72)
    v = np.linspace(0, np.pi, 36)
    x = radius * np.outer(np.cos(u), np.sin(v))
    y = radius * np.outer(np.sin(u), np.sin(v))
    z = radius * np.outer(np.ones_like(u), np.cos(v))
    traces: List[go.BaseTraceType] = [
        go.Surface(
            x=x, y=y, z=z,
            colorscale=[[0, "#0A0A0A"], [0.5, "#161616"], [1, "#0A0A0A"]],
            surfacecolor=z, showscale=False, opacity=1.0, hoverinfo="skip",
            lighting=dict(ambient=0.75, diffuse=0.4, specular=0.05), name="Earth",
        )
    ]
    gx, gy, gz = [], [], []
    r = radius * 1.002
    for lat in range(-60, 61, 30):                     # parallels
        t = np.linspace(0, 2 * np.pi, 90)
        la = np.radians(lat)
        gx += list(r * np.cos(la) * np.cos(t)) + [None]
        gy += list(r * np.cos(la) * np.sin(t)) + [None]
        gz += list(np.full_like(t, r * np.sin(la))) + [None]
    for lon in range(0, 360, 30):                       # meridians
        t = np.linspace(-np.pi / 2, np.pi / 2, 60)
        lo = np.radians(lon)
        gx += list(r * np.cos(t) * np.cos(lo)) + [None]
        gy += list(r * np.cos(t) * np.sin(lo)) + [None]
        gz += list(r * np.sin(t)) + [None]
    traces.append(go.Scatter3d(x=gx, y=gy, z=gz, mode="lines", line=dict(color="#2E2E2E", width=1), hoverinfo="skip", showlegend=False))
    return traces


def _hover(table: pd.DataFrame, degree: dict, failed: Set[int]) -> List[str]:
    out = []
    for row in table.itertuples(index=False):
        status = "DISABLED" if row.index in failed else "active"
        out.append(
            f"<b>{row.name}</b><br>{row.sat_id}<br>status: {status}<br>"
            f"alt {row.altitude_km:,.0f} km · inc {row.inclination_deg:.1f}°<br>"
            f"lat {row.latitude_deg:+.2f}° lon {row.longitude_deg:+.2f}°<br>"
            f"v {row.velocity_km_s:.2f} km/s · links {degree.get(row.index, 0)}"
        )
    return out


def globe_figure(
    snap: GraphSnapshot,
    table: pd.DataFrame,
    sidereal_angle: float,
    highlight_edges: Optional[Iterable[Pair]] = None,
    path: Optional[Sequence[int]] = None,
    source: Optional[int] = None,
    target: Optional[int] = None,
    selected: Optional[int] = None,
    failed: Optional[Set[int]] = None,
    show_links: bool = True,
    show_labels: bool = False,
    height: int = 640,
) -> go.Figure:
    """3-D Earth-fixed view. All indices are *global satellite indices*."""
    failed = failed or set()
    pts = eci_to_ecef(np.nan_to_num(snap.positions_km), sidereal_angle)
    all_edges = sorted(snap.global_edges())
    hl = _norm(highlight_edges)
    path_pairs = _norm(zip(path[:-1], path[1:])) if path and len(path) > 1 else set()
    degree = {}
    for a, b in all_edges:
        degree[a] = degree.get(a, 0) + 1
        degree[b] = degree.get(b, 0) + 1

    fig = go.Figure(_earth_traces())
    if show_links and all_edges:
        base = [e for e in all_edges if e not in hl and e not in path_pairs]
        x, y, z = _segments(pts, base)
        fig.add_trace(go.Scatter3d(x=x, y=y, z=z, mode="lines", line=dict(color="rgba(255,255,255,0.22)", width=1.5), hoverinfo="skip", name=f"links ({len(all_edges)})"))
    if hl:
        x, y, z = _segments(pts, sorted(hl - path_pairs))
        fig.add_trace(go.Scatter3d(x=x, y=y, z=z, mode="lines", line=dict(color=theme.MST, width=4), hoverinfo="skip", name=f"MST / highlighted ({len(hl)})"))
    if path_pairs:
        x, y, z = _segments(pts, sorted(path_pairs))
        fig.add_trace(go.Scatter3d(x=x, y=y, z=z, mode="lines", line=dict(color=theme.PATH, width=7), hoverinfo="skip", name="shortest route"))

    active_idx = [i for i in range(len(pts)) if snap.active_mask[i]]
    fail_idx = [i for i in range(len(pts)) if i in failed]
    hover = _hover(table, degree, failed)
    if active_idx:
        fig.add_trace(
            go.Scatter3d(
                x=pts[active_idx, 0], y=pts[active_idx, 1], z=pts[active_idx, 2],
                mode="markers+text" if show_labels else "markers",
                text=[table.sat_id.iloc[i] for i in active_idx] if show_labels else None,
                textfont=dict(size=9, color=theme.MUTED), textposition="top center",
                marker=dict(size=3.5 if len(active_idx) > 150 else 4.5, color=theme.NODE, line=dict(width=0)),
                hovertext=[hover[i] for i in active_idx], hoverinfo="text", name="active satellites",
            )
        )
    if fail_idx:
        fig.add_trace(go.Scatter3d(x=pts[fail_idx, 0], y=pts[fail_idx, 1], z=pts[fail_idx, 2], mode="markers", marker=dict(size=5, color=theme.FAILED, symbol="x"), hovertext=[hover[i] for i in fail_idx], hoverinfo="text", name="disabled"))
    for idx, color, name in ((source, theme.SOURCE, "source"), (target, theme.TARGET, "destination"), (selected, "#FFFFFF", "selected")):
        if idx is not None and 0 <= idx < len(pts):
            fig.add_trace(go.Scatter3d(x=[pts[idx, 0]], y=[pts[idx, 1]], z=[pts[idx, 2]], mode="markers+text", text=[table.sat_id.iloc[idx]], textposition="top center", textfont=dict(color=color, size=11), marker=dict(size=9, color=color, line=dict(color="#000", width=1)), hovertext=[hover[idx]], hoverinfo="text", name=name))

    rmax = float(np.nanmax(np.linalg.norm(pts, axis=1))) * 1.05 if len(pts) else EARTH_RADIUS_KM * 1.3
    axis = dict(visible=False, range=[-rmax, rmax], showbackground=False)
    fig.update_layout(
        scene=dict(xaxis=axis, yaxis=axis, zaxis=axis, aspectmode="cube", bgcolor="rgba(0,0,0,0)", camera=dict(eye=dict(x=1.35, y=1.0, z=0.6))),
        paper_bgcolor="rgba(0,0,0,0)", height=height, margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(bgcolor="rgba(0,0,0,0.75)", bordercolor=theme.GRID, borderwidth=1, font=dict(color=theme.TEXT, size=11), x=0.01, y=0.99),
        font=dict(family=theme.FONT, color=theme.TEXT),
        hoverlabel=dict(bgcolor="#0D0D0D", bordercolor=theme.ACCENT, font=dict(family=theme.MONO, size=11, color=theme.TEXT)),
        uirevision="globe",
    )
    return fig


def ground_map_figure(
    snap: GraphSnapshot,
    table: pd.DataFrame,
    highlight_edges: Optional[Iterable[Pair]] = None,
    path: Optional[Sequence[int]] = None,
    failed: Optional[Set[int]] = None,
    show_links: bool = True,
    height: int = 520,
) -> go.Figure:
    """Sub-satellite points on an equirectangular map (geodesic link arcs)."""
    failed = failed or set()
    lat, lon = table.latitude_deg.to_numpy(), table.longitude_deg.to_numpy()
    hl = _norm(highlight_edges)
    path_pairs = _norm(zip(path[:-1], path[1:])) if path and len(path) > 1 else set()
    fig = go.Figure()

    def add_edges(pairs, color, width, name):
        la, lo = [], []
        for a, b in pairs:
            la += [lat[a], lat[b], None]
            lo += [lon[a], lon[b], None]
        if la:
            fig.add_trace(go.Scattergeo(lat=la, lon=lo, mode="lines", line=dict(color=color, width=width), hoverinfo="skip", name=name))

    edges = sorted(snap.global_edges())
    if show_links:
        add_edges([e for e in edges if e not in hl and e not in path_pairs], "rgba(255,255,255,0.25)", 1, f"links ({len(edges)})")
    add_edges(sorted(hl - path_pairs), theme.MST, 2.5, "MST / highlighted")
    add_edges(sorted(path_pairs), theme.PATH, 4, "shortest route")
    act = [i for i in range(len(lat)) if snap.active_mask[i]]
    fig.add_trace(go.Scattergeo(lat=lat[act], lon=lon[act], mode="markers", marker=dict(size=5, color=theme.NODE), text=[f"{table.name.iloc[i]} ({table.sat_id.iloc[i]})" for i in act], hoverinfo="text", name="active satellites"))
    if failed:
        fl = sorted(failed)
        fig.add_trace(go.Scattergeo(lat=lat[fl], lon=lon[fl], mode="markers", marker=dict(size=7, color=theme.FAILED, symbol="x"), text=[table.sat_id.iloc[i] for i in fl], hoverinfo="text", name="disabled"))
    fig.update_geos(
        projection_type="equirectangular", showland=True, landcolor="#141414", showocean=True, oceancolor="#050505",
        showcoastlines=True, coastlinecolor="#3D3D3D", showcountries=False, lataxis=dict(showgrid=True, gridcolor=theme.GRID, dtick=30),
        lonaxis=dict(showgrid=True, gridcolor=theme.GRID, dtick=30), bgcolor="rgba(0,0,0,0)", showframe=False,
    )
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor="rgba(0,0,0,0)", font=dict(family=theme.FONT, color=theme.TEXT), legend=dict(bgcolor="rgba(0,0,0,0.75)", font=dict(color=theme.TEXT)), uirevision="map")
    return fig

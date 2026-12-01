"""Shared monochrome (black and white) palette and Plotly layout."""

from __future__ import annotations

import plotly.graph_objects as go

BG = "#000000"
PANEL = "#080808"
GRID = "#222222"
TEXT = "#F2F2F2"
MUTED = "#8E8E8E"
ACCENT = "#FFFFFF"      # primary / base highlight
NODE = "#E0E0E0"
MST = "#CFCFCF"         # light grey/white - MST edges
PATH = "#FFFFFF"        # bright white - shortest route
SOURCE = "#FFFFFF"
TARGET = "#BDBDBD"
FAILED = "#666666"
SEQUENCE = ["#FFFFFF", "#CCCCCC", "#9E9E9E", "#757575", "#E0E0E0", "#B0B0B0", "#888888", "#555555"]
FONT = "IBM Plex Sans, Inter, Segoe UI, Helvetica, Arial, sans-serif"
MONO = "JetBrains Mono, SFMono-Regular, Menlo, Consolas, monospace"


def base_layout(fig: go.Figure, title: str = "", height: int = 520, **kwargs) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=TEXT, family=FONT), x=0.01, xanchor="left") if title else None,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=PANEL,
        font=dict(family=FONT, color=TEXT, size=12),
        height=height,
        margin=dict(l=50, r=20, t=50 if title else 20, b=45),
        legend=dict(bgcolor="rgba(0,0,0,0.75)", bordercolor=GRID, borderwidth=1, font=dict(size=11)),
        hoverlabel=dict(bgcolor="#0D0D0D", bordercolor=ACCENT, font=dict(family=MONO, size=11, color=TEXT)),
        **kwargs,
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, tickfont=dict(color=MUTED))
    return fig

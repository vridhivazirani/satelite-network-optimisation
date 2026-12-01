"""Streamlit styling helpers: monochrome black-and-white CSS theme, header and KPI strip."""

from __future__ import annotations

import html
from typing import Iterable, Optional, Tuple

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, .stApp, [class*="css"], .stMarkdown, button, input, select, textarea {
  font-family: 'IBM Plex Sans', 'Segoe UI', Helvetica, Arial, sans-serif;
}
.stApp {
  background-color: #000000;
  background-image:
    linear-gradient(rgba(255,255,255,0.04) 1px, transparent 1px),
    linear-gradient(90deg, rgba(255,255,255,0.04) 1px, transparent 1px);
  background-size: 44px 44px;
}
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1560px; }
section[data-testid="stSidebar"] { background: #080808; border-right: 1px solid #262626; }
section[data-testid="stSidebar"] .block-container { padding-top: 1rem; }
h1, h2, h3, h4 { color: #FFFFFF; font-weight: 500; letter-spacing: 0.01em; }
code, .mono { font-family: 'JetBrains Mono', Menlo, monospace !important; color: #E5E5E5 !important; }

.app-header { display: flex; justify-content: space-between; align-items: flex-end;
  border-bottom: 1px solid #262626; padding-bottom: 10px; margin-bottom: 14px; }
.app-header .title { font-size: 1.32rem; font-weight: 500; color: #FFFFFF; }
.app-header .subtitle { font-size: 0.8rem; color: #8E8E8E; margin-top: 2px; }
.app-header .meta { font-family: 'JetBrains Mono', monospace; font-size: 0.72rem; color: #8E8E8E; text-align: right; line-height: 1.5; }
.app-header .meta b { color: #FFFFFF; font-weight: 500; }

.kpi-strip { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
  border: 1px solid #262626; border-radius: 4px; background: rgba(10,10,10,0.92); margin-bottom: 14px; }
.kpi { padding: 10px 14px 9px; border-right: 1px solid #262626; }
.kpi:last-child { border-right: none; }
.kpi .label { font-size: 0.64rem; letter-spacing: 0.1em; text-transform: uppercase; color: #8E8E8E; }
.kpi .value { font-family: 'JetBrains Mono', monospace; font-size: 1.18rem; color: #FFFFFF; margin-top: 2px; white-space: nowrap; }
.kpi .sub { font-size: 0.68rem; color: #707070; margin-top: 1px; }
.kpi .ok { color: #FFFFFF; } .kpi .warn { color: #BFBFBF; } .kpi .bad { color: #8C8C8C; text-decoration: underline; }

.section-title { font-size: 0.72rem; letter-spacing: 0.14em; text-transform: uppercase; color: #FFFFFF;
  border-bottom: 1px solid #262626; padding-bottom: 5px; margin: 16px 0 10px; }
.note { border-left: 2px solid #BDBDBD; padding: 7px 12px; color: #CCCCCC; font-size: 0.8rem;
  background: rgba(255,255,255,0.035); margin: 6px 0 10px; line-height: 1.45; }
.note.info { border-left-color: #FFFFFF; background: rgba(255,255,255,0.045); }
.note.bad { border-left-color: #888888; background: rgba(255,255,255,0.03); }
.route { font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; color: #F2F2F2; line-height: 1.8;
  background: rgba(10,10,10,0.95); border: 1px solid #262626; padding: 8px 12px; border-radius: 4px; word-break: break-word; }
.route .hop { color: #FFFFFF; font-weight: 600; }
.legend-chip { display: inline-block; width: 18px; height: 3px; margin: 0 6px 3px 12px; vertical-align: middle; }

div[data-testid="stMetric"] { background: rgba(10,10,10,0.92); border: 1px solid #262626; padding: 8px 12px; border-radius: 4px; }
div[data-testid="stMetricValue"] { font-family: 'JetBrains Mono', monospace; font-size: 1.15rem; color: #FFFFFF; }
div[data-testid="stMetricLabel"] p { font-size: 0.68rem; letter-spacing: 0.08em; text-transform: uppercase; color: #8E8E8E; }
.stButton > button { border: 1px solid #3A3A3A; background: #111111; color: #F2F2F2; border-radius: 3px; }
.stButton > button:hover { border-color: #FFFFFF; color: #FFFFFF; background: #1A1A1A; }
.stButton > button[kind="primary"] { background: #FFFFFF; border-color: #FFFFFF; color: #000000; font-weight: 600; }
.stButton > button[kind="primary"]:hover { background: #E0E0E0; border-color: #FFFFFF; color: #000000; }
div[data-testid="stExpander"] { border: 1px solid #262626; border-radius: 4px; background: rgba(10,10,10,0.75); }
div[data-testid="stDataFrame"] { border: 1px solid #262626; filter: grayscale(100%); }
section[data-testid="stSidebar"] div[role="radiogroup"] label { padding: 3px 0; }
/* Force Streamlit interactive controls (sliders, toggles, radios, alerts) into monochrome */
div[data-baseweb="slider"] * { filter: grayscale(100%); }
label[data-baseweb="checkbox"] * { filter: grayscale(100%); }
div[role="radiogroup"] * { filter: grayscale(100%); }
div[data-testid="stAlert"] { filter: grayscale(100%); }
</style>
"""


def header(title: str, subtitle: str, meta: Iterable[Tuple[str, str]]) -> str:
    meta_html = "<br>".join(f"{html.escape(k)} <b>{html.escape(v)}</b>" for k, v in meta)
    return (
        f'<div class="app-header"><div><div class="title">{html.escape(title)}</div>'
        f'<div class="subtitle">{html.escape(subtitle)}</div></div><div class="meta">{meta_html}</div></div>'
    )


def kpi_strip(items: Iterable[Tuple[str, str, Optional[str], Optional[str]]]) -> str:
    """items: (label, value, sub-text, css-class for value)."""
    cells = []
    for label, value, sub, cls in items:
        sub_html = f'<div class="sub">{html.escape(sub)}</div>' if sub else ""
        cells.append(
            f'<div class="kpi"><div class="label">{html.escape(label)}</div>'
            f'<div class="value {cls or ""}">{html.escape(value)}</div>{sub_html}</div>'
        )
    return f'<div class="kpi-strip">{"".join(cells)}</div>'


def section(title: str) -> str:
    return f'<div class="section-title">{html.escape(title)}</div>'


def note(text: str, kind: str = "") -> str:
    return f'<div class="note {kind}">{text}</div>'


def fmt(x: float, digits: int = 4) -> str:
    if x is None:
        return "—"
    try:
        if x != x:  # NaN
            return "—"
    except TypeError:
        return str(x)
    if x == float("inf"):
        return "∞"
    ax = abs(x)
    if ax >= 1e5:
        return f"{x:,.0f}"
    if ax >= 100:
        return f"{x:,.1f}"
    return f"{x:.{digits}g}"

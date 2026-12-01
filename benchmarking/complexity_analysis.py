"""Theoretical complexity models and fitting of empirical timings.

For each algorithm we take its asymptotic cost model f(V, E) and fit a single
constant c by least squares in **log space** on the measured median times t_i:

    log c* = (1/k) Σ (log t_i − log f_i),      predicted t̂_i = c* f_i

and report the coefficient of determination R² of log t̂ against log t. R² close
to 1 means the measured growth follows the model; the constant c absorbs
interpreter overhead, cache effects and machine speed, which asymptotic
notation deliberately ignores. Small inputs (V ≤ 25) are dominated by
constant per-call overhead, which lowers R²; the slope restricted to V ≥ 100
is therefore reported separately.

We also report the empirical log-log slope of time vs V within each graph
family: ≈1 for linear-ish O(V log V) behaviour on sparse graphs, ≈2 for
O(E log V) on dense graphs (E ∝ V²), ≈3 for Floyd-Warshall.
"""

from __future__ import annotations

import math
from typing import Callable, Dict

import numpy as np
import pandas as pd


def _lg(x: float) -> float:
    return math.log2(x) if x > 1 else 1.0


COMPLEXITY_MODELS: Dict[str, tuple] = {
    "prim": ("O((V+E) log V)", lambda V, E: (V + E) * _lg(V)),
    "kruskal": ("O(E log E)", lambda V, E: max(E, 1) * _lg(E) + V),
    "kruskal_timsort": ("O(E log E)", lambda V, E: max(E, 1) * _lg(E) + V),
    "dijkstra": ("O((V+E) log V)", lambda V, E: (V + E) * _lg(V)),
    "dijkstra_apsp": ("O(V (V+E) log V)", lambda V, E: V * (V + E) * _lg(V)),
    "floyd_warshall": ("Θ(V³)", lambda V, E: float(V) ** 3),
    "floyd_warshall_numpy": ("Θ(V³)", lambda V, E: float(V) ** 3),
}

ALGORITHM_LABELS = {
    "prim": "Prim (indexed binary heap)",
    "kruskal": "Kruskal (merge sort + DSU)",
    "kruskal_timsort": "Kruskal (Timsort + DSU)",
    "dijkstra": "Dijkstra single-source",
    "dijkstra_apsp": "Dijkstra × V (all pairs)",
    "floyd_warshall": "Floyd-Warshall (pure Python)",
    "floyd_warshall_numpy": "Floyd-Warshall (NumPy-vectorised)",
}


def fit_complexity(summary: pd.DataFrame) -> pd.DataFrame:
    """Fit c·f(V,E) per (algorithm, family) on median times."""
    rows = []
    for (algo, fam), grp in summary.groupby(["algorithm", "family"]):
        if algo not in COMPLEXITY_MODELS:
            continue
        label, f = COMPLEXITY_MODELS[algo]
        V = grp["V"].to_numpy(float)
        E = grp["E"].to_numpy(float)
        t = grp["median_s"].to_numpy(float)
        fx = np.array([f(v, e) for v, e in zip(V, E)])
        # Least squares in log space: log t = log c + log f  →  log c = mean(log t − log f).
        # This weights every input size equally (a linear-space fit would be
        # dominated by the largest V) and makes R² comparable across models.
        lt, lf = np.log(t), np.log(fx)
        c = float(np.exp(np.mean(lt - lf)))
        lp = np.log(c) + lf
        ss_res = float(((lt - lp) ** 2).sum())
        ss_tot = float(((lt - lt.mean()) ** 2).sum())
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")
        slope = float(np.polyfit(np.log(V), np.log(t), 1)[0]) if len(V) >= 2 else float("nan")
        big = grp["V"] >= 100
        slope_large = float(np.polyfit(np.log(V[big]), np.log(t[big]), 1)[0]) if big.sum() >= 2 else float("nan")
        rows.append(
            {
                "algorithm": algo,
                "family": fam,
                "model": label,
                "fitted_constant_s": c,
                "log_r2": r2,
                "loglog_slope_vs_V": slope,
                "loglog_slope_V_ge_100": slope_large,
                "points": len(V),
            }
        )
    return pd.DataFrame(rows)


def predicted_curve(algo: str, V: np.ndarray, E: np.ndarray, c: float) -> np.ndarray:
    _, f = COMPLEXITY_MODELS[algo]
    return np.array([c * f(v, e) for v, e in zip(V, E)])

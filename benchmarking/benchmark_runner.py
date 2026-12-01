"""Reproducible benchmark runner.

Usage::

    python -m benchmarking.benchmark_runner                 # full suite → results/
    python -m benchmarking.benchmark_runner --quick         # V ≤ 100, fewer trials
    python -m benchmarking.benchmark_runner --trials 7 --sizes 10 50 250

Methodology
-----------
* Graphs are generated **before** timing (see ``graph_generator``); only the
  algorithm call is inside the ``time.perf_counter()`` window.
* Every algorithm receives the *same* ``Graph`` object for a given (family, V).
* One untimed warm-up call precedes the timed trials.
* The cyclic garbage collector is disabled during each timed call so that a
  random GC pause is not attributed to one algorithm.
* Peak memory is measured in a **separate, untimed** run with ``tracemalloc``
  (tracing slows execution, so it must never overlap with timing).
* Correctness is cross-checked on every graph: Prim vs Kruskal forest weight,
  Dijkstra vs Floyd-Warshall distance matrices.
* Raw per-trial times, the summary and the complexity fit are written as CSV.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import statistics
import sys
import time
import tracemalloc
from datetime import datetime, timezone
from typing import Callable, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from algorithms.dijkstra import dijkstra, dijkstra_all_pairs
from algorithms.floyd_warshall import floyd_warshall, floyd_warshall_numpy
from algorithms.kruskal import kruskal_mst
from algorithms.prim import prim_mst
from algorithms.results import INF
from benchmarking.complexity_analysis import fit_complexity
from benchmarking.graph_generator import BENCHMARK_SIZES, FAMILIES, BenchmarkGraph, make_suite
from core.graph import Graph

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUT = os.path.join(ROOT, "results")

def _representative_source(g: Graph) -> int:
    """Return the lowest-index vertex in the largest connected component."""
    if g.n == 0:
        return 0
    comps = g.connected_components()
    largest = max(comps, key=len)
    return int(largest[0])


ALGORITHMS: Dict[str, Callable[[Graph], object]] = {
    "prim": prim_mst,
    "kruskal": kruskal_mst,
    "kruskal_timsort": lambda g: kruskal_mst(g, use_builtin_sort=True),
    "dijkstra": lambda g: dijkstra(g, _representative_source(g)),
    "dijkstra_apsp": dijkstra_all_pairs,
    "floyd_warshall": floyd_warshall,
    "floyd_warshall_numpy": floyd_warshall_numpy,
}

# Largest V per (algorithm, family) so the full suite finishes in minutes.
SIZE_CAPS = {
    ("dijkstra_apsp", "dense"): 250,
}
# Θ(V³)/APSP algorithms are run with fewer trials at large V (documented in CSV).
HEAVY = {"floyd_warshall", "dijkstra_apsp"}


def time_call(fn: Callable[[], object]) -> float:
    gc_was = gc.isenabled()
    gc.disable()
    try:
        t0 = time.perf_counter()
        fn()
        return time.perf_counter() - t0
    finally:
        if gc_was:
            gc.enable()


def peak_memory_bytes(fn: Callable[[], object]) -> int:
    gc.collect()
    tracemalloc.start()
    try:
        fn()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return int(peak)


def cross_check(bg: BenchmarkGraph, fw_limit: int = 500) -> Dict[str, object]:
    g = bg.graph
    p, k = prim_mst(g), kruskal_mst(g)
    mst_ok = math.isclose(p.total_weight, k.total_weight, rel_tol=1e-9, abs_tol=1e-9) and p.num_edges == k.num_edges
    sp_ok = None
    if g.n <= fw_limit and g.n > 0:
        fw = floyd_warshall_numpy(g)
        src = list(range(0, g.n, max(1, g.n // 20)))
        sp_ok = True
        for s in src:
            d = dijkstra(g, s).dist
            for t in range(g.n):
                a, b = d[t], fw.dist[s][t]
                if (a == INF) != (b == INF) or (a != INF and not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-6)):
                    sp_ok = False
                    break
    return {
        "prim_weight": p.total_weight,
        "kruskal_weight": k.total_weight,
        "mst_edges": p.num_edges,
        "components": p.num_components,
        "mst_match": mst_ok,
        "sp_match": sp_ok,
    }


def run_benchmarks(
    sizes: Iterable[int] = BENCHMARK_SIZES,
    families: Iterable[str] = FAMILIES,
    algorithms: Optional[Iterable[str]] = None,
    trials: int = 5,
    heavy_trials: int = 3,
    seed: int = 2024,
    measure_memory: bool = True,
    progress: Optional[Callable[[str], None]] = None,
):
    algos = list(algorithms or ALGORITHMS.keys())
    log = progress or (lambda msg: None)
    suite = make_suite(sizes, families, seed)
    raw_rows: List[dict] = []
    summary_rows: List[dict] = []
    checks: List[dict] = []

    for bg in suite:
        g = bg.graph
        V, E = g.n, g.m
        chk = cross_check(bg)
        chk.update({"family": bg.family, "V": V, "E": E})
        checks.append(chk)
        log(f"[{bg.family:6s} V={V:4d} E={E:6d}] MST match={chk['mst_match']} SP match={chk['sp_match']}")
        for algo in algos:
            cap = SIZE_CAPS.get((algo, bg.family))
            if cap is not None and V > cap:
                continue
            if algo == "dijkstra":
                src = _representative_source(g)
                fn = lambda g_, s=src: dijkstra(g_, s)
            else:
                fn = ALGORITHMS[algo]
            n_trials = heavy_trials if (algo in HEAVY and V >= 250) else trials
            fn(g)  # warm-up (untimed)
            times = [time_call(lambda: fn(g)) for _ in range(n_trials)]
            for i, t in enumerate(times):
                raw_rows.append({"family": bg.family, "V": V, "E": E, "algorithm": algo, "trial": i, "time_s": t})
            mem = peak_memory_bytes(lambda: fn(g)) if measure_memory else None
            summary_rows.append(
                {
                    "family": bg.family,
                    "V": V,
                    "E": E,
                    "density": g.density(),
                    "algorithm": algo,
                    "trials": n_trials,
                    "mean_s": statistics.fmean(times),
                    "median_s": statistics.median(times),
                    "std_s": statistics.stdev(times) if len(times) > 1 else 0.0,
                    "min_s": min(times),
                    "max_s": max(times),
                    "peak_mem_kib": (mem / 1024.0) if mem is not None else None,
                }
            )
            log(f"    {algo:22s} median {statistics.median(times) * 1e3:10.3f} ms  ({n_trials} trials)")

    raw = pd.DataFrame(raw_rows)
    summary = pd.DataFrame(summary_rows)
    fit = fit_complexity(summary)
    checks_df = pd.DataFrame(checks)
    return raw, summary, fit, checks_df


def environment_info(args: dict) -> dict:
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "numpy": np.__version__,
        "arguments": args,
    }


def save_results(out_dir: str, raw, summary, fit, checks, env: dict) -> None:
    os.makedirs(out_dir, exist_ok=True)
    raw.to_csv(os.path.join(out_dir, "benchmark_raw.csv"), index=False)
    summary.to_csv(os.path.join(out_dir, "benchmark_summary.csv"), index=False)
    fit.to_csv(os.path.join(out_dir, "complexity_fit.csv"), index=False)
    checks.to_csv(os.path.join(out_dir, "correctness_checks.csv"), index=False)
    with open(os.path.join(out_dir, "environment.json"), "w") as fh:
        json.dump(env, fh, indent=2)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sizes", type=int, nargs="+", default=list(BENCHMARK_SIZES))
    ap.add_argument("--families", nargs="+", default=list(FAMILIES), choices=list(FAMILIES))
    ap.add_argument("--algorithms", nargs="+", default=list(ALGORITHMS), choices=list(ALGORITHMS))
    ap.add_argument("--trials", type=int, default=7)
    ap.add_argument("--heavy-trials", type=int, default=3)
    ap.add_argument("--seed", type=int, default=2024)
    ap.add_argument("--no-memory", action="store_true")
    ap.add_argument("--quick", action="store_true", help="V ≤ 100 and 3 trials")
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args(argv)
    if args.quick:
        args.sizes = [s for s in args.sizes if s <= 100]
        args.trials = args.heavy_trials = 3

    t0 = time.perf_counter()
    raw, summary, fit, checks = run_benchmarks(
        args.sizes, args.families, args.algorithms, args.trials, args.heavy_trials, args.seed, not args.no_memory, progress=print
    )
    env = environment_info(vars(args))
    env["wall_time_s"] = round(time.perf_counter() - t0, 2)
    save_results(args.out, raw, summary, fit, checks, env)
    print(f"\nSaved CSV results to {args.out} (wall time {env['wall_time_s']} s)")
    if not checks["mst_match"].all() or (checks["sp_match"] == False).any():  # noqa: E712
        print("WARNING: correctness cross-check failed — inspect correctness_checks.csv")
    if not args.no_figures:
        from visualization.benchmark_visualizer import save_static_figures

        paths = save_static_figures(summary, fit, os.path.join(args.out, "figures"))
        print("Figures:", *paths, sep="\n  ")
    print(fit.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

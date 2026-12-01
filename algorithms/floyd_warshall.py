"""Floyd-Warshall all-pairs shortest paths (implemented from scratch).

Algorithm (dynamic programming over intermediate vertices)
----------------------------------------------------------
Let d_k[i][j] be the length of a shortest i → j path whose *intermediate*
vertices all lie in {0, …, k-1}. Then::

    d_0[i][j] = 0              if i = j
              = w(i, j)        if (i, j) ∈ E
              = ∞              otherwise
    d_{k+1}[i][j] = min( d_k[i][j],  d_k[i][k] + d_k[k][j] )

::

    FLOYD-WARSHALL(G):
        D ← V×V matrix initialised as d_0;  N[i][j] ← j if (i,j)∈E, i if i=j, NIL otherwise
        for k ← 0 to V−1:
            for i ← 0 to V−1:
                if D[i][k] = ∞: continue             ▷ row cannot improve
                for j ← 0 to V−1:
                    if D[i][k] + D[k][j] < D[i][j]:
                        D[i][j] ← D[i][k] + D[k][j]
                        N[i][j] ← N[i][k]            ▷ next hop goes toward k
        return D, N

Correctness follows by induction on k from the recurrence: a shortest path
using intermediates ≤ k either avoids k (first term) or visits k exactly once
(no negative cycles), splitting into two shortest sub-paths that use only
intermediates < k (second term). The in-place update is safe because row k
and column k do not change during iteration k (d[k][k] = 0).

Complexity: Θ(V³) time in **every** case (best = average = worst; the
``D[i][k] = ∞`` skip only helps on disconnected graphs), Θ(V²) space for the
distance and next-hop matrices. Unreachable pairs keep distance ∞.

Two implementations are provided:

* ``floyd_warshall``        - pure Python triple loop (the reference algorithm);
* ``floyd_warshall_numpy``  - the *same* recurrence where the inner two loops
  over (i, j) are executed as one vectorised NumPy operation per k. It is
  still our own implementation of the DP, merely with array arithmetic, and
  is used to reach V = 500 in benchmarks within reasonable time.
"""

from __future__ import annotations

from typing import List

import numpy as np

from algorithms.results import INF, AllPairsResult
from core.graph import Graph


def _init_matrices(graph: Graph):
    n = graph.n
    dist = [[INF] * n for _ in range(n)]
    nxt = [[-1] * n for _ in range(n)]
    for i in range(n):
        dist[i][i] = 0.0
        nxt[i][i] = i
    for u, nbrs in enumerate(graph.adjacency()):
        du, nu = dist[u], nxt[u]
        for v, w in nbrs.items():
            if w < du[v]:
                du[v] = w
                nu[v] = v
    return dist, nxt


def floyd_warshall(graph: Graph) -> AllPairsResult:
    n = graph.n
    dist, nxt = _init_matrices(graph)
    updates = 0
    for k in range(n):
        dk = dist[k]
        for i in range(n):
            di = dist[i]
            dik = di[k]
            if dik == INF:
                continue
            ni = nxt[i]
            nik = ni[k]
            for j in range(n):
                cand = dik + dk[j]
                if cand < di[j]:
                    di[j] = cand
                    ni[j] = nik
                    updates += 1
    return AllPairsResult(
        algorithm="Floyd-Warshall",
        dist=dist,
        nxt=nxt,
        operations={"relaxation_checks": n * n * n, "updates": updates},
    )


def floyd_warshall_numpy(graph: Graph) -> AllPairsResult:
    n = graph.n
    D = np.full((n, n), np.inf, dtype=np.float64)
    N = np.full((n, n), -1, dtype=np.int64)
    idx = np.arange(n)
    D[idx, idx] = 0.0
    N[idx, idx] = idx
    for u, nbrs in enumerate(graph.adjacency()):
        for v, w in nbrs.items():
            if w < D[u, v]:
                D[u, v] = w
                N[u, v] = v
    for k in range(n):
        cand = D[:, k : k + 1] + D[k : k + 1, :]     # (n,1) + (1,n) → (n,n)
        better = cand < D
        if better.any():
            D = np.where(better, cand, D)
            N = np.where(better, N[:, k : k + 1], N)
    dist: List[List[float]] = D.tolist()
    nxt: List[List[int]] = N.tolist()
    return AllPairsResult(
        algorithm="Floyd-Warshall (vectorised)",
        dist=dist,
        nxt=nxt,
        operations={"relaxation_checks": n * n * n},
    )

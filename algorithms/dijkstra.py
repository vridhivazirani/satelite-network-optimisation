"""Dijkstra's single-source shortest-path algorithm (implemented from scratch).

Algorithm
---------
::

    DIJKSTRA(G = (V, E), w ≥ 0, s [, t]):
        for each v in V: d[v] ← ∞; π[v] ← NIL
        d[s] ← 0; Q ← {s}                             ▷ indexed min-heap on d
        while Q ≠ ∅:
            u ← EXTRACT-MIN(Q); done[u] ← true
            if u = t: break                           ▷ optional early exit
            for each (v, w_uv) in Adj[u]:
                if not done[v] and d[u] + w_uv < d[v]:   ▷ RELAX(u, v)
                    d[v] ← d[u] + w_uv; π[v] ← u
                    INSERT-OR-DECREASE-KEY(Q, v, d[v])
        return d, π

Correctness (requires w ≥ 0): invariant — when u is extracted, d[u] = δ(s, u).
Suppose not and let u be the first vertex extracted with d[u] > δ(s, u).
Take a true shortest path s ⇝ x → y ⇝ u where y is the first vertex not yet
finalised. x was finalised correctly, so d[y] = δ(s, y) after relaxing (x, y).
Because weights are non-negative δ(s, y) ≤ δ(s, u) < d[u], hence d[y] < d[u]
and y would have been extracted before u — contradiction. Negative weights
break the inequality δ(s, y) ≤ δ(s, u), which is why the graph builder
rejects them.

Vertices never extracted keep d = ∞ and are reported **unreachable**.

Complexity with an indexed binary heap: O((V + E) log V) time, Θ(V) space.
"""

from __future__ import annotations

from typing import List, Optional

from algorithms.priority_queue import IndexedMinHeap
from algorithms.results import INF, AllPairsResult, ShortestPathResult
from core.graph import Graph


def dijkstra(graph: Graph, source: int, target: Optional[int] = None) -> ShortestPathResult:
    n = graph.n
    if not (0 <= source < n):
        raise IndexError(f"source {source} out of range")
    if target is not None and not (0 <= target < n):
        raise IndexError(f"target {target} out of range")
    adj = graph.adjacency()
    dist = [INF] * n
    pred = [-1] * n
    done = [False] * n
    heap = IndexedMinHeap(n)
    dist[source] = 0.0
    heap.push(source, 0.0)
    extracts = relaxations = 0

    while heap:
        u, du = heap.pop_min()
        extracts += 1
        done[u] = True
        if u == target:
            break
        for v, w in adj[u].items():
            if done[v]:
                continue
            nd = du + w
            if nd < dist[v]:
                dist[v] = nd
                pred[v] = u
                heap.push_or_decrease(v, nd)
                relaxations += 1

    if target is not None:
        # Distances of vertices not yet finalised are only upper bounds once we
        # stop early; hide them so callers cannot misuse them.
        for v in range(n):
            if not done[v]:
                dist[v] = INF
                pred[v] = -1

    return ShortestPathResult(
        algorithm="Dijkstra",
        source=source,
        dist=dist,
        pred=pred,
        operations={"extract_min": extracts, "successful_relaxations": relaxations},
    )


def dijkstra_all_pairs(graph: Graph) -> AllPairsResult:
    """Run Dijkstra from every vertex: O(V (V + E) log V).

    For sparse graphs (E = O(V)) this beats Floyd-Warshall's Θ(V³).
    """
    n = graph.n
    dist: List[List[float]] = []
    nxt: List[List[int]] = [[-1] * n for _ in range(n)]
    preds: List[List[int]] = []
    ops = 0
    for s in range(n):
        res = dijkstra(graph, s)
        dist.append(res.dist)
        preds.append(res.pred)
        ops += res.operations["successful_relaxations"]
        # next hop from s toward t = second vertex of the s → t path. Derive it
        # from predecessors in O(V) per source by walking each vertex up once.
        first = nxt[s]
        first[s] = s
        pred = res.pred
        for t in range(n):
            if t == s or res.dist[t] == INF or first[t] != -1:
                continue
            chain = []
            x = t
            while first[x] == -1 and pred[x] != s:
                chain.append(x)
                x = pred[x]
            hop = x if first[x] == -1 else first[x]
            if first[x] == -1:
                first[x] = x                 # pred[x] == s → x is its own hop
            for y in chain:
                first[y] = hop
    return AllPairsResult(
        algorithm="Dijkstra (all pairs)",
        dist=dist,
        nxt=nxt,
        operations={"successful_relaxations": ops},
        pred=preds,
    )

"""Prim's minimum spanning tree / forest algorithm (implemented from scratch).

Algorithm (one tree per connected component)
--------------------------------------------
::

    PRIM-FOREST(G = (V, E), w):
        for each v in V: key[v] ← ∞; parent[v] ← NIL; inTree[v] ← false
        F ← ∅
        for each s in V with inTree[s] = false:      ▷ new component
            key[s] ← 0; Q ← {s}                       ▷ indexed min-heap
            while Q ≠ ∅:
                u ← EXTRACT-MIN(Q); inTree[u] ← true
                if parent[u] ≠ NIL: F ← F ∪ {(parent[u], u)}
                for each (v, w_uv) in Adj[u]:
                    if not inTree[v] and w_uv < key[v]:
                        key[v] ← w_uv; parent[v] ← u
                        INSERT-OR-DECREASE-KEY(Q, v, w_uv)
        return F

Correctness: at every step the edge (parent[u], u) is a minimum-weight edge
crossing the cut (S, V∖S) restricted to the current component, where S is the
set of vertices already in the tree. By the **cut property** that edge belongs
to some MST, so the greedy choice never has to be undone. Restarting from an
unvisited vertex handles disconnected graphs, producing a minimum spanning
forest (one MST per component).

Complexity with an indexed binary heap: each vertex is extracted once
(V · O(log V)) and each edge causes at most one decrease-key in each direction
(2E · O(log V)) → **O((V + E) log V)** time, Θ(V) extra space plus the Θ(V+E)
adjacency list.
"""

from __future__ import annotations

from algorithms.priority_queue import IndexedMinHeap
from algorithms.results import INF, MSTResult
from core.graph import Graph


def prim_mst(graph: Graph) -> MSTResult:
    n = graph.n
    adj = graph.adjacency()
    key = [INF] * n
    parent = [-1] * n
    in_tree = [False] * n
    heap = IndexedMinHeap(n)
    edges = []
    total = 0.0
    components = 0
    extracts = decreases = scans = 0

    for s in range(n):
        if in_tree[s]:
            continue
        components += 1
        key[s] = 0.0
        heap.push(s, 0.0)
        while heap:
            u, ku = heap.pop_min()
            extracts += 1
            in_tree[u] = True
            p = parent[u]
            if p != -1:
                edges.append((p, u, ku) if p < u else (u, p, ku))
                total += ku
            for v, w in adj[u].items():
                scans += 1
                if not in_tree[v] and w < key[v]:
                    key[v] = w
                    parent[v] = u
                    heap.push_or_decrease(v, w)
                    decreases += 1

    return MSTResult(
        algorithm="Prim",
        edges=edges,
        total_weight=total,
        num_vertices=n,
        num_components=components,
        operations={"extract_min": extracts, "key_updates": decreases, "edge_scans": scans},
    )

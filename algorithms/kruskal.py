"""Kruskal's minimum spanning tree / forest algorithm (implemented from scratch).

Algorithm
---------
::

    KRUSKAL(G = (V, E), w):
        F ← ∅
        DSU ← MAKE-SET(v) for every v in V
        sort E by non-decreasing weight              ▷ our merge sort, stable
        for each (u, v, w) in sorted E:
            if FIND(u) ≠ FIND(v):                    ▷ no cycle is created
                F ← F ∪ {(u, v)}
                UNION(u, v)
                if |F| = |V| − 1: break              ▷ early exit (connected G)
        return F

Correctness: when Kruskal accepts edge (u, v), u and v lie in different trees
T_u and T_v of the current forest. Consider the cut (T_u, V∖T_u): every edge
processed earlier and crossing that cut would already have been accepted
(it joins different trees), so (u, v) is a minimum-weight edge crossing the
cut and, by the **cut property**, belongs to some MST. Rejected edges close a
cycle in which they are the heaviest edge (**cycle property**) and so can be
discarded. Without connectivity the algorithm naturally returns a minimum
spanning forest with V − c edges for c components.

Complexity: sorting dominates, O(E log E) = O(E log V) because E ≤ V². The
DSU phase costs O(E · α(V)). Space: Θ(E) for the sorted edge list plus Θ(V)
for the DSU.
"""

from __future__ import annotations

from algorithms.dsu import DisjointSetUnion
from algorithms.results import MSTResult
from algorithms.sorting import merge_sort
from core.graph import Graph


def kruskal_mst(graph: Graph, use_builtin_sort: bool = False) -> MSTResult:
    """Compute a minimum spanning forest.

    ``use_builtin_sort`` switches the sorting phase to Python's Timsort; it
    exists only for the benchmark that isolates sorting cost. The default uses
    the project's own merge sort.
    """
    n = graph.n
    edge_list = graph.edges()
    if use_builtin_sort:
        ordered = sorted(edge_list, key=lambda e: e[2])
    else:
        ordered = merge_sort(edge_list, key=lambda e: e[2])

    dsu = DisjointSetUnion(n)
    edges = []
    total = 0.0
    examined = 0
    target = n - 1
    for u, v, w in ordered:
        examined += 1
        if dsu.union(u, v):
            edges.append((u, v, w))
            total += w
            if len(edges) == target:
                break

    return MSTResult(
        algorithm="Kruskal",
        edges=edges,
        total_weight=total,
        num_vertices=n,
        num_components=dsu.components,
        operations={"edges_sorted": len(edge_list), "edges_examined": examined},
    )

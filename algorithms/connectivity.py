"""Graph connectivity analysis: articulation points and bridges (from scratch).

These identify *single points of failure* in a communication graph:

* an **articulation point** (cut vertex) is a satellite whose failure
  increases the number of connected components;
* a **bridge** (cut edge) is a link whose removal disconnects the network.

Both are found with Tarjan's low-link DFS in O(V + E) time. The DFS is
iterative to avoid Python's recursion limit on large constellations.

    low[u] = min( disc[u],
                  disc[w] for back edges (u, w),
                  low[c]  for DFS-tree children c )
    u (non-root) is a cut vertex  ⇔  ∃ child c with low[c] ≥ disc[u]
    root is a cut vertex          ⇔  it has ≥ 2 DFS children
    tree edge (u, c) is a bridge  ⇔  low[c] > disc[u]
"""

from __future__ import annotations

from typing import List, Set, Tuple

from core.graph import Graph


def articulation_points_and_bridges(graph: Graph) -> Tuple[Set[int], List[Tuple[int, int]]]:
    n = graph.n
    adj = [list(nbrs.keys()) for nbrs in graph.adjacency()]
    disc = [-1] * n
    low = [0] * n
    parent = [-1] * n
    cut: Set[int] = set()
    bridges: List[Tuple[int, int]] = []
    timer = 0

    for root in range(n):
        if disc[root] != -1:
            continue
        disc[root] = low[root] = timer
        timer += 1
        root_children = 0
        stack = [(root, 0)]               # (vertex, next neighbour index)
        while stack:
            u, i = stack[-1]
            if i < len(adj[u]):
                stack[-1] = (u, i + 1)
                v = adj[u][i]
                if disc[v] == -1:
                    parent[v] = u
                    disc[v] = low[v] = timer
                    timer += 1
                    if u == root:
                        root_children += 1
                    stack.append((v, 0))
                elif v != parent[u]:
                    if disc[v] < low[u]:
                        low[u] = disc[v]
            else:
                stack.pop()
                p = parent[u]
                if p != -1:
                    if low[u] < low[p]:
                        low[p] = low[u]
                    if low[u] > disc[p]:
                        bridges.append((min(p, u), max(p, u)))
                    if p != root and low[u] >= disc[p]:
                        cut.add(p)
        if root_children >= 2:
            cut.add(root)
    return cut, bridges

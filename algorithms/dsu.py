"""Disjoint Set Union (Union-Find) with path compression and union by size.

With both heuristics, a sequence of m operations on n elements runs in
O(m · α(n)) time, where α is the inverse Ackermann function (α(n) ≤ 4 for any
physically realisable n). Space is Θ(n).

``find`` is iterative (two-pass path compression) so that it cannot hit
Python's recursion limit on long chains.
"""

from __future__ import annotations

from typing import List


class DisjointSetUnion:
    __slots__ = ("parent", "size", "components")

    def __init__(self, n: int) -> None:
        if n < 0:
            raise ValueError("n must be non-negative")
        self.parent: List[int] = list(range(n))
        self.size: List[int] = [1] * n
        self.components: int = n

    def find(self, x: int) -> int:
        parent = self.parent
        root = x
        while parent[root] != root:          # pass 1: locate the root
            root = parent[root]
        while parent[x] != root:             # pass 2: compress the path
            parent[x], x = root, parent[x]
        return root

    def union(self, a: int, b: int) -> bool:
        """Merge the sets containing ``a`` and ``b``.

        Returns ``False`` if they were already in the same set (i.e. adding
        the edge {a, b} would close a cycle), ``True`` otherwise.
        """
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.size[ra] < self.size[rb]:     # union by size: attach smaller
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        self.components -= 1
        return True

    def connected(self, a: int, b: int) -> bool:
        return self.find(a) == self.find(b)

    def set_size(self, x: int) -> int:
        return self.size[self.find(x)]

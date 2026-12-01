"""Merge sort used by Kruskal's algorithm.

Implemented from scratch so that Kruskal's O(E log E) sorting phase is part of
our own code rather than delegated to the interpreter's Timsort. The sort is
*stable*, which makes Kruskal deterministic for equal-weight edges (ties are
broken by the original (u, v) order of the edge list).

Bottom-up (iterative) formulation: Θ(n log n) time in every case and Θ(n)
auxiliary space.
"""

from __future__ import annotations

from typing import Callable, List, Sequence, TypeVar

T = TypeVar("T")


def merge_sort(items: Sequence[T], key: Callable[[T], float]) -> List[T]:
    n = len(items)
    if n <= 1:
        return list(items)
    keys = [key(x) for x in items]
    src = list(range(n))            # sort indices, compare via precomputed keys
    dst = [0] * n
    width = 1
    while width < n:
        for lo in range(0, n, 2 * width):
            mid = min(lo + width, n)
            hi = min(lo + 2 * width, n)
            i, j, k = lo, mid, lo
            while i < mid and j < hi:
                if keys[src[j]] < keys[src[i]]:   # strict '<' keeps stability
                    dst[k] = src[j]
                    j += 1
                else:
                    dst[k] = src[i]
                    i += 1
                k += 1
            while i < mid:
                dst[k] = src[i]
                i += 1
                k += 1
            while j < hi:
                dst[k] = src[j]
                j += 1
                k += 1
        src, dst = dst, src
        width *= 2
    return [items[i] for i in src]

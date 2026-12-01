"""Indexed binary min-heap (priority queue) implemented from scratch.

Both Prim's and Dijkstra's algorithms need a priority queue keyed by vertex
with a *decrease-key* operation. Python's ``heapq`` does not provide
decrease-key, so we implement an **indexed binary heap**:

* ``heap``  - array of vertex ids laid out as a complete binary tree;
* ``key``   - current priority of each vertex;
* ``pos``   - position of each vertex inside ``heap`` (-1 when absent).

Operations and costs (``k`` = number of items in the heap, at most V):

=================  ===========
push               O(log k)
pop_min            O(log k)
decrease_key       O(log k)
contains / peek    O(1)
=================  ===========

Because each vertex is in the heap at most once, the heap never exceeds V
entries, which yields the textbook O((V + E) log V) bound for Prim/Dijkstra.
"""

from __future__ import annotations

from typing import List, Tuple


class IndexedMinHeap:
    __slots__ = ("heap", "key", "pos")

    def __init__(self, capacity: int) -> None:
        self.heap: List[int] = []
        self.key: List[float] = [float("inf")] * capacity
        self.pos: List[int] = [-1] * capacity

    def __len__(self) -> int:
        return len(self.heap)

    def __bool__(self) -> bool:
        return bool(self.heap)

    def contains(self, item: int) -> bool:
        return self.pos[item] != -1

    def peek(self) -> Tuple[int, float]:
        if not self.heap:
            raise IndexError("peek from empty heap")
        top = self.heap[0]
        return top, self.key[top]

    # ---------------------------------------------------------------- sifting
    def _sift_up(self, i: int) -> None:
        heap, key, pos = self.heap, self.key, self.pos
        item = heap[i]
        k = key[item]
        while i > 0:
            parent = (i - 1) >> 1
            p_item = heap[parent]
            if key[p_item] <= k:
                break
            heap[i] = p_item
            pos[p_item] = i
            i = parent
        heap[i] = item
        pos[item] = i

    def _sift_down(self, i: int) -> None:
        heap, key, pos = self.heap, self.key, self.pos
        n = len(heap)
        item = heap[i]
        k = key[item]
        while True:
            child = 2 * i + 1
            if child >= n:
                break
            right = child + 1
            if right < n and key[heap[right]] < key[heap[child]]:
                child = right
            c_item = heap[child]
            if key[c_item] >= k:
                break
            heap[i] = c_item
            pos[c_item] = i
            i = child
        heap[i] = item
        pos[item] = i

    # ------------------------------------------------------------- operations
    def push(self, item: int, priority: float) -> None:
        if self.pos[item] != -1:
            raise KeyError(f"item {item} already in heap; use decrease_key")
        self.key[item] = priority
        self.heap.append(item)
        self.pos[item] = len(self.heap) - 1
        self._sift_up(len(self.heap) - 1)

    def decrease_key(self, item: int, priority: float) -> None:
        if self.pos[item] == -1:
            raise KeyError(f"item {item} not in heap")
        if priority > self.key[item]:
            raise ValueError("new priority is larger than current priority")
        self.key[item] = priority
        self._sift_up(self.pos[item])

    def push_or_decrease(self, item: int, priority: float) -> bool:
        """Insert ``item`` or lower its key. Returns True if the heap changed."""
        if self.pos[item] == -1:
            self.push(item, priority)
            return True
        if priority < self.key[item]:
            self.key[item] = priority
            self._sift_up(self.pos[item])
            return True
        return False

    def pop_min(self) -> Tuple[int, float]:
        heap = self.heap
        if not heap:
            raise IndexError("pop from empty heap")
        top = heap[0]
        last = heap.pop()
        self.pos[top] = -1
        if heap:
            heap[0] = last
            self.pos[last] = 0
            self._sift_down(0)
        return top, self.key[top]

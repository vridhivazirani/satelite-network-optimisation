"""Unit tests for Kruskal's algorithm, Disjoint Set Union, and merge sort."""

from __future__ import annotations

import math
import random

import networkx as nx
import pytest

from algorithms.dsu import DisjointSetUnion
from algorithms.kruskal import kruskal_mst
from algorithms.prim import prim_mst
from algorithms.sorting import merge_sort
from core.graph import Graph


def test_dsu_path_compression_and_union_by_size():
    with pytest.raises(ValueError):
        DisjointSetUnion(-1)
    dsu = DisjointSetUnion(6)
    assert dsu.components == 6
    assert dsu.union(0, 1)
    assert dsu.union(1, 2)
    assert not dsu.union(0, 2)  # already connected
    assert dsu.connected(0, 2)
    assert not dsu.connected(0, 3)
    assert dsu.set_size(0) == 3
    assert dsu.components == 4


def test_merge_sort_stability_and_correctness():
    items = [(3, "a"), (1, "b"), (2, "c"), (1, "d"), (3, "e"), (0, "f")]
    out = merge_sort(items, key=lambda x: x[0])
    assert out == [(0, "f"), (1, "b"), (1, "d"), (2, "c"), (3, "a"), (3, "e")]
    assert merge_sort([], key=lambda x: x) == []
    assert merge_sort([42], key=lambda x: x) == [42]


def test_kruskal_empty_and_single_node():
    assert kruskal_mst(Graph(0)).total_weight == 0.0
    assert kruskal_mst(Graph(0)).num_edges == 0
    g1 = Graph(1)
    r1 = kruskal_mst(g1)
    assert r1.total_weight == 0.0
    assert r1.num_edges == 0
    assert r1.num_components == 1


def test_kruskal_disconnected_forest():
    g = Graph.from_edges(5, [(0, 1, 2.0), (1, 2, 1.0), (0, 2, 5.0), (3, 4, 7.0)])
    res = kruskal_mst(g)
    assert res.num_components == 2
    assert res.num_edges == 3
    assert math.isclose(res.total_weight, 10.0)
    assert res.edge_set() == {(1, 2), (0, 1), (3, 4)}


def test_kruskal_equal_and_zero_weights():
    g = Graph.from_edges(
        5,
        [
            (0, 1, 0.0),
            (1, 2, 3.0),
            (2, 3, 3.0),
            (3, 0, 3.0),
            (3, 4, 0.0),
        ],
    )
    k = kruskal_mst(g)
    p = prim_mst(g)
    assert k.num_edges == 4
    assert math.isclose(k.total_weight, 6.0)
    assert math.isclose(k.total_weight, p.total_weight)


def test_kruskal_cross_validation_with_prim_and_timsort():
    rng = random.Random(202)
    for _ in range(50):
        n = rng.randint(2, 40)
        g = Graph(n)
        for _ in range(rng.randint(0, n * 4)):
            u, v = rng.randrange(n), rng.randrange(n)
            if u != v:
                g.add_edge(u, v, rng.choice([0.0, 1.0, 2.0, 2.0, rng.random() * 50]))
        k1 = kruskal_mst(g, use_builtin_sort=False)
        k2 = kruskal_mst(g, use_builtin_sort=True)
        p = prim_mst(g)
        assert k1.edge_set() == k2.edge_set()  # both sorts are stable
        assert math.isclose(k1.total_weight, p.total_weight, rel_tol=1e-9, abs_tol=1e-9)

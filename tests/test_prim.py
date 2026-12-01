"""Unit tests for Prim's Minimum Spanning Tree / Forest algorithm."""

from __future__ import annotations

import math
import random

import networkx as nx
import pytest

from algorithms.kruskal import kruskal_mst
from algorithms.prim import prim_mst
from algorithms.priority_queue import IndexedMinHeap
from core.graph import Graph


def test_indexed_min_heap_operations():
    h = IndexedMinHeap(6)
    assert len(h) == 0 and not h
    h.push(3, 10.0)
    h.push(1, 5.0)
    h.push(4, 8.0)
    assert h.contains(3) and not h.contains(0)
    assert h.peek() == (1, 5.0)
    h.decrease_key(3, 2.0)
    assert h.peek() == (3, 2.0)
    with pytest.raises(ValueError):
        h.decrease_key(3, 9.0)
    with pytest.raises(KeyError):
        h.push(3, 1.0)
    assert h.pop_min() == (3, 2.0)
    assert h.pop_min() == (1, 5.0)
    assert h.pop_min() == (4, 8.0)
    with pytest.raises(IndexError):
        h.pop_min()


def test_prim_empty_graph():
    g = Graph(0)
    res = prim_mst(g)
    assert res.total_weight == 0.0
    assert res.num_edges == 0
    assert res.num_vertices == 0
    assert res.num_components == 0
    assert res.is_spanning_tree


def test_prim_single_node_graph():
    g = Graph(1, ["SAT-0"])
    res = prim_mst(g)
    assert res.total_weight == 0.0
    assert res.num_edges == 0
    assert res.num_vertices == 1
    assert res.num_components == 1
    assert res.is_spanning_tree


def test_prim_disconnected_graph_forest():
    # 6 vertices, 3 components: {0,1,2}, {3,4}, {5}
    g = Graph.from_edges(
        6,
        [
            (0, 1, 4.0),
            (1, 2, 3.0),
            (0, 2, 10.0),
            (3, 4, 2.5),
        ],
    )
    res = prim_mst(g)
    assert res.num_components == 3
    assert not res.is_spanning_tree
    assert res.num_edges == 6 - 3
    assert math.isclose(res.total_weight, 4.0 + 3.0 + 2.5)
    assert res.edge_set() == {(0, 1), (1, 2), (3, 4)}


def test_prim_multiple_mst_solutions_and_equal_weights():
    # 4-cycle with all edge weights = 5.0 -> 4 distinct spanning trees of weight 15.0
    g = Graph.from_edges(4, [(0, 1, 5.0), (1, 2, 5.0), (2, 3, 5.0), (0, 3, 5.0)])
    p = prim_mst(g)
    k = kruskal_mst(g)
    assert p.num_edges == 3
    assert math.isclose(p.total_weight, 15.0)
    assert math.isclose(p.total_weight, k.total_weight)


def test_prim_zero_weight_edges():
    g = Graph.from_edges(4, [(0, 1, 0.0), (1, 2, 0.0), (2, 3, 0.0), (0, 3, 5.0)])
    res = prim_mst(g)
    assert res.num_edges == 3
    assert res.total_weight == 0.0


def test_prim_matches_kruskal_and_networkx_on_random_graphs():
    rng = random.Random(101)
    for _ in range(60):
        n = rng.randint(1, 35)
        g = Graph(n)
        for _ in range(rng.randint(0, n * 3)):
            u, v = rng.randrange(n), rng.randrange(n)
            if u != v:
                w = rng.choice([0.0, 1.0, 1.0, 2.5, rng.uniform(0.1, 100.0)])
                g.add_edge(u, v, w)
        p = prim_mst(g)
        k = kruskal_mst(g)
        G = nx.Graph()
        G.add_nodes_from(range(n))
        G.add_weighted_edges_from(g.edges())
        ref = sum(d["weight"] for *_, d in nx.minimum_spanning_edges(G, data=True))
        assert math.isclose(p.total_weight, k.total_weight, rel_tol=1e-9, abs_tol=1e-9)
        assert math.isclose(p.total_weight, ref, rel_tol=1e-9, abs_tol=1e-9)
        assert p.num_edges == k.num_edges == n - nx.number_connected_components(G)

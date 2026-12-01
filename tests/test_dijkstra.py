"""Unit tests for Dijkstra's shortest-path algorithm."""

from __future__ import annotations

import math
import random

import networkx as nx
import pytest

from algorithms.dijkstra import dijkstra, dijkstra_all_pairs
from algorithms.floyd_warshall import floyd_warshall
from algorithms.results import INF
from core.graph import Graph


def test_dijkstra_invalid_source_or_target():
    g = Graph(3)
    with pytest.raises(IndexError):
        dijkstra(g, -1)
    with pytest.raises(IndexError):
        dijkstra(g, 3)
    with pytest.raises(IndexError):
        dijkstra(g, 0, 5)


def test_dijkstra_single_node():
    g = Graph(1)
    res = dijkstra(g, 0)
    assert res.dist == [0.0]
    assert res.path_to(0) == [0]
    assert res.num_reachable() == 1


def test_dijkstra_unreachable_destinations_and_disconnected_graph():
    g = Graph.from_edges(5, [(0, 1, 2.0), (1, 2, 3.0), (3, 4, 1.0)])
    res = dijkstra(g, 0)
    assert res.reachable(2)
    assert not res.reachable(3)
    assert not res.reachable(4)
    assert res.dist[2] == 5.0
    assert res.dist[3] == INF
    assert res.path_to(2) == [0, 1, 2]
    assert res.path_to(3) is None
    assert res.num_reachable() == 3


def test_dijkstra_zero_and_equal_weight_edges():
    g = Graph.from_edges(
        4,
        [
            (0, 1, 0.0),
            (1, 2, 0.0),
            (2, 3, 2.0),
            (0, 3, 2.0),
        ],
    )
    res = dijkstra(g, 0)
    assert res.dist[3] == 2.0
    path = res.path_to(3)
    assert path is not None and path[0] == 0 and path[-1] == 3
    assert math.isclose(sum(g.weight(a, b) for a, b in zip(path, path[1:])), 2.0)


def test_dijkstra_early_exit_target_matches_full_run():
    g = Graph.from_edges(
        5,
        [(0, 1, 1.5), (1, 2, 2.0), (0, 2, 10.0), (2, 3, 1.0), (3, 4, 4.0)],
    )
    full = dijkstra(g, 0)
    for t in range(5):
        early = dijkstra(g, 0, target=t)
        assert math.isclose(early.dist[t], full.dist[t])
        assert early.path_to(t) == full.path_to(t)


def test_dijkstra_cross_validation_with_floyd_warshall_and_networkx():
    rng = random.Random(303)
    for _ in range(40):
        n = rng.randint(1, 25)
        g = Graph(n)
        for _ in range(rng.randint(0, n * 3)):
            u, v = rng.randrange(n), rng.randrange(n)
            if u != v:
                g.add_edge(u, v, rng.choice([0.0, 1.0, 2.0, rng.uniform(0.5, 30.0)]))
        fw = floyd_warshall(g)
        ap = dijkstra_all_pairs(g)
        G = nx.Graph()
        G.add_nodes_from(range(n))
        G.add_weighted_edges_from(g.edges())
        for s in range(n):
            d = dijkstra(g, s)
            ref = nx.single_source_dijkstra_path_length(G, s)
            for t in range(n):
                r = ref.get(t, INF)
                assert (r == INF and d.dist[t] == INF) or math.isclose(d.dist[t], r, rel_tol=1e-9, abs_tol=1e-9)
                assert (r == INF and fw.dist[s][t] == INF) or math.isclose(fw.dist[s][t], r, rel_tol=1e-9, abs_tol=1e-9)
                assert (r == INF and ap.dist[s][t] == INF) or math.isclose(ap.dist[s][t], r, rel_tol=1e-9, abs_tol=1e-9)
                p = d.path_to(t)
                p_ap = ap.path(s, t)
                if r == INF:
                    assert p is None and p_ap is None
                else:
                    assert p[0] == s and p[-1] == t
                    assert p_ap[0] == s and p_ap[-1] == t
                    assert math.isclose(sum(g.weight(a, b) for a, b in zip(p, p[1:])), r, rel_tol=1e-9, abs_tol=1e-9)
                    assert math.isclose(sum(g.weight(a, b) for a, b in zip(p_ap, p_ap[1:])), r, rel_tol=1e-9, abs_tol=1e-9)

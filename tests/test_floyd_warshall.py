"""Unit tests for Floyd-Warshall all-pairs shortest-path algorithm."""

from __future__ import annotations

import math
import random

from algorithms.dijkstra import dijkstra
from algorithms.floyd_warshall import floyd_warshall, floyd_warshall_numpy
from algorithms.results import INF
from core.graph import Graph


def test_floyd_warshall_empty_and_single_node():
    r0 = floyd_warshall(Graph(0))
    assert r0.n == 0 and r0.reachable_pairs() == 0
    r1 = floyd_warshall(Graph(1))
    assert r1.dist == [[0.0]]
    assert r1.path(0, 0) == [0]
    assert r1.reachable_pairs() == 0


def test_floyd_warshall_disconnected_and_unreachable_routes():
    g = Graph.from_edges(4, [(0, 1, 3.0), (2, 3, 4.0)])
    fw = floyd_warshall(g)
    fn = floyd_warshall_numpy(g)
    for res in (fw, fn):
        assert res.dist[0][1] == 3.0
        assert res.dist[2][3] == 4.0
        assert res.dist[0][2] == INF
        assert res.path(0, 1) == [0, 1]
        assert res.path(0, 2) is None
        assert res.reachable_pairs() == 4  # (0,1),(1,0),(2,3),(3,2)


def test_floyd_warshall_pure_and_numpy_agree_with_dijkstra():
    rng = random.Random(404)
    for _ in range(30):
        n = rng.randint(2, 22)
        g = Graph(n)
        for _ in range(rng.randint(0, n * 3)):
            u, v = rng.randrange(n), rng.randrange(n)
            if u != v:
                g.add_edge(u, v, rng.choice([0.0, 1.0, 2.5, rng.uniform(0.1, 20.0)]))
        fw = floyd_warshall(g)
        fn = floyd_warshall_numpy(g)
        assert fw.reachable_pairs() == fn.reachable_pairs()
        for s in range(n):
            d = dijkstra(g, s)
            for t in range(n):
                a, b, c = d.dist[t], fw.dist[s][t], fn.dist[s][t]
                if a == INF:
                    assert b == INF and c == INF
                    assert fw.path(s, t) is None and fn.path(s, t) is None
                else:
                    assert math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
                    assert math.isclose(a, c, rel_tol=1e-9, abs_tol=1e-9)
                    for res in (fw, fn):
                        route = res.path(s, t)
                        assert route is not None and route[0] == s and route[-1] == t
                        w = sum(g.weight(u, v) for u, v in zip(route, route[1:]))
                        assert math.isclose(w, a, rel_tol=1e-9, abs_tol=1e-9)

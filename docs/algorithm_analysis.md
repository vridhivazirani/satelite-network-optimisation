# Theoretical & Mathematical Algorithm Analysis

This document presents the formal problem formulation, mathematical graph representation, pseudocode, asymptotic time/space complexity, best/average/worst-case behavior, and correctness proofs for all algorithms implemented from scratch in this project.

---

## 1. Problem Definition & Mathematical Graph Representation

At any simulation instant $t$, the active satellite constellation is modeled as a simple, finite, undirected weighted graph:

$$G(t) = (V(t), E(t), w_t)$$

* **Vertices $V(t) = \{0, 1, \dots, n-1\}$**: Active satellites with valid orbital position vectors $\mathbf{r}_u(t) \in \mathbb{R}^3$ in the Earth-Centered Inertial (ECI) frame (units: $\text{km}$).
* **Edges $E(t) \subseteq \{\{u, v\} \mid u, v \in V(t), u \neq v\}$**: Feasible inter-satellite communication links satisfying:
  1. **Range constraint**: $d(u, v) = \|\mathbf{r}_u(t) - \mathbf{r}_v(t)\|_2 \le R_{\max}$.
  2. **Geometric line-of-sight constraint** (when enabled):
     $$\min_{s \in [0, 1]} \|(1 - s)\mathbf{r}_u(t) + s\mathbf{r}_v(t)\|_2 \ge R_\oplus + h_{\text{atm}}$$
     where $R_\oplus = 6371.0\text{ km}$ is Earth's mean radius and $h_{\text{atm}} = 80.0\text{ km}$ is the atmospheric grazing margin.
  3. **Terminal degree constraint** (when enabled, $k_{\max} > 0$): $\{u, v\}$ is retained only if $v$ is among the $k_{\max}$ nearest feasible neighbors of $u$ **and** $u$ is among the $k_{\max}$ nearest feasible neighbors of $v$.
  4. **Operational availability**: Neither satellite nor link $\{u, v\}$ is disabled.
* **Weight function $w_t : E(t) \to \mathbb{R}_{\ge 0}$**: One of three configurable non-negative models:
  1. **Euclidean distance** ($\text{km}$):
     $$w_{\text{dist}}(u, v) = d(u, v)$$
  2. **One-way vacuum propagation delay lower bound** ($\text{ms}$):
     $$w_{\text{delay}}(u, v) = \frac{d(u, v)}{c} \times 10^3, \quad c = 299\,792.458\text{ km/s}$$
  3. **Composite simulated communication cost** (dimensionless):
     $$w_{\text{cost}}(u, v) = \alpha \frac{d(u, v)}{R_{\max}} + (1 - \alpha)\bigl(-\ln \rho(u, v)\bigr), \quad \alpha \in [0, 1]$$
     where $\rho(u, v) = h_u h_v \bigl(1 - \beta (d(u, v)/R_{\max})^2\bigr) \in (0, 1]$ is a simulated link reliability factor combining terminal health factors $h_u, h_v \in (0, 1]$ and distance degradation $\beta \in [0, 1)$. Because $-\ln \rho \ge 0$ is additive along a path, minimizing $\sum (-\ln \rho)$ maximizes the end-to-end reliability product $\prod \rho$.

### Adjacency-List Representation

`core/graph.py` represents $G$ as an array of $V$ hash tables `adj[u] = {v: w(u, v)}`. Iterating over all neighbors of $u$ takes $\Theta(\deg(u))$ time, scanning all edges takes $\Theta(V + E)$ time, and storage is $\Theta(V + E)$.

---

## 2. Mathematical Formulations: MST vs. Shortest Path

### A. Minimum Spanning Tree / Forest (MST / MSF)

Given a connected graph $G = (V, E, w)$, the Minimum Spanning Tree problem selects a subset of edges $T \subseteq E$ that connects all vertices at minimum total edge cost:

$$\min_{T \subseteq E} \sum_{(u, v) \in T} w(u, v)$$

subject to:
1. $T$ is acyclic,
2. $(V, T)$ is connected (hence $|T| = |V| - 1$).

Using binary decision variables $x_{e} \in \{0, 1\}$ for $e \in E$:

$$\min \sum_{e \in E} w(e)\, x_e \quad \text{s.t.} \quad \sum_{e \in E} x_e = |V| - 1, \quad \sum_{e \in E(S)} x_e \le |S| - 1 \;\;\forall\,\emptyset \subset S \subset V$$

When $G$ has $c \ge 1$ connected components $C_1, \dots, C_c$, no spanning tree exists for $c > 1$; both Prim's and Kruskal's algorithms naturally compute a **Minimum Spanning Forest** $F = T_1 \cup \dots \cup T_c$ with $|F| = |V| - c$ edges that minimizes $\sum_{e \in F} w(e)$ while preserving every component's connectivity.

### B. Shortest Path (Single-Pair / Single-Source / All-Pairs)

Given source $s \in V$ and destination $t \in V$, let $\mathcal{P}(s, t)$ be the set of all paths $P = (v_0 = s, v_1, \dots, v_k = t)$ with $(v_{i-1}, v_i) \in E$. The shortest-path problem minimizes the cumulative weight along the route:

$$\delta(s, t) = \min_{P \in \mathcal{P}(s, t)} \sum_{(u, v) \in P} w(u, v)$$

with $\delta(s, t) = \infty$ if $\mathcal{P}(s, t) = \emptyset$ (unreachable destination).

### C. Why Minimizing Total Network Cost Differs from Minimizing Individual Route Cost

An MST optimizes a **global infrastructure objective** ($\sum_{e \in T} w(e)$), retaining the minimum backbone needed to keep the constellation connected ($|V| - 1$ links). A shortest-path tree rooted at $s$ optimizes a **per-pair routing objective** ($\delta(s, v)$ for each $v \in V$).

* Removing "redundant" chord edges to save infrastructure cost forces traffic to detour around the remaining tree branches.
* In a $k$-vertex ring with unit edge weights, removing one edge yields an MST of cost $k - 1$, but the two endpoints of the removed edge now have tree distance $k - 1$ instead of $1$ (a route stretch of $k - 1$).
* In our 100-satellite Walker-delta constellation ($R_{\max} = 4000\text{ km}$), the MSTComparison view directly measures this **route stretch** $\delta_T(u, v) / \delta_G(u, v)$ across all reachable pairs, showing that routing exclusively along the MST increases average path cost by $1.4\times\text{--}2.5\times$ and worst-case path cost by over $4\times$.

---

## 3. Core Algorithm Descriptions, Pseudocode, Complexity & Correctness

### 3.1 Prim's Algorithm with Indexed Binary Min-Heap (`algorithms/prim.py`)

#### Pseudocode

```text
ALGORITHM PRIM-MINIMUM-SPANNING-FOREST(G = (V, E), w)
  for each v in 0 .. |V| - 1 do
      key[v] <- +infinity
      parent[v] <- NIL
      in_tree[v] <- FALSE
  F <- empty list
  total_weight <- 0
  components <- 0
  Q <- IndexedMinHeap(capacity = |V|)

  for s <- 0 to |V| - 1 do
      if in_tree[s] = TRUE then continue
      components <- components + 1
      key[s] <- 0
      Q.PUSH(s, 0)

      while Q is not empty do
          (u, k_u) <- Q.POP-MIN()
          in_tree[u] <- TRUE
          if parent[u] != NIL then
              F.APPEND((parent[u], u, k_u))
              total_weight <- total_weight + k_u
          for each (v, w_uv) in G.Adj[u] do
              if not in_tree[v] and w_uv < key[v] then
                  key[v] <- w_uv
                  parent[v] <- u
                  Q.PUSH-OR-DECREASE-KEY(v, w_uv)
  return (F, total_weight, components)
```

#### Correctness Proof (Cut Property)

* **Cut Property Lemma**: For any cut $(S, V \setminus S)$ of a connected component, if $e = (u, v)$ is a lightest edge crossing the cut, then $e$ belongs to some MST of that component.
* *Proof*: Suppose $T^*$ is an MST not containing $e$. Adding $e$ to $T^*$ creates a unique cycle $C$ that must cross the cut $(S, V \setminus S)$ at least twice—once at $e$ and once at another edge $e' \neq e$. Since $e$ is a lightest edge crossing the cut, $w(e) \le w(e')$. Then $T' = (T^* \setminus \{e'\}) \cup \{e\}$ is a spanning tree with $w(T') = w(T^*) - w(e') + w(e) \le w(T^*)$, so $T'$ is also an MST containing $e$.
* **Loop Invariant**: Before each extraction in Prim's inner loop, the set of selected edges in the current component forms a subtree $T_S$ on the visited vertices $S$, and for every $v \notin S$, `key[v]` equals $\min_{u \in S} w(u, v)$. Therefore `POP-MIN` selects the globally lightest edge crossing $(S, C \setminus S)$, which is safe by the Cut Property. By induction, when $S = C$, $T_S$ is an MST of component $C$.

#### Complexity Analysis

* **Time**:
  * Each vertex is inserted and extracted from the indexed binary heap at most once: $V$ extractions at $O(\log V)$ each $\to O(V \log V)$.
  * Each undirected edge is scanned twice (once from each endpoint) and triggers at most two `DECREASE-KEY` operations at $O(\log V)$ each $\to O(E \log V)$.
  * **Total time**: $O((V + E) \log V)$ in best, average, and worst cases (best case when few edges trigger `DECREASE-KEY` is $\Omega(V \log V + E)$).
* **Space**: $\Theta(V)$ auxiliary memory for `key`, `parent`, `in_tree`, and the capacity-$V$ indexed heap.

---

### 3.2 Kruskal's Algorithm with Merge Sort and DSU (`algorithms/kruskal.py`, `algorithms/dsu.py`, `algorithms/sorting.py`)

#### Pseudocode

```text
ALGORITHM KRUSKAL-MINIMUM-SPANNING-FOREST(G = (V, E), w)
  ordered_edges <- MERGE-SORT(G.edges(), key = w)      // bottom-up stable merge sort, Theta(E log E)
  DSU <- DisjointSetUnion(|V|)                         // parent[v] = v, size[v] = 1
  F <- empty list
  total_weight <- 0

  for each (u, v, w_uv) in ordered_edges do
      root_u <- DSU.FIND(u)                            // two-pass iterative path compression
      root_v <- DSU.FIND(v)
      if root_u != root_v then
          DSU.UNION-BY-SIZE(root_u, root_v)
          F.APPEND((u, v, w_uv))
          total_weight <- total_weight + w_uv
          if |F| = |V| - 1 then break
  return (F, total_weight, DSU.components)
```

#### Correctness Proof (Cut & Cycle Properties)

* When Kruskal considers edge $e = (u, v)$:
  * If $\text{FIND}(u) = \text{FIND}(v)$, $u$ and $v$ already lie in the same tree of $F$; adding $e$ creates a cycle in which every other edge was considered earlier and thus has weight $\le w(e)$. By the **Cycle Property**, $e$ can be safely discarded.
  * If $\text{FIND}(u) \neq \text{FIND}(v)$, let $T_u$ be the current tree containing $u$. No previously examined edge crosses the cut $(V(T_u), V \setminus V(T_u))$ (otherwise it would have merged $T_u$ with another tree). Since edges are examined in non-decreasing weight order, $e$ is a minimum-weight edge crossing $(V(T_u), V \setminus V(T_u))$ and is safe by the **Cut Property**.

#### Complexity Analysis

* **Time**:
  * Bottom-up merge sort of $E$ edges: $\Theta(E \log E) = O(E \log V)$ in **all** cases (best, average, worst).
  * Up to $2E$ `FIND` and $\min(V - 1, E)$ `UNION` operations on a DSU with path compression and union by size: $O(E\,\alpha(V))$, where $\alpha(V) \le 4$ is the inverse Ackermann function.
  * **Total time**: $O(E \log E + V) = O(E \log V)$.
* **Space**: $\Theta(E + V)$ for the sorted edge array and DSU arrays.

---

### 3.3 Dijkstra's Algorithm with Indexed Binary Min-Heap (`algorithms/dijkstra.py`)

#### Pseudocode

```text
ALGORITHM DIJKSTRA(G = (V, E), w >= 0, s, target = NIL)
  for each v in 0 .. |V| - 1 do
      dist[v] <- +infinity
      pred[v] <- NIL
      done[v] <- FALSE
  dist[s] <- 0
  Q <- IndexedMinHeap(capacity = |V|)
  Q.PUSH(s, 0)

  while Q is not empty do
      (u, d_u) <- Q.POP-MIN()
      done[u] <- TRUE
      if u = target then break
      for each (v, w_uv) in G.Adj[u] do
          if not done[v] and d_u + w_uv < dist[v] then
              dist[v] <- d_u + w_uv
              pred[v] <- u
              Q.PUSH-OR-DECREASE-KEY(v, dist[v])
  return (dist, pred)
```

#### Correctness Proof

* **Invariant**: Whenever vertex $u$ is popped from $Q$ and marked `done[u] = TRUE`, $\text{dist}[u] = \delta(s, u)$.
* *Proof by contradiction*: Let $u$ be the first vertex popped with $\text{dist}[u] > \delta(s, u)$. Because $u$ was popped, $\text{dist}[u] < \infty$, so a shortest path $P$ from $s$ to $u$ exists. Let $y$ be the first vertex along $P$ with `done[y] = FALSE`, and let $x$ be $y$'s predecessor on $P$ (`done[x] = TRUE`). By minimality of $u$, when $x$ was popped we had $\text{dist}[x] = \delta(s, x)$, and relaxing edge $(x, y)$ set $\text{dist}[y] \le \delta(s, x) + w(x, y) = \delta(s, y)$. Because all subsequent edge weights on $P$ from $y$ to $u$ are **non-negative** ($w \ge 0$), $\delta(s, y) \le \delta(s, u) < \text{dist}[u]$, so $\text{dist}[y] < \text{dist}[u]$. Thus the min-heap $Q$ would have popped $y$ before $u$—a contradiction.
* Vertices in components disconnected from $s$ are never inserted into $Q$, retaining $\text{dist}[v] = \infty$ and $\text{pred}[v] = \text{NIL}$, which `path_to(v)` reports as `None` (unreachable).

#### Complexity Analysis

* **Time**:
  * Best case (source is isolated or `target == s`): $O(V)$ initialization.
  * Average / Worst case (connected component of size $V, E$): at most $V$ `POP-MIN` operations and $E$ `DECREASE-KEY` operations on a heap of size $\le V$ $\to O((V + E) \log V)$.
  * Running Dijkstra from all $V$ sources (`dijkstra_all_pairs`) takes $O(V(V + E)\log V)$.
* **Space**: $\Theta(V)$ for single-source; $\Theta(V^2)$ when storing all-pairs distance and predecessor tables.

---

### 3.4 Floyd–Warshall Algorithm (`algorithms/floyd_warshall.py`)

#### Pseudocode

```text
ALGORITHM FLOYD-WARSHALL(G = (V, E), w >= 0)
  n <- |V|
  allocate n x n matrices D (filled with +infinity) and N (filled with -1)
  for i <- 0 to n - 1 do
      D[i][i] <- 0;  N[i][i] <- i
      for each (j, w_ij) in G.Adj[i] do
          D[i][j] <- w_ij;  N[i][j] <- j

  for k <- 0 to n - 1 do
      for i <- 0 to n - 1 do
          if D[i][k] = +infinity then continue
          for j <- 0 to n - 1 do
              if D[i][k] + D[k][j] < D[i][j] then
                  D[i][j] <- D[i][k] + D[k][j]
                  N[i][j] <- N[i][k]
  return (D, N)

ALGORITHM RECONSTRUCT-PATH(D, N, i, j)
  if D[i][j] = +infinity then return NIL
  route <- [i]
  while i != j do
      i <- N[i][j]
      route.APPEND(i)
  return route
```

#### Correctness Proof (Dynamic Programming Induction)

* Define $d^{(k)}(i, j)$ as the minimum weight of a path from $i$ to $j$ whose intermediate vertices belong to $\{0, 1, \dots, k - 1\}$.
* **Base case ($k = 0$)**: No intermediate vertices are allowed, so $d^{(0)}(i, j) = 0$ if $i = j$, $w(i, j)$ if $(i, j) \in E$, and $\infty$ otherwise—matching the initial matrix $D$.
* **Inductive step**: Assume $D[i][j] = d^{(k)}(i, j)$ before iteration $k$. A shortest path from $i$ to $j$ using intermediates from $\{0, \dots, k\}$ either:
  1. does not pass through $k$, having weight $d^{(k)}(i, j)$, or
  2. passes through $k$ at least once (and at most once since $w \ge 0$ implies no negative cycles), decomposing into an optimal $i \leadsto k$ subpath and an optimal $k \leadsto j$ subpath using intermediates from $\{0, \dots, k - 1\}$, having weight $d^{(k)}(i, k) + d^{(k)}(k, j)$.
  Hence $d^{(k+1)}(i, j) = \min\bigl(d^{(k)}(i, j),\, d^{(k)}(i, k) + d^{(k)}(k, j)\bigr)$, and setting $N[i][j] \leftarrow N[i][k]$ records the first hop along the improved path. By induction, after $k = n - 1$, $D[i][j] = \delta(i, j)$ for all pairs $(i, j)$.

#### Complexity Analysis

* **Time**: $\Theta(V^3)$ in best, average, and worst cases on connected graphs (on disconnected graphs the `D[i][k] == INF` guard skips unreachable pairs, giving $\sum_c |C_c|^3 + O(V^2)$).
* **Space**: $\Theta(V^2)$ for the $V \times V$ distance matrix $D$ and next-hop routing matrix $N$.

---

## 4. Algorithmic Comparison Summary

| Algorithm | Problem Solved | Data Structures | Time (Best / Avg / Worst) | Auxiliary Space | Preferred Regime in Satellite Networks |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Prim** | Minimum Spanning Forest | Adjacency list + Indexed Binary Min-Heap | $O((V + E)\log V)$ | $\Theta(V)$ | Dense or moderate-density graphs ($E \gg V$): avoids sorting all $E$ edges and keeps $\Theta(V)$ memory. |
| **Kruskal** | Minimum Spanning Forest | Edge list + Merge Sort + DSU (path compression & union by size) | $\Theta(E \log E + V)$ | $\Theta(E + V)$ | Very sparse graphs ($E = O(V)$) or when edges are already sorted. |
| **Dijkstra** | Single-Source Shortest Paths ($w \ge 0$) | Adjacency list + Indexed Binary Min-Heap | $O(V)$ best / $O((V + E)\log V)$ avg & worst | $\Theta(V)$ | On-demand pair routing ($s \to t$) and all-pairs routing on sparse constellations ($E = O(V)$ via $V\times\text{Dijkstra}$). |
| **Floyd–Warshall** | All-Pairs Shortest Paths | $V \times V$ distance & next-hop matrices | $\Theta(V^3)$ | $\Theta(V^2)$ | Dense graphs of small-to-medium size ($V \le 250$) where a full routing table is needed and array vectorization can be exploited. |

---

## 5. Theoretical vs. Observed Empirical Performance

The benchmark suite (`results/benchmark_summary.csv` and `results/complexity_fit.csv`) evaluates all algorithms across $V \in \{10, 25, 50, 100, 250, 500\}$ on both **sparse** ($k_{\max}=4$ mutual-nearest neighbors, $E \approx 1.5\,V$) and **dense** ($E = V(V-1)/2$) satellite graphs. Key observations bridging asymptotic theory and measured runtimes:

1. **Constant-Factor and Interpreter Overhead at Small $V$ ($V \le 25$)**:
   At $V = 10$, function call overhead and Python list allocation ($5\text{--}15\,\mu\text{s}$) are comparable to the core loop work. Consequently, log-log slopes over $[10, 500]$ are slightly flatter than the asymptotic exponent until $V \ge 100$, where the asymptotic term dominates.
2. **Prim vs. Kruskal on Sparse vs. Dense Graphs**:
   * On **sparse** graphs ($V=500, E=766$), Prim ($1.18\text{ ms}$) and Kruskal with our merge sort ($1.74\text{ ms}$) differ by less than $1.5\times$, and both scale near-linearly with $V$ (empirical log-log slope $\approx 0.85\text{--}0.98$ for $V \ge 100$).
   * On **dense** graphs ($V=500, E=124\,750$), Prim ($25.6\text{ ms}$, $56\text{ KiB}$ peak memory) is **$14.6\times$ faster** and uses **$295\times$ less memory** than Kruskal with pure-Python merge sort ($373.7\text{ ms}$, $16.6\text{ MiB}$). Even when Kruskal uses C-optimized Timsort (`kruskal_timsort`, $49.4\text{ ms}$), Prim remains nearly $2\times$ faster because its heap never holds more than $V = 500$ elements ($\log_2 V \approx 9$), whereas Kruskal must materialize and sort all $E = 124\,750$ edge tuples.
3. **Single-Source Dijkstra vs. All-Pairs ($V \times \text{Dijkstra}$ vs. Floyd–Warshall)**:
   * Single-source Dijkstra scales as $O((V + E)\log V)$: at $V = 500$, it takes $0.85\text{ ms}$ on the sparse graph and $13.5\text{ ms}$ on the dense graph.
   * For all-pairs shortest paths on **sparse** graphs ($V=500, E=766$), running Dijkstra from all $V$ vertices (`dijkstra_apsp`, $536.7\text{ ms}$) is **$2.3\times$ faster** than pure-Python Floyd–Warshall ($1244.9\text{ ms}$), because $V(V+E)\log_2 V \approx 5.7 \times 10^6$ operations vs. $V^3 = 1.25 \times 10^8$ triple-loop checks.
   * On **dense** graphs ($V=250, E=31\,125$), pure-Python Floyd–Warshall ($682.3\text{ ms}$) overtakes pure-Python $V \times \text{Dijkstra}$ ($816.7\text{ ms}$) because Floyd–Warshall's inner loop has much lower per-operation overhead than $V$ separate heap-based searches over $\Theta(V^2)$ edges.
   * Vectorizing the inner $(i, j)$ update of Floyd–Warshall in NumPy (`floyd_warshall_numpy`) preserves the exact $\Theta(V^3)$ operation count (empirical slope $3.03\text{--}3.08$ for $V \ge 100$) while reducing the constant factor by $\approx 9\times$ ($711.9\text{ ms}$ vs. $6459.9\text{ ms}$ at $V=500$ dense) by shifting the inner loop from Python bytecode to contiguous C/SIMD array operations.

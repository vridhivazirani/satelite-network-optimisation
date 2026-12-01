# Project Methodology

This document describes the end-to-end engineering and experimental methodology used to model satellite constellations, construct weighted communication graphs, simulate orbital and failure dynamics, and conduct reproducible algorithm benchmarks.

---

## 1. Orbital Modeling & Data Modes

### Mode 1: Simulated Satellite Constellations (`simulation/satellite_generator.py`)

1. **Constellation Topologies**:
   * **Walker-Delta ($i : T / P / F$)** and **Walker-Star**: $T \in \{10, 25, 50, 100, 250, 500\}$ satellites distributed across $P$ orbital planes at inclination $i$ and altitude $h$, with right ascension of the ascending node $\Omega_p = \Delta\Omega \cdot p / P$ ($\Delta\Omega = 360^\circ$ for delta, $180^\circ$ for star) and in-plane argument of latitude $u_{p,j}(0) = 360^\circ j / S_p + 360^\circ F p / T$.
   * **Random LEO Shells**: Unstructured random inclinations, RAANs, and phases for stress-testing irregular topologies.
2. **Keplerian Circular Propagation**:
   For orbital radius $r = R_\oplus + h$ and standard gravitational parameter $\mu = 398\,600.4418\text{ km}^3/\text{s}^2$:
   $$n = \sqrt{\frac{\mu}{r^3}}, \qquad v = \sqrt{\frac{\mu}{r}}, \qquad u(t) = u_0 + n t$$
   Positions $\mathbf{r}_{\text{ECI}}(t)$ and velocities $\mathbf{v}_{\text{ECI}}(t)$ are computed analytically in the Earth-Centered Inertial (ECI) frame and rotated by the Greenwich sidereal angle $\theta(t)$ into ECEF to derive geocentric latitude and longitude.

### Mode 2: Real Orbital Data via CelesTrak TLE & SGP4 (`simulation/orbital_propagation.py`)

1. **Ingestion & Validation**:
   * Fetches live Two-Line Element (TLE) sets from CelesTrak (`iridium-NEXT`, `gps-ops`, `stations`, `oneweb`, `galileo`, `starlink`) with automatic local caching and bundled offline fallback snapshots (`data/tle/*.txt` and `data/sample_tle.txt`).
   * Every 2-line / 3-line record is validated before propagation: 69-character line length, line prefixes (`1 `, `2 `), modulo-10 checksums on both lines, matching NORAD catalogue numbers, duplicate filtering, and SGP4 initialization status (`sat.error == 0`). Malformed records are logged and excluded rather than crashing the pipeline.
2. **SGP4 Propagation**:
   * Valid records are vectorized through `sgp4.api.SatrecArray` using the WGS-72 gravity model at Julian date $(jd, fr)$ corresponding to the simulation UTC clock.
   * Satellites returning non-zero SGP4 propagation error codes at time $t$ are automatically masked out of the active vertex set.

---

## 2. Communication Graph Construction (`simulation/graph_builder.py`)

Given the $N \times 3$ ECI position matrix at instant $t$:

1. **Active Vertex Filtering**: Disabled satellites and satellites with non-finite coordinates are removed, establishing a bijection `vertex_to_sat` between graph vertices $0 \dots V-1$ and active satellites.
2. **Pairwise Euclidean Distance**: Computed across all $\binom{V}{2}$ upper-triangular pairs:
   $$d(u, v) = \|\mathbf{r}_u - \mathbf{r}_v\|_2 \le R_{\max}$$
3. **Earth-Occultation Line-of-Sight Filter**:
   For each candidate segment $\mathbf{r}_u + s(\mathbf{r}_v - \mathbf{r}_u)$, $s \in [0, 1]$, the closest point to Earth's center is evaluated in closed form:
   $$s^* = \text{clip}\!\left(-\frac{\mathbf{r}_u \cdot (\mathbf{r}_v - \mathbf{r}_u)}{\|\mathbf{r}_v - \mathbf{r}_u\|_2^2},\; 0,\; 1\right)$$
   The link is occluded by Earth or the lower atmosphere if $\|\mathbf{r}_u + s^*(\mathbf{r}_v - \mathbf{r}_u)\|_2 < R_\oplus + h_{\text{atm}}$ ($6371 + 80 = 6451\text{ km}$).
4. **Mutual $k$-Nearest-Neighbor Terminal Limit**:
   When `max_links_per_satellite` $= k_{\max} > 0$, each satellite retains only links that lie within the $k_{\max}$ shortest feasible links of **both** endpoints, guaranteeing $\deg(v) \le k_{\max}$ for all $v \in V$.
5. **Edge Weight Assignment**:
   Each surviving edge is assigned its physical distance ($\text{km}$), vacuum propagation delay $d/c$ ($\text{ms}$), or composite distance-reliability cost, producing an immutable `GraphSnapshot`.

---

## 3. Dynamic Network & Failure Simulation (`simulation/network_dynamics.py`, `simulation/failure_simulator.py`)

`NetworkSimulation` maintains the scenario clock, link parameters, failed satellite set, and manually disabled link set. Every state mutation:
1. Advances orbital time or updates the failure/config masks,
2. Rebuilds an immutable `GraphSnapshot`,
3. Recomputes the Minimum Spanning Forest (`kruskal_mst`), connected components (iterative DFS), and shortest-path reachability/cost statistics (`dijkstra`),
4. Appends a `SimulationEvent` recording links created (`+links`), links broken (`-links`), component count, MSF cost, and reachability.

In addition, `failure_simulator.py` evaluates progressive constellation degradation under three strategies:
* **Random failures** (uniform hardware faults),
* **Adaptive degree-targeted removal** (recomputing degrees after each removal),
* **Articulation-point-first removal** (using Tarjan's low-link DFS in `algorithms/connectivity.py`).

---

## 4. Empirical Benchmarking Methodology (`benchmarking/`)

To ensure academic rigor and reproducibility:

1. **Separation of Graph Generation and Algorithm Execution**:
   All benchmark graphs are constructed ahead of time by `benchmarking/graph_generator.py` with fixed random seed `2024`. Only the algorithm call itself resides inside the `time.perf_counter()` window.
2. **Identical Graph Snapshots**:
   Within each $(family, V)$ point, Prim, Kruskal, Dijkstra, and Floyd–Warshall execute on the exact same `Graph` instance.
3. **Sparse vs. Dense Datasets**:
   * `sparse`: Walker-delta constellation at $550\text{ km}$ with line-of-sight and $k_{\max}=4$ mutual-nearest-neighbor limits ($E = \Theta(V)$).
   * `dense`: The same vertex positions with range, line-of-sight, and terminal limits lifted ($E = V(V-1)/2$).
4. **Warm-up, GC Isolation, and Multi-Trial Statistics**:
   * Each algorithm runs one untimed warm-up pass per graph before measurement.
   * `gc.disable()` is applied during each timed trial so cyclic garbage-collector pauses do not skew individual measurements.
   * $7$ timed trials are recorded ($3$ for $\Theta(V^3)$ / all-pairs runs at $V \ge 250$), reporting mean, median, standard deviation, min, and max in `results/benchmark_summary.csv` and all individual trials in `results/benchmark_raw.csv`.
5. **Isolated Memory Profiling**:
   Peak heap allocation (`peak_mem_kib`) is measured via `tracemalloc` in a separate untimed pass so tracing overhead never contaminates execution times.
6. **Automated Cross-Validation**:
   On every benchmark graph, `cross_check()` verifies that Prim and Kruskal return identical Minimum Spanning Forest weights and edge counts, and that Dijkstra and Floyd–Warshall return identical shortest-path distances (`results/correctness_checks.csv`).

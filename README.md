# Dynamic Satellite Communication Network Optimization Using Minimum Spanning Trees and Shortest-Path Algorithms

An advanced Design and Analysis of Algorithms (DAA) simulation, benchmarking, and visualization platform that models time-varying satellite constellations as weighted undirected graphs $G(t) = (V(t), E(t), w_t)$ and applies from-scratch implementations of **Prim's**, **Kruskal's**, **Dijkstra's**, and **Floyd–Warshall's** algorithms to analyze backbone connectivity, minimum-cost link infrastructure, optimal routing, and resilience under orbital motion and node/link failures.

> **Important Modeling Note:** This platform is an academic algorithm-analysis and simulation tool. It clearly distinguishes between **geometric line-of-sight visibility**, **physical vacuum propagation delay lower bounds ($d/c$)**, and **synthetic composite communication costs**. Public CelesTrak TLE data provides orbital trajectories only and does not imply operational inter-satellite link (ISL) hardware or real constellation routing policies.

---

## 1. Why This Project Matters to Space Communications

Modern Low-Earth-Orbit (LEO) and Medium-Earth-Orbit (MEO) constellations operate as dynamic mesh networks in space:
* Satellites move at $7.5\text{--}7.8\text{ km/s}$, causing inter-satellite distances, Earth-limb occultation, and feasible communication links to change continuously.
* System architects face two complementary graph-theoretic optimization problems:
  1. **Minimum-Cost Backbone Connectivity (Minimum Spanning Tree / Forest)**: What is the minimum-cost subset of inter-satellite links required to keep the constellation (or each connected cluster) unified? Solved by **Prim's** and **Kruskal's** algorithms.
  2. **Minimum-Latency / Minimum-Cost Routing (Shortest Paths)**: Given a source and destination satellite, what sequence of feasible links minimizes cumulative propagation delay, distance, or reliability penalty? Solved by **Dijkstra's** (single-source) and **Floyd–Warshall's** (all-pairs) algorithms.
* By evaluating both families on the exact same orbital graph snapshots—and quantifying **route stretch** on the MST as well as **connectivity collapse** under random, degree-targeted, and articulation-point failures—this project demonstrates both the power and the structural trade-offs of classical graph algorithms in aerospace network analysis.

---

## 2. Features & Core Algorithms Implemented From Scratch

Every required algorithm and supporting data structure is implemented **from scratch** in `algorithms/` and `core/` (NetworkX is used only in unit tests for reference cross-validation and for an optional 2D spring layout):

| Component | Module | Implementation Details | Time Complexity | Space Complexity |
| :--- | :--- | :--- | :--- | :--- |
| **Undirected Weighted Graph** | `core/graph.py` | Adjacency-list representation (`List[Dict[int, float]]`), iterative DFS connected components, vertex isolation & edge updates | $\Theta(V + E)$ traversal | $\Theta(V + E)$ |
| **Indexed Binary Min-Heap** | `algorithms/priority_queue.py` | Custom binary heap supporting $O(\log V)$ `push`, `pop_min`, and `decrease_key` via an index-position map `pos[v]` | $O(\log V)$ per op | $\Theta(V)$ |
| **Disjoint Set Union (DSU)** | `algorithms/dsu.py` | Two-pass iterative path compression + union by size | $O(\alpha(V))$ amortized | $\Theta(V)$ |
| **Bottom-Up Merge Sort** | `algorithms/sorting.py` | Iterative stable merge sort used by Kruskal's algorithm | $\Theta(E \log E)$ | $\Theta(E)$ |
| **Prim's MST / MSF** | `algorithms/prim.py` | Indexed binary min-heap; handles disconnected graphs by returning a Minimum Spanning Forest ($V - c$ edges) | $O((V + E)\log V)$ | $\Theta(V)$ |
| **Kruskal's MST / MSF** | `algorithms/kruskal.py` | Custom merge sort + DSU; returns a Minimum Spanning Forest on disconnected graphs | $O(E \log E)$ | $\Theta(E + V)$ |
| **Dijkstra's Shortest Path** | `algorithms/dijkstra.py` | Indexed binary min-heap, full path reconstruction, unreachable detection, early target exit, and $V \times \text{Dijkstra}$ all-pairs mode | $O((V + E)\log V)$ | $\Theta(V)$ |
| **Floyd–Warshall All-Pairs** | `algorithms/floyd_warshall.py` | $V \times V$ distance and next-hop matrices (`floyd_warshall` pure Python + `floyd_warshall_numpy` vectorized DP recurrence) | $\Theta(V^3)$ | $\Theta(V^2)$ |
| **Single-Point-of-Failure Analysis** | `algorithms/connectivity.py` | Iterative Tarjan low-link DFS for articulation points (cut vertices) and bridge links | $O(V + E)$ | $\Theta(V)$ |

---

## 3. Satellite Data Modes & Edge-Weight Models

### Two Orbital Data Modes
1. **Mode 1 — Simulated Satellite Constellations (`simulation/satellite_generator.py`)**:
   * Configurable presets for **10, 25, 50, 100, 250, and 500 satellites** across Walker-Delta, Walker-Star (polar), and Random LEO orbital shells, plus custom CSV upload (`data/sample_satellites.csv`).
   * Circular Keplerian propagation in the ECI frame with analytical orbital velocity $v = \sqrt{\mu / r}$ and ECEF geocentric latitude/longitude conversion.
2. **Mode 2 — Real Orbital Data (`simulation/orbital_propagation.py`)**:
   * Live download of public Two-Line Element (TLE) sets from **CelesTrak** (`iridium-NEXT`, `gps-ops`, `stations`, `oneweb`, `galileo`, `starlink`) or user-uploaded TLE files, with automatic offline fallback to bundled snapshots in `data/tle/` and `data/sample_tle.txt`.
   * Full TLE structural/checksum validation and **SGP4** propagation (`sgp4.api.SatrecArray`).

### Three Physical & Configurable Edge-Weight Models (`simulation/graph_builder.py`)
Edges are created between active satellites within communication range $R_{\max}$ that satisfy Earth-occultation line-of-sight clearance ($R_\oplus + 80\text{ km}$) and optional per-satellite terminal limits ($k_{\max}$ mutual nearest neighbors):
1. **Euclidean Distance** ($\text{km}$): $w(u, v) = \|\mathbf{r}_u - \mathbf{r}_v\|_2$
2. **Vacuum Propagation Delay Lower Bound** ($\text{ms}$): $w(u, v) = \frac{d(u, v)}{c} \times 10^3$ ($c = 299\,792.458\text{ km/s}$)
3. **Composite Distance + Reliability Cost** (dimensionless):
   $$w(u, v) = \alpha \frac{d(u, v)}{R_{\max}} + (1 - \alpha)\bigl(-\ln \rho(u, v)\bigr), \quad \rho(u, v) = h_u h_v \left(1 - \beta \frac{d(u, v)^2}{R_{\max}^2}\right)$$

---

## 4. Project Architecture

```text
satellite-network-optimization/
├── app.py                              # Vercel WSGI Flask API & monochrome web dashboard entrypoint
├── streamlit_app.py                    # Local Streamlit interactive research dashboard
├── vercel.json                         # Vercel Python serverless configuration
├── requirements.txt                    # Lightweight Vercel dependencies (Flask, NumPy, SGP4)
├── requirements-streamlit.txt          # Full local stack (Streamlit, Plotly, Matplotlib, Pandas, pytest)
├── templates/index.html                # Monochrome web dashboard shell
├── public/                             # Static frontend assets (styles.css, app.js) served via Vercel CDN
├── README.md                           # Project documentation & experimental summary
├── .streamlit/config.toml              # Monochrome black-and-white Streamlit theme configuration
│
├── core/
│   ├── constants.py                    # Physical constants (R_Earth, GM, speed of light)
│   └── graph.py                        # Adjacency-list undirected weighted Graph class
│
├── algorithms/
│   ├── priority_queue.py               # Indexed binary min-heap with decrease-key
│   ├── dsu.py                          # Disjoint Set Union (path compression + union by size)
│   ├── sorting.py                      # Bottom-up stable merge sort
│   ├── results.py                      # MSTResult, ShortestPathResult, AllPairsResult
│   ├── prim.py                         # Prim's MST / MSF algorithm
│   ├── kruskal.py                      # Kruskal's MST / MSF algorithm
│   ├── dijkstra.py                     # Dijkstra's single-source & all-pairs algorithm
│   ├── floyd_warshall.py               # Floyd-Warshall pure-Python & NumPy-vectorized DP
│   └── connectivity.py                 # Tarjan articulation points & bridges
│
├── simulation/
│   ├── geometry.py                     # ECI/ECEF transforms, GMST, Earth-limb LOS test
│   ├── satellite_generator.py          # Walker-delta/star & random constellation generator
│   ├── orbital_propagation.py          # CelesTrak TLE parser, validator, SGP4 propagator
│   ├── graph_builder.py                # Snapshot graph construction & 3 edge-weight models
│   ├── metrics.py                      # Connectivity, MSF, diameter & path metrics
│   ├── network_dynamics.py             # Time stepping, link/node failure & restoration log
│   └── failure_simulator.py            # Random, degree-targeted & cut-vertex resilience curves
│
├── visualization/
│   ├── theme.py                        # Deep-navy color palette & Plotly layout helpers
│   ├── ui.py                           # Custom CSS, header, and KPI strip components
│   ├── orbital_visualizer.py           # 3D Earth globe & 2D equirectangular ground-track map
│   ├── network_visualizer.py           # 2D topology graphs & per-hop route cost breakdown
│   └── benchmark_visualizer.py         # Log-log scaling, theory overlays & static PNG export
│
├── benchmarking/
│   ├── graph_generator.py              # Reproducible sparse (k<=4) and dense (complete) suites
│   ├── complexity_analysis.py          # Log-space c*f(V,E) regression, R^2 & empirical slopes
│   └── benchmark_runner.py             # CLI benchmark runner (perf_counter + tracemalloc)
│
├── data/
│   ├── sample_satellites.csv           # Sample 25-satellite Walker constellation CSV
│   ├── sample_tle.txt                  # Offline fallback TLE dataset (125 satellites)
│   └── tle/                            # Bundled CelesTrak snapshots (iridium-NEXT, gps-ops, stations)
│
├── results/
│   ├── benchmark_raw.csv               # All 540 individual timed trial measurements
│   ├── benchmark_summary.csv           # Mean, median, std, min, max, peak KiB per (family, V, algo)
│   ├── complexity_fit.csv              # Fitted constants, log-space R^2, and log-log slopes
│   ├── correctness_checks.csv          # Prim==Kruskal and Dijkstra==Floyd-Warshall verification
│   ├── environment.json                # Hardware/OS/Python provenance metadata
│   └── figures/                        # Static PNG benchmark charts
│
├── tests/
│   ├── test_prim.py                    # Heap & Prim tests (empty, 1-node, disconnected, ties, 0-weight)
│   ├── test_kruskal.py                 # DSU, merge sort & Kruskal cross-validation tests
│   ├── test_dijkstra.py                # Dijkstra reachability, early-exit & route tests
│   ├── test_floyd_warshall.py          # Floyd-Warshall matrix & route reconstruction tests
│   └── test_graph_builder.py           # LOS occultation, TLE validation, failures & V=500 scale tests
│
└── docs/
    ├── algorithm_analysis.md           # Mathematical formulations, pseudocode, proofs & complexity
    ├── methodology.md                  # Orbital mechanics, graph construction & benchmark design
    └── limitations.md                  # Physical vs. simulated assumptions & future scope
```

---

## 5. Installation & Execution Instructions

### Prerequisites
* Python 3.10+ (tested on Python 3.12.4)

### 1. Deploy on Vercel or Run the Web Dashboard Locally (Flask + Plotly.js)

`app.py` exports a standard WSGI Flask `app` backed by the lightweight `requirements.txt` (`flask`, `numpy`, `sgp4`), so the repository deploys directly to **Vercel** with zero extra configuration. To run the same web dashboard locally:

```bash
pip install -r requirements.txt
python3 app.py
# Open http://localhost:8000
```

### 2. Launch the Local Streamlit Application (Optional Full Local Stack)

```bash
pip install -r requirements-streamlit.txt
streamlit run streamlit_app.py
```

The interface provides seven dedicated sections:
1. **Dashboard**: Top-level KPI strip (total/active satellites, link count & density, component connectivity, average link distance & delay, MST weight, shortest-path cost), interactive 3D orbital globe / 2D topology / ground-track views, degree histogram, and link-exclusion breakdown.
2. **Network Explorer**: Inspect individual satellites, their orbital state vectors, incident communication links, and highlight single points of failure (articulation points and bridge links via Tarjan's DFS).
3. **MST Comparison**: Side-by-side comparison of Prim's and Kruskal's algorithms (total cost, edge count, execution time, heap/DSU operation counts, edge-set differences under equal-weight ties, and empirical route-stretch analysis showing why an MST is not an all-pairs routing tree).
4. **Shortest Path Explorer**: Select any source and destination satellite, compare Dijkstra and Floyd–Warshall, inspect the reconstructed multi-hop route, per-link distance/delay/reliability breakdown chart, and full reachability table.
5. **Dynamic Simulation**: Step the orbital clock forward, adjust communication range, disable/restore individual satellites or links, inject random failures, inspect the live operation event log, and run progressive resilience curves (`random`, `degree`, `cut`).
6. **Algorithm Benchmarking**: Explore saved or live multi-trial benchmarks across $V \in \{10, 25, 50, 100, 250, 500\}$ on sparse and dense graphs with logarithmic scaling, theoretical $c \cdot f(V, E)$ overlays, normalized cost ratios $t / f(V, E)$, and peak memory charts.
7. **Theory & Documentation**: In-app viewer for [`docs/algorithm_analysis.md`](docs/algorithm_analysis.md), [`docs/methodology.md`](docs/methodology.md), and [`docs/limitations.md`](docs/limitations.md).

### 3. Run the Reproducible Benchmark Suite from the CLI

```bash
# Full benchmark suite (V = 10, 25, 50, 100, 250, 500; sparse + dense; writes CSVs + PNG figures to results/)
python -m benchmarking.benchmark_runner

# Quick verification run (V <= 100, 3 trials)
python -m benchmarking.benchmark_runner --quick
```

### 4. Run the Automated Unit Test Suite

```bash
pytest -v
```

---

## 6. Empirical Experiments & Observed Results

We executed the full benchmark suite (`results/benchmark_summary.csv`, `results/complexity_fit.csv`, `results/correctness_checks.csv`) on deterministic sparse ($k_{\max}=4$ mutual-nearest neighbors, $E = \Theta(V)$) and dense ($E = V(V-1)/2$) satellite graphs across $V \in \{10, 25, 50, 100, 250, 500\}$ with $7$ trials per point ($3$ for heavy all-pairs runs at $V \ge 250$), using `time.perf_counter()` with graph generation excluded and garbage collection disabled during timing.

### Summary of Measured Median Execution Times (ms)

| Graph Family | $V$ | $E$ | Prim (ms) | Kruskal MergeSort (ms) | Kruskal Timsort (ms) | Dijkstra 1-Source (ms) | Dijkstra All-Pairs (ms) | Floyd–Warshall Pure (ms) | Floyd–Warshall NumPy (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Sparse** | 10 | 3 | 0.015 | 0.011 | 0.008 | 0.006 | 0.056 | 0.039 | 0.079 |
| **Sparse** | 25 | 24 | 0.056 | 0.072 | 0.040 | 0.025 | 0.359 | 0.332 | 0.289 |
| **Sparse** | 50 | 88 | 0.181 | 0.252 | 0.100 | 0.130 | 6.820 | 4.021 | 1.141 |
| **Sparse** | 100 | 158 | 0.294 | 0.360 | 0.154 | 0.244 | 28.780 | 19.788 | 4.281 |
| **Sparse** | 250 | 453 | 0.553 | 0.896 | 0.332 | 0.562 | 174.913 | 282.976 | 49.302 |
| **Sparse** | 500 | 766 | 1.179 | 1.736 | 0.649 | 0.850 | 536.727 | 1244.915 | 627.124 |
| **Dense** | 10 | 45 | 0.030 | 0.063 | 0.019 | 0.022 | 0.226 | 0.079 | 0.076 |
| **Dense** | 25 | 300 | 0.116 | 0.547 | 0.100 | 0.112 | 1.987 | 0.996 | 0.423 |
| **Dense** | 50 | 1,225 | 0.438 | 3.521 | 0.538 | 0.506 | 13.166 | 6.573 | 1.158 |
| **Dense** | 100 | 4,950 | 1.107 | 11.020 | 1.513 | 0.858 | 72.509 | 92.001 | 5.145 |
| **Dense** | 250 | 31,125 | 5.719 | 79.659 | 11.053 | 5.448 | 816.675 | 682.340 | 46.794 |
| **Dense** | 500 | 124,750 | 25.561 | 373.703 | 49.432 | 19.863 | — | 6459.853 | 711.917 |

### Key Experimental Findings

1. **Exact Cross-Validation Across All Graphs**:
   In `results/correctness_checks.csv`, Prim and Kruskal produced identical Minimum Spanning Forest weights and edge counts on all $12$ benchmark graphs (to within $10^{-12}$ floating-point tolerance), including disconnected sparse graphs where both returned minimum spanning forests ($V - c$ edges). Likewise, single-source Dijkstra and Floyd–Warshall agreed on all shortest-path distances.
2. **Prim vs. Kruskal Scaling**:
   * On **sparse constellations** ($E \approx 1.5\,V$), both Prim and Kruskal scale near-linearly with $V$ (empirical log-log slopes $0.85\text{--}0.98$ for $V \ge 100$; $R^2 = 0.90\text{--}0.92$).
   * On **dense graphs** ($E = \Theta(V^2)$), empirical log-log slopes rise to $1.94$ (Prim) and $2.19$ (Kruskal, $R^2 = 0.996$). At $V = 500, E = 124\,750$, Prim is **$14.6\times$ faster** than Kruskal with pure-Python merge sort ($25.6\text{ ms}$ vs. $373.7\text{ ms}$) and uses **$295\times$ less peak memory** ($56\text{ KiB}$ vs. $16.6\text{ MiB}$) because its indexed heap never exceeds $V = 500$ vertices.
3. **Dijkstra vs. Floyd–Warshall Crossover**:
   * For single-pair or single-source routing, Dijkstra is orders of magnitude faster than Floyd–Warshall at every size ($0.85\text{ ms}$ vs. $1244.9\text{ ms}$ on sparse $V = 500$, a **$1\,465\times$ speedup**).
   * For all-pairs routing on **sparse** graphs at $V = 500$, running Dijkstra from all $V$ vertices ($536.7\text{ ms}$) beats pure-Python Floyd–Warshall ($1244.9\text{ ms}$) by **$2.3\times$**. On **dense** graphs ($V = 250, E = 31\,125$), pure-Python Floyd–Warshall ($682.3\text{ ms}$) overtakes $V \times \text{Dijkstra}$ ($816.7\text{ ms}$) due to its tight array-indexed inner loop.

 Static benchmark figures generated from these runs are saved in `results/figures/` (`mst_time.png`, `shortest_path_time.png`, `sparse_vs_dense.png`, `theory_fit.png`, `memory.png`).

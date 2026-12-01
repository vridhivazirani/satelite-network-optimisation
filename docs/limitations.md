# Limitations & Future Scope

In accordance with scientific and academic best practices, this document explicitly distinguishes between what our simulation models and how operational satellite communication networks behave in practice.

---

## 1. Physical & Aerospace Modeling Limitations

1. **Geometric Visibility vs. Operational Inter-Satellite Links (ISLs)**:
   * An edge in our graph indicates only that two satellites lie within the configured Euclidean range $R_{\max}$ and have an unobstructed straight line of sight above $R_\oplus + 80\text{ km}$.
   * **Public TLE data contains orbital elements only**. It contains no information about whether a spacecraft carries optical (laser) or RF crosslink transceivers, how many optical heads are installed, gimbal field-of-regard limits, slew/acquisition times, or operator routing policies. Therefore, graphs built from CelesTrak TLEs are **geometric what-if models**, not representations of operational constellation backbones.
2. **Simulated Cost and Propagation Delay vs. Real End-to-End Latency**:
   * The `delay` weight model computes the **one-way vacuum propagation lower bound** $d / c$. Real packet latency additionally includes framing/serialization delay, onboard switching and queuing delay, FEC coding/decoding delay, and link-acquisition latency during handover.
   * The `cost` weight model ($\alpha\, d/R_{\max} + (1-\alpha)(-\ln \rho)$) and per-satellite health factors $h_u$ are **synthetic modeling quantities** designed to demonstrate multi-criteria graph weighting; they are not calibrated link budgets.
3. **Orbital Propagation Simplifications**:
   * Mode 1 uses idealized circular Keplerian orbits without $J_2$ oblateness precession, atmospheric drag, solar radiation pressure, or station-keeping maneuvers.
   * Mode 2 uses SGP4 with public TLEs. TLE accuracy degrades by roughly $1\text{--}3\text{ km}$ per day from the TLE epoch, and we treat the SGP4 TEME frame as ECI for inter-satellite distance calculations (since rigid frame rotations preserve Euclidean distances and affect ground-track coordinates only at sub-kilometer levels).
4. **No Ground-Segment or Traffic-Flow Constraints**:
   * The graph models space-segment inter-satellite links without ground gateway stations, user uplink/downlink cones, link bandwidth capacities, or multi-commodity traffic congestion.

---

## 2. Algorithmic & Software Limitations

1. **Snapshot-Based Static Optimization**:
   * At each simulation step $t$, MST and shortest paths are recomputed on the instantaneous graph snapshot $G(t)$. They do not account for links that will break mid-transmission while a packet or session is in flight (time-expanded / contact-graph routing).
2. **Non-Negative Edge Weights Only**:
   * Dijkstra's greedy invariant requires $w(e) \ge 0$, which is enforced by `Graph.add_edge`. Graphs with negative weights (e.g., energy-harvesting credits) would require Bellman–Ford or Johnson's algorithm.
3. **Pure-Python Interpreter Overhead at Large Scale**:
   * Because all algorithms are implemented from scratch in Python for algorithmic transparency, pure-Python Floyd–Warshall performs $V^3 = 1.25 \times 10^8$ loop iterations at $V = 500$ ($\approx 6.5\text{ s}$). We provide a NumPy-vectorized implementation of the exact same dynamic-programming recurrence (`floyd_warshall_numpy`) that reduces this to $\approx 0.71\text{ s}$, but scaling to $V \ge 5\,000$ (mega-constellations) would require compiled C++/Rust extensions or sparse all-pairs methods.
4. **MST Is Not a Fault-Tolerant Routing Topology**:
   * Because any tree has $|V| - 1$ edges, **every edge in an MST is a bridge** and every non-leaf vertex is an articulation point. An MST minimizes active link infrastructure cost, but operational constellations require 2-edge-connected (or higher) subgraphs and shortest-path routing for resilience and low latency.

---

## 3. Future Scope

1. **Time-Expanded Contact-Plan Routing (CGR)**:
   Extend Dijkstra's algorithm to time-varying contact graphs where edge weights and availability windows $[t_{\text{start}}, t_{\text{end}}]$ are integrated over predicted orbital trajectories.
2. **Capacitated & Multi-Commodity Flow Optimization**:
   Combine shortest-path routing with edge bandwidth constraints (Min-Cost Multi-Commodity Flow / Constrained Shortest Path First) and queuing delay models.
3. **$k$-Connected Minimum-Cost Subgraphs**:
   Extend the MST formulation to 2-vertex-connected or 2-edge-connected survivable network design (Steiner network / biconnected augmentation) so the backbone survives single-satellite or single-link failures without partitioning.
4. **Optical Terminal Pointing & Acquisition Constraints**:
   Model finite laser terminal slew rates, sun-exclusion angles, and link setup times during topology handovers.
5. **Ground-Station Gateway Integration**:
   Add Earth-fixed gateway vertices with elevation-mask visibility cones to analyze end-to-end ground-to-space-to-ground latency.

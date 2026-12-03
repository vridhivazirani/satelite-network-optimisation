/* Dynamic Satellite Communication Network Optimization — Monochrome Client */
"use strict";

const STATE = {
  mode: "simulated",
  viewMode: "3d",
  benchFamily: "sparse",
  activeDoc: "algorithm_analysis",
  time_s: 0,
  failed: [],
  disabled_links: [],
  history: [],
  network: null,
  route: null,
  benchmarks: null,
  docs: null,
};

const PLOT_CFG = { responsive: true, displaylogo: false };

const BASE_LAYOUT = {
  paper_bgcolor: "#000000",
  plot_bgcolor: "#000000",
  font: { family: "IBM Plex Sans, sans-serif", color: "#ffffff", size: 12 },
  margin: { l: 56, r: 20, t: 28, b: 48 },
  xaxis: { gridcolor: "#1f1f1f", zerolinecolor: "#333333", linecolor: "#333333" },
  yaxis: { gridcolor: "#1f1f1f", zerolinecolor: "#333333", linecolor: "#333333" },
  legend: {
    bgcolor: "rgba(0,0,0,0.75)",
    bordercolor: "#333333",
    borderwidth: 1,
    font: { size: 11, color: "#e5e5e5" },
  },
};

const $ = (id) => document.getElementById(id);

function setBusy(busy, label) {
  const pill = $("loading-pill");
  const btn = $("apply-btn");
  if (busy) {
    pill.textContent = label || "COMPUTING…";
    pill.classList.add("busy");
    btn.disabled = true;
  } else {
    pill.textContent = "READY";
    pill.classList.remove("busy");
    btn.disabled = false;
  }
}

function showError(msg) {
  const el = $("error-banner");
  if (!msg) {
    el.classList.add("hidden");
    el.textContent = "";
    return;
  }
  el.textContent = msg;
  el.classList.remove("hidden");
}

function fmtNum(v, decimals = 2) {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return Number(v).toLocaleString(undefined, {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  });
}

function fmtInt(v) {
  if (v === null || v === undefined) return "—";
  return Number(v).toLocaleString();
}

function getScenarioPayload() {
  return {
    mode: STATE.mode,
    num_satellites: Number($("num-satellites").value),
    layout: $("layout").value,
    altitude_km: Number($("altitude").value),
    inclination_deg: Number($("inclination").value),
    seed: Number($("seed").value),
    tle_group: $("tle-group").value,
    tle_max_sats: Number($("tle-max").value),
    tle_use_network: $("tle-live").checked,
    max_range_km: Number($("max-range").value),
    weight_model: $("weight-model").value,
    cost_alpha: Number($("cost-alpha").value),
    max_links_per_satellite: Number($("kmax").value),
    require_line_of_sight: $("require-los").checked,
    time_s: STATE.time_s,
    failed: STATE.failed,
    disabled_links: STATE.disabled_links,
  };
}

async function postJSON(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

/* ----------------------------------------------------------- Network Fetch */
async function refreshNetwork(actionLabel = "initialise", resetHistory = false) {
  showError(null);
  setBusy(true, "COMPUTING GRAPH…");
  try {
    const data = await postJSON("/api/network", getScenarioPayload());
    STATE.network = data;
    if (resetHistory) STATE.history = [];
    recordHistory(actionLabel, data);
    renderAllNetworkViews();
  } catch (err) {
    showError(`Network computation failed: ${err.message}`);
  } finally {
    setBusy(false);
  }
}

function recordHistory(action, data) {
  const m = data.metrics;
  STATE.history.push({
    step: STATE.history.length,
    time_min: data.meta.time_s / 60,
    action,
    active: m.active_satellites,
    links: m.links,
    components: m.components,
    reachable_pct: 100 * m.reachable_pair_fraction,
    msf_weight: m.msf_weight,
    unit: m.unit,
  });
}

/* -------------------------------------------------------------- Rendering */
function renderAllNetworkViews() {
  const data = STATE.network;
  if (!data) return;

  $("scenario-title").textContent = data.meta.label;
  $("scenario-meta").textContent = `${data.meta.epoch}  ·  ${data.meta.provenance}  ·  Weight: ${data.meta.weight_model_label}`;

  const tleBanner = $("tle-banner");
  if (data.meta.tle_warning) {
    tleBanner.textContent = data.meta.tle_warning;
    tleBanner.classList.remove("hidden");
  } else {
    tleBanner.classList.add("hidden");
  }

  renderKPIs(data);
  renderMainTopology(data);
  renderDegreeHistogram(data);
  renderExclusions(data);
  renderExplorer(data);
  renderMSTComparison(data);
  populateRoutingSelectors(data);
  renderDynamicPanel(data);
}

function renderKPIs(data) {
  const m = data.metrics;
  const u = m.unit;
  const cards = [
    {
      label: "Active Satellites",
      value: `${fmtInt(m.active_satellites)} / ${fmtInt(m.total_satellites)}`,
      sub: STATE.failed.length ? `${STATE.failed.length} disabled` : "100% nominal",
    },
    {
      label: "Communication Links",
      value: fmtInt(m.links),
      sub: `Avg degree ${fmtNum(m.average_degree, 2)} · Density ${fmtNum(m.density * 100, 1)}%`,
    },
    {
      label: "Connectivity",
      value: m.connected ? "Connected" : `${m.components} Components`,
      sub: `Largest component: ${m.largest_component} sats`,
    },
    {
      label: "MSF Total Weight",
      value: `${fmtNum(m.msf_weight, 1)} ${u}`,
      sub: `${m.msf_edges} backbone edges (Prim = Kruskal)`,
    },
    {
      label: "Reachable Pairs",
      value: `${fmtNum(m.reachable_pair_fraction * 100, 1)}%`,
      sub: `Sampled ${m.sampled_sources} Dijkstra sources`,
    },
    {
      label: "Avg Path Cost",
      value: m.average_path_cost !== null ? `${fmtNum(m.average_path_cost, 1)} ${u}` : "—",
      sub: m.network_diameter !== null ? `Diameter: ${fmtNum(m.network_diameter, 1)} ${u}` : "Disconnected",
    },
  ];
  $("kpi-grid").innerHTML = cards
    .map(
      (c) => `
      <div class="kpi-card">
        <div class="kpi-label">${c.label}</div>
        <div class="kpi-value">${c.value}</div>
        <div class="kpi-sub">${c.sub}</div>
      </div>`
    )
    .join("");
}

/* ----------------------------------------------------- 3D / 2D Earth Plots */
function buildEarthSphereTrace(R) {
  const nLat = 24;
  const nLon = 36;
  const x = [], y = [], z = [];
  for (let i = 0; i <= nLat; i++) {
    const phi = -Math.PI / 2 + (Math.PI * i) / nLat;
    const rx = [], ry = [], rz = [];
    for (let j = 0; j <= nLon; j++) {
      const lam = (2 * Math.PI * j) / nLon;
      rx.push(R * Math.cos(phi) * Math.cos(lam));
      ry.push(R * Math.cos(phi) * Math.sin(lam));
      rz.push(R * Math.sin(phi));
    }
    x.push(rx); y.push(ry); z.push(rz);
  }
  return {
    type: "surface",
    x, y, z,
    colorscale: [[0, "#0d0d0d"], [1, "#1e1e1e"]],
    showscale: false,
    opacity: 0.92,
    hoverinfo: "skip",
    contours: {
      x: { show: true, color: "#2b2b2b", width: 1 },
      y: { show: true, color: "#2b2b2b", width: 1 },
      z: { show: true, color: "#2b2b2b", width: 1 },
    },
    name: "Earth",
  };
}

function build3DSegments(edges, sats) {
  const x = [], y = [], z = [];
  for (const e of edges) {
    const a = sats[e[0]], b = sats[e[1]];
    if (!a || !b) continue;
    x.push(a.ecef_x_km, b.ecef_x_km, null);
    y.push(a.ecef_y_km, b.ecef_y_km, null);
    z.push(a.ecef_z_km, b.ecef_z_km, null);
  }
  return { x, y, z };
}

function build2DSegments(edges, sats) {
  const lon = [], lat = [];
  for (const e of edges) {
    const a = sats[e[0]], b = sats[e[1]];
    if (!a || !b) continue;
    // Skip antimeridian wrap lines to keep 2D projection crisp
    if (Math.abs(a.longitude_deg - b.longitude_deg) > 180) continue;
    lon.push(a.longitude_deg, b.longitude_deg, null);
    lat.push(a.latitude_deg, b.latitude_deg, null);
  }
  return { lon, lat };
}

function renderMainTopology(data) {
  const showAll = $("show-all-links").checked;
  const showMST = $("show-mst").checked;
  const showCrit = $("show-critical").checked;
  const sats = data.satellites;
  const activeSats = sats.filter((s) => s.active);
  const failedSats = sats.filter((s) => !s.active);
  const critSats = sats.filter((s) => s.active && s.is_articulation);

  const truncNote = data.edges_truncated
    ? ` (showing ${fmtInt(data.edges.length)} of ${fmtInt(data.total_edges)} edges; algorithms ran on all ${fmtInt(data.total_edges)})`
    : "";
  $("topo-caption").textContent =
    (STATE.viewMode === "3d"
      ? "3D Earth-centered ECEF geometry with feasible ISLs and optimal MST backbone"
      : "2D Equirectangular ground-track projection with feasible ISLs and MST backbone") + truncNote;

  const traces = [];
  if (STATE.viewMode === "3d") {
    traces.push(buildEarthSphereTrace(data.meta.earth_radius_km));

    if (showAll && data.edges.length) {
      const seg = build3DSegments(data.edges, sats);
      traces.push({
        type: "scatter3d",
        mode: "lines",
        x: seg.x, y: seg.y, z: seg.z,
        line: { color: "rgba(180,180,180,0.22)", width: 1.2 },
        hoverinfo: "skip",
        name: "Feasible Links",
      });
    }

    if (showMST && data.mst.kruskal.edges.length) {
      const seg = build3DSegments(data.mst.kruskal.edges, sats);
      traces.push({
        type: "scatter3d",
        mode: "lines",
        x: seg.x, y: seg.y, z: seg.z,
        line: { color: "#ffffff", width: 3.2 },
        hoverinfo: "skip",
        name: "MST Backbone",
      });
    }

    traces.push({
      type: "scatter3d",
      mode: "markers",
      x: activeSats.map((s) => s.ecef_x_km),
      y: activeSats.map((s) => s.ecef_y_km),
      z: activeSats.map((s) => s.ecef_z_km),
      text: activeSats.map(
        (s) => `${s.sat_id} (${s.name})<br>Deg: ${s.degree} · Alt: ${fmtNum(s.altitude_km, 0)} km<br>Lat/Lon: ${fmtNum(s.latitude_deg, 1)}°, ${fmtNum(s.longitude_deg, 1)}°`
      ),
      hoverinfo: "text",
      marker: { size: sats.length > 150 ? 3.2 : 4.8, color: "#ffffff", line: { color: "#000000", width: 0.6 } },
      name: "Active Satellites",
    });

    if (showCrit && critSats.length) {
      traces.push({
        type: "scatter3d",
        mode: "markers",
        x: critSats.map((s) => s.ecef_x_km),
        y: critSats.map((s) => s.ecef_y_km),
        z: critSats.map((s) => s.ecef_z_km),
        text: critSats.map((s) => `CUT VERTEX: ${s.sat_id}`),
        hoverinfo: "text",
        marker: { size: 7.5, color: "#000000", symbol: "diamond", line: { color: "#ffffff", width: 2 } },
        name: "Articulation Points",
      });
    }

    if (failedSats.length) {
      traces.push({
        type: "scatter3d",
        mode: "markers",
        x: failedSats.map((s) => s.ecef_x_km),
        y: failedSats.map((s) => s.ecef_y_km),
        z: failedSats.map((s) => s.ecef_z_km),
        text: failedSats.map((s) => `DISABLED: ${s.sat_id}`),
        hoverinfo: "text",
        marker: { size: 6, color: "#737373", symbol: "x" },
        name: "Disabled Satellites",
      });
    }

    Plotly.react(
      "main-topology-plot",
      traces,
      {
        ...BASE_LAYOUT,
        margin: { l: 0, r: 0, t: 0, b: 0 },
        scene: {
          bgcolor: "#000000",
          xaxis: { visible: false },
          yaxis: { visible: false },
          zaxis: { visible: false },
          aspectmode: "data",
          camera: { eye: { x: 1.55, y: 1.35, z: 0.9 } },
        },
        legend: { x: 0.01, y: 0.98, bgcolor: "rgba(0,0,0,0.7)", bordercolor: "#333", borderwidth: 1 },
      },
      PLOT_CFG
    );
  } else {
    if (showAll && data.edges.length) {
      const seg = build2DSegments(data.edges, sats);
      traces.push({
        type: "scatter",
        mode: "lines",
        x: seg.lon, y: seg.lat,
        line: { color: "rgba(180,180,180,0.22)", width: 1 },
        hoverinfo: "skip",
        name: "Feasible Links",
      });
    }
    if (showMST && data.mst.kruskal.edges.length) {
      const seg = build2DSegments(data.mst.kruskal.edges, sats);
      traces.push({
        type: "scatter",
        mode: "lines",
        x: seg.lon, y: seg.lat,
        line: { color: "#ffffff", width: 2.2 },
        hoverinfo: "skip",
        name: "MST Backbone",
      });
    }
    traces.push({
      type: "scatter",
      mode: "markers",
      x: activeSats.map((s) => s.longitude_deg),
      y: activeSats.map((s) => s.latitude_deg),
      text: activeSats.map((s) => `${s.sat_id} · Deg ${s.degree} · Alt ${fmtNum(s.altitude_km, 0)} km`),
      hoverinfo: "text",
      marker: { size: sats.length > 150 ? 5 : 7, color: "#ffffff", line: { color: "#000000", width: 1 } },
      name: "Active Satellites",
    });
    if (showCrit && critSats.length) {
      traces.push({
        type: "scatter",
        mode: "markers",
        x: critSats.map((s) => s.longitude_deg),
        y: critSats.map((s) => s.latitude_deg),
        text: critSats.map((s) => `CUT VERTEX: ${s.sat_id}`),
        hoverinfo: "text",
        marker: { size: 11, color: "#000000", symbol: "diamond", line: { color: "#ffffff", width: 2 } },
        name: "Articulation Points",
      });
    }
    if (failedSats.length) {
      traces.push({
        type: "scatter",
        mode: "markers",
        x: failedSats.map((s) => s.longitude_deg),
        y: failedSats.map((s) => s.latitude_deg),
        text: failedSats.map((s) => `DISABLED: ${s.sat_id}`),
        hoverinfo: "text",
        marker: { size: 9, color: "#737373", symbol: "x" },
        name: "Disabled Satellites",
      });
    }
    Plotly.react(
      "main-topology-plot",
      traces,
      {
        ...BASE_LAYOUT,
        xaxis: { ...BASE_LAYOUT.xaxis, title: "Longitude (°)", range: [-180, 180], dtick: 60 },
        yaxis: { ...BASE_LAYOUT.yaxis, title: "Latitude (°)", range: [-90, 90], dtick: 30 },
      },
      PLOT_CFG
    );
  }
}

function renderDegreeHistogram(data) {
  Plotly.react(
    "degree-plot",
    [
      {
        type: "histogram",
        x: data.degrees,
        marker: { color: "#ffffff", line: { color: "#000000", width: 1 } },
      },
    ],
    {
      ...BASE_LAYOUT,
      xaxis: { ...BASE_LAYOUT.xaxis, title: "Node Degree (Active Links)" },
      yaxis: { ...BASE_LAYOUT.yaxis, title: "Satellite Count" },
      bargap: 0.08,
    },
    PLOT_CFG
  );
}

function renderExclusions(data) {
  const ex = data.exclusions;
  const labels = ["Active Links", "Out of Range", "Earth LOS Blocked", "Terminal Cap", "Manually Cut"];
  const vals = [data.total_edges, ex.range, ex.los, ex.terminals, ex.manual];
  Plotly.react(
    "exclusion-plot",
    [
      {
        type: "bar",
        x: labels,
        y: vals,
        marker: {
          color: ["#ffffff", "#525252", "#737373", "#a3a3a3", "#262626"],
          line: { color: "#ffffff", width: 1 },
        },
        text: vals.map((v) => fmtInt(v)),
        textposition: "outside",
        textfont: { color: "#e5e5e5", size: 11 },
      },
    ],
    {
      ...BASE_LAYOUT,
      yaxis: { ...BASE_LAYOUT.yaxis, title: "Satellite Pairs" },
    },
    PLOT_CFG
  );
}

/* -------------------------------------------------------- Network Explorer */
function renderExplorer(data) {
  const sats = data.satellites;
  const sel = $("explorer-sat-select");
  const prev = sel.value;
  sel.innerHTML = sats
    .map((s) => `<option value="${s.index}">${s.sat_id} — ${s.name}${s.active ? "" : " [DISABLED]"}</option>`)
    .join("");
  if (prev && Number(prev) < sats.length) sel.value = prev;
  updateSatInspector();

  const art = data.critical.articulation_points;
  const bridges = data.critical.bridges;
  $("critical-summary").innerHTML = `
    <div class="kpi-card"><div class="kpi-label">Articulation Points</div><div class="kpi-value">${art.length}</div></div>
    <div class="kpi-card"><div class="kpi-label">Bridge Links</div><div class="kpi-value">${bridges.length}</div></div>
  `;
  $("art-list").innerHTML = art.length
    ? art.map((i) => `<span class="chip">${sats[i]?.sat_id ?? i}</span>`).join("")
    : `<span class="mono-note">None — graph is 2-vertex-connected (or fragmented without cut nodes)</span>`;
  $("bridge-list").innerHTML = bridges.length
    ? bridges.map(([a, b]) => `<span class="chip">${sats[a]?.sat_id} ↔ ${sats[b]?.sat_id}</span>`).join("")
    : `<span class="mono-note">None — no single link failure splits a component</span>`;

  renderTelemetryTable(sats);
}

function updateSatInspector() {
  const data = STATE.network;
  if (!data) return;
  const idx = Number($("explorer-sat-select").value || 0);
  const sat = data.satellites[idx];
  if (!sat) return;

  $("sat-detail-cards").innerHTML = `
    <div class="kpi-card"><div class="kpi-label">Status</div><div class="kpi-value">${sat.active ? "ACTIVE" : "OFFLINE"}</div></div>
    <div class="kpi-card"><div class="kpi-label">Degree</div><div class="kpi-value">${sat.degree}</div></div>
    <div class="kpi-card"><div class="kpi-label">Altitude</div><div class="kpi-value">${fmtNum(sat.altitude_km, 1)} km</div></div>
    <div class="kpi-card"><div class="kpi-label">Velocity</div><div class="kpi-value">${fmtNum(sat.velocity_km_s, 2)} km/s</div></div>
  `;

  const mstSet = new Set(data.mst.kruskal.edges.map((e) => `${Math.min(e[0], e[1])}-${Math.max(e[0], e[1])}`));
  const inc = data.edges.filter((e) => e[0] === idx || e[1] === idx);
  const tbody = $("incident-links-table").querySelector("tbody");
  tbody.innerHTML = inc.length
    ? inc
        .map((e) => {
          const nb = e[0] === idx ? e[1] : e[0];
          const key = `${Math.min(e[0], e[1])}-${Math.max(e[0], e[1])}`;
          return `<tr>
            <td>${data.satellites[nb].sat_id}</td>
            <td>${fmtNum(e[2], 1)}</td>
            <td>${fmtNum(e[3], 3)}</td>
            <td>${fmtNum(e[4], 4)}</td>
            <td>${fmtNum(e[5], 3)}</td>
            <td>${mstSet.has(key) ? "YES" : "—"}</td>
          </tr>`;
        })
        .join("")
    : `<tr><td colspan="6" style="color:#737373;">No active links</td></tr>`;
}

function renderTelemetryTable(sats) {
  const q = ($("sat-search").value || "").trim().toLowerCase();
  const filtered = q
    ? sats.filter(
        (s) =>
          s.sat_id.toLowerCase().includes(q) ||
          s.name.toLowerCase().includes(q) ||
          String(s.plane).includes(q)
      )
    : sats;
  const tbody = $("telemetry-table").querySelector("tbody");
  tbody.innerHTML = filtered
    .map(
      (s) => `<tr>
        <td>${s.sat_id}</td>
        <td>${s.name}</td>
        <td>${s.active ? (s.is_articulation ? "ACTIVE (CUT)" : "ACTIVE") : "DISABLED"}</td>
        <td>${s.degree}</td>
        <td>${fmtNum(s.altitude_km, 1)}</td>
        <td>${fmtNum(s.latitude_deg, 2)}</td>
        <td>${fmtNum(s.longitude_deg, 2)}</td>
        <td>${fmtNum(s.velocity_km_s, 2)}</td>
        <td>${fmtNum(s.health, 3)}</td>
      </tr>`
    )
    .join("");
}

/* ---------------------------------------------------------- MST Comparison */
function renderMSTComparison(data) {
  const prim = data.mst.prim;
  const kr = data.mst.kruskal;
  const u = data.meta.unit;

  $("mst-kpis").innerHTML = [
    { label: "Prim Total Weight", value: `${fmtNum(prim.total_weight, 2)} ${u}`, sub: `${prim.num_edges} edges · ${fmtNum(prim.runtime_ms, 3)} ms` },
    { label: "Kruskal Total Weight", value: `${fmtNum(kr.total_weight, 2)} ${u}`, sub: `${kr.num_edges} edges · ${fmtNum(kr.runtime_ms, 3)} ms` },
    { label: "Weight Agreement", value: data.mst.weight_diff < 1e-6 ? "EXACT MATCH" : fmtNum(data.mst.weight_diff, 6), sub: `|Δw| = ${data.mst.weight_diff.toExponential(2)}` },
    { label: "Edge Set Match", value: data.mst.identical_edge_set ? "Identical" : "Tie Diff", sub: data.mst.identical_edge_set ? "Unique MST weights" : `${data.mst.only_prim.length} equal-weight tie edges` },
  ]
    .map(
      (c) => `<div class="kpi-card"><div class="kpi-label">${c.label}</div><div class="kpi-value">${c.value}</div><div class="kpi-sub">${c.sub}</div></div>`
    )
    .join("");

  const primOps = prim.operations || {};
  const krOps = kr.operations || {};
  Plotly.react(
    "mst-ops-plot",
    [
      {
        type: "bar",
        name: "Prim (IndexedMinHeap)",
        x: ["Runtime (ms)", "Heap Pops / Finds", "Relaxations / Unions"],
        y: [prim.runtime_ms, primOps.extract_min || 0, primOps.decrease_key || 0],
        marker: { color: "#ffffff" },
      },
      {
        type: "bar",
        name: "Kruskal (MergeSort + DSU)",
        x: ["Runtime (ms)", "Heap Pops / Finds", "Relaxations / Unions"],
        y: [kr.runtime_ms, krOps.dsu_finds || 0, krOps.dsu_unions || 0],
        marker: { color: "#525252", line: { color: "#ffffff", width: 1 } },
      },
    ],
    {
      ...BASE_LAYOUT,
      barmode: "group",
      yaxis: { ...BASE_LAYOUT.yaxis, type: "log", title: "Value / Count (log scale)" },
    },
    PLOT_CFG
  );

  const st = data.mst.stretch;
  $("stretch-summary").innerHTML = `
    <div class="stretch-grid">
      <div><div class="kpi-label">Mean Stretch</div><div class="kpi-value">${st.mean_stretch ? fmtNum(st.mean_stretch, 2) + "×" : "—"}</div></div>
      <div><div class="kpi-label">Median Stretch</div><div class="kpi-value">${st.median_stretch ? fmtNum(st.median_stretch, 2) + "×" : "—"}</div></div>
      <div><div class="kpi-label">Worst-Case Stretch</div><div class="kpi-value">${st.max_stretch ? fmtNum(st.max_stretch, 2) + "×" : "—"}</div></div>
    </div>
    <p class="panel-sub">Evaluated across ${fmtInt(st.sampled_pairs)} active satellite pairs. An MST minimizes total backbone weight (V − c links), not pairwise latency — explaining why shortest paths over the full mesh achieve lower hop delay.</p>
  `;

  $("mst-diff-box").innerHTML = data.mst.identical_edge_set
    ? `<div class="mono-note">Prim and Kruskal produced the exact same ${prim.num_edges} spanning-forest edges.</div>`
    : `<div class="mono-note">Equal-weight ties produced ${data.mst.only_prim.length} alternate edges with identical total cost:</div>
       <div class="mono-note" style="margin-top:6px;">Only in Prim: ${data.mst.only_prim.map(([a, b]) => `${data.satellites[a].sat_id}↔${data.satellites[b].sat_id}`).join(", ")}</div>
       <div class="mono-note">Only in Kruskal: ${data.mst.only_kruskal.map(([a, b]) => `${data.satellites[a].sat_id}↔${data.satellites[b].sat_id}`).join(", ")}</div>`;

  // 2D MST topology plot
  const sats = data.satellites;
  const activeSats = sats.filter((s) => s.active);
  const shared = build2DSegments(kr.edges, sats);
  const traces = [
    {
      type: "scatter",
      mode: "lines",
      x: shared.lon, y: shared.lat,
      line: { color: "#ffffff", width: 2 },
      hoverinfo: "skip",
      name: "Kruskal MST",
    },
    {
      type: "scatter",
      mode: "markers",
      x: activeSats.map((s) => s.longitude_deg),
      y: activeSats.map((s) => s.latitude_deg),
      text: activeSats.map((s) => s.sat_id),
      hoverinfo: "text",
      marker: { size: 6, color: "#000000", line: { color: "#ffffff", width: 1.5 } },
      name: "Satellites",
    },
  ];
  if (!data.mst.identical_edge_set && data.mst.only_prim.length) {
    const diffSeg = build2DSegments(data.mst.only_prim, sats);
    traces.push({
      type: "scatter",
      mode: "lines",
      x: diffSeg.lon, y: diffSeg.lat,
      line: { color: "#a3a3a3", width: 2.5, dash: "dash" },
      hoverinfo: "skip",
      name: "Prim Tie-Break Diff",
    });
  }
  Plotly.react(
    "mst-topology-plot",
    traces,
    {
      ...BASE_LAYOUT,
      xaxis: { ...BASE_LAYOUT.xaxis, title: "Longitude (°)", range: [-180, 180] },
      yaxis: { ...BASE_LAYOUT.yaxis, title: "Latitude (°)", range: [-90, 90] },
    },
    PLOT_CFG
  );
}

/* ------------------------------------------------- Shortest Path Explorer */
function populateRoutingSelectors(data) {
  const active = data.satellites.filter((s) => s.active);
  const srcSel = $("route-src");
  const dstSel = $("route-dst");
  const prevSrc = srcSel.value;
  const prevDst = dstSel.value;
  const opts = active.map((s) => `<option value="${s.index}">${s.sat_id} (${s.name})</option>`).join("");
  srcSel.innerHTML = opts;
  dstSel.innerHTML = opts;
  if (active.length) {
    srcSel.value = active.some((s) => String(s.index) === prevSrc) ? prevSrc : String(active[0].index);
    const defaultDst = active[Math.min(Math.floor(active.length / 2), active.length - 1)].index;
    dstSel.value = active.some((s) => String(s.index) === prevDst) ? prevDst : String(defaultDst);
  }
}

async function computeRoute() {
  if (!STATE.network) return;
  showError(null);
  setBusy(true, "SOLVING ROUTE…");
  try {
    const payload = {
      ...getScenarioPayload(),
      source_sat: Number($("route-src").value),
      target_sat: Number($("route-dst").value),
      algorithm: $("route-algo").value,
    };
    const res = await postJSON("/api/shortest-path", payload);
    STATE.route = res;
    renderRouteResult(res);
  } catch (err) {
    showError(`Shortest-path query failed: ${err.message}`);
  } finally {
    setBusy(false);
  }
}

function renderRouteResult(res) {
  const noteEl = $("route-note");
  if (res.note) {
    noteEl.textContent = res.note;
    noteEl.classList.remove("hidden");
  } else {
    noteEl.classList.add("hidden");
  }

  const checkTxt =
    res.cross_check_algo && res.cross_check_diff !== null
      ? `Verified vs ${res.cross_check_algo} (Δ = ${res.cross_check_diff.toExponential(1)})`
      : `${res.num_reachable}/${res.active_satellites} reachable from source`;

  if (!res.reachable) {
    $("route-kpis").innerHTML = `
      <div class="kpi-card"><div class="kpi-label">Route Status</div><div class="kpi-value">UNREACHABLE</div><div class="kpi-sub">${checkTxt}</div></div>
      <div class="kpi-card"><div class="kpi-label">Algorithm</div><div class="kpi-value">${res.algorithm}</div><div class="kpi-sub">${fmtNum(res.runtime_ms, 3)} ms</div></div>
    `;
    $("route-chain-label").textContent = "No path exists between selected satellites in the current topology";
    $("route-hops-table").querySelector("tbody").innerHTML = "";
    Plotly.purge("route-hops-plot");
    renderRoute3D(null);
    return;
  }

  $("route-kpis").innerHTML = [
    { label: "Optimal Cost", value: `${fmtNum(res.total_cost, 2)} ${res.unit}`, sub: checkTxt },
    { label: "Hop Count", value: `${res.hop_count} hops`, sub: `${res.path_labels.length} satellites traversed` },
    { label: "Total Distance", value: `${fmtNum(res.totals.distance_km, 1)} km`, sub: `Vacuum delay: ${fmtNum(res.totals.delay_ms, 2)} ms` },
    { label: "End-to-End Reliability", value: `${fmtNum(res.totals.reliability * 100, 2)}%`, sub: `${res.algorithm} · ${fmtNum(res.runtime_ms, 3)} ms` },
  ]
    .map(
      (c) => `<div class="kpi-card"><div class="kpi-label">${c.label}</div><div class="kpi-value">${c.value}</div><div class="kpi-sub">${c.sub}</div></div>`
    )
    .join("");

  $("route-chain-label").textContent = res.path_labels.join("  →  ");

  $("route-hops-table").querySelector("tbody").innerHTML = res.hops
    .map(
      (h) => `<tr>
        <td>${h.hop}</td>
        <td>${h.from_id} → ${h.to_id}</td>
        <td>${fmtNum(h.distance_km, 1)}</td>
        <td>${fmtNum(h.delay_ms, 3)}</td>
        <td>${fmtNum(h.reliability, 4)}</td>
        <td>${fmtNum(h.weight, 3)}</td>
      </tr>`
    )
    .join("");

  Plotly.react(
    "route-hops-plot",
    [
      {
        type: "bar",
        x: res.hops.map((h) => `Hop ${h.hop}`),
        y: res.hops.map((h) => h.delay_ms),
        marker: { color: "#ffffff" },
        text: res.hops.map((h) => `${fmtNum(h.delay_ms, 2)} ms`),
        textposition: "outside",
        textfont: { color: "#e5e5e5", size: 11 },
        name: "Vacuum Delay (ms)",
      },
    ],
    {
      ...BASE_LAYOUT,
      margin: { l: 48, r: 16, t: 24, b: 36 },
      yaxis: { ...BASE_LAYOUT.yaxis, title: "Delay (ms)" },
    },
    PLOT_CFG
  );

  renderRoute3D(res.path_sats);
}

function renderRoute3D(pathSats) {
  const data = STATE.network;
  if (!data) return;
  const sats = data.satellites;
  const activeSats = sats.filter((s) => s.active);
  const traces = [buildEarthSphereTrace(data.meta.earth_radius_km)];

  if (data.edges.length) {
    const seg = build3DSegments(data.edges, sats);
    traces.push({
      type: "scatter3d",
      mode: "lines",
      x: seg.x, y: seg.y, z: seg.z,
      line: { color: "rgba(150,150,150,0.16)", width: 1 },
      hoverinfo: "skip",
      name: "All Links",
    });
  }
  traces.push({
    type: "scatter3d",
    mode: "markers",
    x: activeSats.map((s) => s.ecef_x_km),
    y: activeSats.map((s) => s.ecef_y_km),
    z: activeSats.map((s) => s.ecef_z_km),
    text: activeSats.map((s) => s.sat_id),
    hoverinfo: "text",
    marker: { size: 3.5, color: "#737373" },
    name: "Other Satellites",
  });

  if (pathSats && pathSats.length) {
    const pts = pathSats.map((i) => sats[i]);
    traces.push({
      type: "scatter3d",
      mode: "lines+markers",
      x: pts.map((s) => s.ecef_x_km),
      y: pts.map((s) => s.ecef_y_km),
      z: pts.map((s) => s.ecef_z_km),
      text: pts.map((s, k) => `${k === 0 ? "SRC" : k === pts.length - 1 ? "DST" : "HOP " + k}: ${s.sat_id}`),
      hoverinfo: "text",
      line: { color: "#ffffff", width: 6 },
      marker: { size: 7, color: "#ffffff", symbol: "circle", line: { color: "#000000", width: 1.5 } },
      name: "Optimal Route",
    });
  }

  Plotly.react(
    "route-plot",
    traces,
    {
      ...BASE_LAYOUT,
      margin: { l: 0, r: 0, t: 0, b: 0 },
      scene: {
        bgcolor: "#000000",
        xaxis: { visible: false },
        yaxis: { visible: false },
        zaxis: { visible: false },
        aspectmode: "data",
        camera: { eye: { x: 1.5, y: 1.3, z: 0.9 } },
      },
      legend: { x: 0.01, y: 0.98, bgcolor: "rgba(0,0,0,0.7)", bordercolor: "#333", borderwidth: 1 },
    },
    PLOT_CFG
  );
}

/* ------------------------------------------- Dynamic Simulation & Failures */
function renderDynamicPanel(data) {
  $("sim-clock-badge").textContent = `T + ${fmtNum(STATE.time_s / 60, 1)} min`;

  const satSel = $("fail-sat-select");
  satSel.innerHTML = data.satellites
    .map((s) => `<option value="${s.index}">${s.sat_id} (${s.active ? "Active" : "DISABLED"})</option>`)
    .join("");

  const linkSel = $("fail-link-select");
  const sampleEdges = data.edges.slice(0, 200);
  linkSel.innerHTML = sampleEdges.length
    ? sampleEdges
        .map((e) => `<option value="${e[0]}:${e[1]}">${data.satellites[e[0]].sat_id} ↔ ${data.satellites[e[1]].sat_id} (${fmtNum(e[2], 0)} km)</option>`)
        .join("")
    : `<option value="">No active links</option>`;

  const faultParts = [];
  if (STATE.failed.length) faultParts.push(`Disabled sats: ${STATE.failed.map((i) => data.satellites[i]?.sat_id ?? i).join(", ")}`);
  if (STATE.disabled_links.length) faultParts.push(`Cut links: ${STATE.disabled_links.length}`);
  $("active-faults-summary").textContent = faultParts.length ? faultParts.join("  ·  ") : "No active faults";

  // History plot + table
  const hist = STATE.history;
  Plotly.react(
    "history-plot",
    [
      {
        type: "scatter",
        mode: "lines+markers",
        x: hist.map((h) => h.step),
        y: hist.map((h) => h.links),
        name: "Active Links",
        line: { color: "#ffffff", width: 2 },
        marker: { size: 6 },
      },
      {
        type: "scatter",
        mode: "lines+markers",
        x: hist.map((h) => h.step),
        y: hist.map((h) => h.reachable_pct),
        yaxis: "y2",
        name: "Reachable Pairs (%)",
        line: { color: "#a3a3a3", width: 2, dash: "dash" },
        marker: { size: 6, symbol: "square" },
      },
    ],
    {
      ...BASE_LAYOUT,
      xaxis: { ...BASE_LAYOUT.xaxis, title: "Simulation Step", dtick: 1 },
      yaxis: { ...BASE_LAYOUT.yaxis, title: "Active Links" },
      yaxis2: {
        title: "Reachable Pairs (%)",
        overlaying: "y",
        side: "right",
        range: [0, 105],
        gridcolor: "transparent",
        linecolor: "#333333",
      },
    },
    PLOT_CFG
  );

  $("history-table").querySelector("tbody").innerHTML = hist
    .map(
      (h) => `<tr>
        <td>${h.step}</td>
        <td>${fmtNum(h.time_min, 1)}</td>
        <td>${h.action}</td>
        <td>${h.active}</td>
        <td>${h.links}</td>
        <td>${h.components}</td>
        <td>${fmtNum(h.reachable_pct, 1)}%</td>
        <td>${fmtNum(h.msf_weight, 1)} ${h.unit}</td>
      </tr>`
    )
    .join("");
}

async function runResilience() {
  showError(null);
  setBusy(true, "RUNNING RESILIENCE…");
  try {
    const res = await postJSON("/api/resilience", {
      ...getScenarioPayload(),
      strategies: ["random", "degree", "cut"],
      steps: 12,
      max_fraction: 0.5,
    });
    const noteEl = $("resilience-note");
    if (res.note) {
      noteEl.textContent = res.note;
      noteEl.classList.remove("hidden");
    } else {
      noteEl.classList.add("hidden");
    }

    const styles = {
      random: { name: "Random Faults", color: "#ffffff", dash: "solid", symbol: "circle" },
      degree: { name: "Adaptive Highest-Degree", color: "#b3b3b3", dash: "dash", symbol: "square" },
      cut: { name: "Tarjan Cut-Vertex Attack", color: "#737373", dash: "dot", symbol: "diamond" },
    };

    const reachTraces = [];
    const compTraces = [];
    for (const [strat, rows] of Object.entries(res.curves)) {
      const st = styles[strat] || { name: strat, color: "#fff", dash: "solid", symbol: "circle" };
      const x = rows.map((r) => r.removed_fraction * 100);
      reachTraces.push({
        type: "scatter",
        mode: "lines+markers",
        x,
        y: rows.map((r) => r.reachable_pair_fraction * 100),
        name: st.name,
        line: { color: st.color, width: 2.2, dash: st.dash },
        marker: { size: 6, symbol: st.symbol },
      });
      compTraces.push({
        type: "scatter",
        mode: "lines+markers",
        x,
        y: rows.map((r) => r.largest_component_fraction * 100),
        name: st.name,
        line: { color: st.color, width: 2.2, dash: st.dash },
        marker: { size: 6, symbol: st.symbol },
      });
    }

    Plotly.react(
      "resilience-reach-plot",
      reachTraces,
      {
        ...BASE_LAYOUT,
        title: { text: "Reachable Satellite Pairs (%)", font: { size: 13 } },
        xaxis: { ...BASE_LAYOUT.xaxis, title: "Failed Satellites (%)" },
        yaxis: { ...BASE_LAYOUT.yaxis, title: "Reachable Pairs (%)", range: [0, 105] },
      },
      PLOT_CFG
    );
    Plotly.react(
      "resilience-comp-plot",
      compTraces,
      {
        ...BASE_LAYOUT,
        title: { text: "Largest Connected Component (% of V)", font: { size: 13 } },
        xaxis: { ...BASE_LAYOUT.xaxis, title: "Failed Satellites (%)" },
        yaxis: { ...BASE_LAYOUT.yaxis, title: "Largest Component (%)", range: [0, 105] },
      },
      PLOT_CFG
    );
  } catch (err) {
    showError(`Resilience analysis failed: ${err.message}`);
  } finally {
    setBusy(false);
  }
}

/* ------------------------------------------------------------- Benchmarks */
async function loadBenchmarks() {
  if (STATE.benchmarks) {
    renderBenchmarks();
    return;
  }
  try {
    const res = await fetch("/api/benchmarks");
    STATE.benchmarks = await res.json();
    renderBenchmarks();
  } catch (err) {
    showError(`Failed to load benchmarks: ${err.message}`);
  }
}

function renderBenchmarks() {
  const b = STATE.benchmarks;
  if (!b) return;
  const fam = STATE.benchFamily;
  const env = b.environment || {};
  if (env.python) {
    $("bench-env-caption").textContent = `Measured on Python ${env.python} (${env.platform || "local"}) · ${env.arguments?.trials || 7} timed trials per point`;
  }

  const rows = b.summary.filter((r) => r.family === fam);
  const byAlgo = (name) => rows.filter((r) => r.algorithm === name).sort((a, c) => a.V - c.V);

  const mstAlgos = [
    { key: "prim", label: "Prim (IndexedMinHeap)", color: "#ffffff", dash: "solid", sym: "circle" },
    { key: "kruskal", label: "Kruskal (MergeSort + DSU)", color: "#b3b3b3", dash: "dash", sym: "square" },
    { key: "kruskal_timsort", label: "Kruskal (Timsort + DSU)", color: "#737373", dash: "dot", sym: "triangle-up" },
  ];
  Plotly.react(
    "bench-mst-plot",
    mstAlgos.map((a) => {
      const pts = byAlgo(a.key);
      return {
        type: "scatter",
        mode: "lines+markers",
        x: pts.map((p) => p.V),
        y: pts.map((p) => p.median_s * 1000),
        name: a.label,
        line: { color: a.color, width: 2.2, dash: a.dash },
        marker: { size: 7, symbol: a.sym },
      };
    }),
    {
      ...BASE_LAYOUT,
      title: { text: `MST Runtime Scaling (${fam})`, font: { size: 13 } },
      xaxis: { ...BASE_LAYOUT.xaxis, type: "log", title: "Vertices V (log)" },
      yaxis: { ...BASE_LAYOUT.yaxis, type: "log", title: "Median Runtime (ms, log)" },
    },
    PLOT_CFG
  );

  const spAlgos = [
    { key: "dijkstra", label: "Dijkstra (Single Source)", color: "#ffffff", dash: "solid", sym: "circle" },
    { key: "dijkstra_apsp", label: "Repeated Dijkstra (APSP)", color: "#d4d4d4", dash: "dash", sym: "square" },
    { key: "floyd_warshall", label: "Floyd-Warshall (Python)", color: "#8c8c8c", dash: "dot", sym: "diamond" },
    { key: "floyd_warshall_numpy", label: "Floyd-Warshall (NumPy)", color: "#525252", dash: "dashdot", sym: "triangle-up" },
  ];
  Plotly.react(
    "bench-sp-plot",
    spAlgos.map((a) => {
      const pts = byAlgo(a.key);
      return {
        type: "scatter",
        mode: "lines+markers",
        x: pts.map((p) => p.V),
        y: pts.map((p) => p.median_s * 1000),
        name: a.label,
        line: { color: a.color, width: 2.2, dash: a.dash },
        marker: { size: 7, symbol: a.sym },
      };
    }),
    {
      ...BASE_LAYOUT,
      title: { text: `Shortest-Path Runtime Scaling (${fam})`, font: { size: 13 } },
      xaxis: { ...BASE_LAYOUT.xaxis, type: "log", title: "Vertices V (log)" },
      yaxis: { ...BASE_LAYOUT.yaxis, type: "log", title: "Median Runtime (ms, log)" },
    },
    PLOT_CFG
  );

  // Memory plot
  const memAlgos = [
    { key: "prim", label: "Prim", color: "#ffffff", dash: "solid" },
    { key: "kruskal", label: "Kruskal", color: "#b3b3b3", dash: "dash" },
    { key: "dijkstra", label: "Dijkstra (SSSP)", color: "#737373", dash: "dot" },
    { key: "floyd_warshall", label: "Floyd-Warshall", color: "#d4d4d4", dash: "dashdot" },
  ];
  Plotly.react(
    "bench-mem-plot",
    memAlgos.map((a) => {
      const pts = byAlgo(a.key);
      return {
        type: "scatter",
        mode: "lines+markers",
        x: pts.map((p) => p.V),
        y: pts.map((p) => p.peak_mem_kib),
        name: a.label,
        line: { color: a.color, width: 2, dash: a.dash },
        marker: { size: 6 },
      };
    }),
    {
      ...BASE_LAYOUT,
      xaxis: { ...BASE_LAYOUT.xaxis, type: "log", title: "Vertices V (log)" },
      yaxis: { ...BASE_LAYOUT.yaxis, type: "log", title: "Peak Memory (KiB, log)" },
    },
    PLOT_CFG
  );

  // Complexity fit table
  const fits = b.fits.filter((f) => f.family === fam);
  $("bench-fit-table").querySelector("tbody").innerHTML = fits
    .map(
      (f) => `<tr>
        <td>${f.algorithm}</td>
        <td>${f.model}</td>
        <td>${fmtNum(f.log_r2, 4)}</td>
        <td>${fmtNum(f.loglog_slope_vs_V, 2)}</td>
        <td>${fmtNum(f.loglog_slope_V_ge_100, 2)}</td>
      </tr>`
    )
    .join("");

  // Correctness table
  $("bench-checks-table").querySelector("tbody").innerHTML = b.checks
    .map(
      (c) => `<tr>
        <td>${c.family}</td>
        <td>${c.V}</td>
        <td>${fmtInt(c.E)}</td>
        <td>${c.components}</td>
        <td>${fmtNum(c.prim_weight, 2)}</td>
        <td>${fmtNum(c.kruskal_weight, 2)}</td>
        <td>${c.mst_match ? "PASS" : "FAIL"}</td>
        <td>${c.sp_match ? "PASS" : "FAIL"}</td>
      </tr>`
    )
    .join("");
}

/* ----------------------------------------------------------- Documentation */
async function loadDocs() {
  if (!STATE.docs) {
    try {
      const res = await fetch("/api/docs");
      STATE.docs = await res.json();
    } catch (err) {
      $("doc-content").textContent = `Could not load docs: ${err.message}`;
      return;
    }
  }
  const md = STATE.docs[STATE.activeDoc] || "";
  $("doc-content").innerHTML = window.marked ? window.marked.parse(md) : `<pre>${md}</pre>`;
}

/* -------------------------------------------------------------- Event Wire */
function wireEvents() {
  // Data Mode toggle
  $("mode-toggle").addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    STATE.mode = btn.dataset.mode;
    $("mode-toggle").querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
    $("sim-controls").classList.toggle("hidden", STATE.mode !== "simulated");
    $("tle-controls").classList.toggle("hidden", STATE.mode !== "tle");
    if (STATE.mode === "tle" && $("tle-group").value === "gps-ops") {
      $("max-range").value = 25000;
      $("range-val").textContent = "25,000 km";
    }
  });

  // Auto-adjust range when switching TLE group to MEO GPS
  $("tle-group").addEventListener("change", () => {
    if ($("tle-group").value === "gps-ops") {
      $("max-range").value = 25000;
      $("range-val").textContent = "25,000 km";
    } else {
      $("max-range").value = 5000;
      $("range-val").textContent = "5,000 km";
    }
  });

  // Live range slider labels
  $("altitude").addEventListener("input", (e) => ($("altitude-val").textContent = `${e.target.value} km`));
  $("inclination").addEventListener("input", (e) => ($("inclination-val").textContent = `${e.target.value}°`));
  $("tle-max").addEventListener("input", (e) => ($("tle-max-val").textContent = e.target.value));
  $("max-range").addEventListener("input", (e) => ($("range-val").textContent = `${fmtInt(e.target.value)} km`));
  $("cost-alpha").addEventListener("input", (e) => ($("alpha-val").textContent = Number(e.target.value).toFixed(2)));
  $("kmax").addEventListener("input", (e) => ($("kmax-val").textContent = e.target.value === "0" ? "Unlimited" : e.target.value));
  $("weight-model").addEventListener("change", (e) => {
    $("alpha-field").style.display = e.target.value === "cost" ? "flex" : "none";
  });

  // Recompute button (resets dynamic faults & clock when scenario changes)
  $("apply-btn").addEventListener("click", () => {
    STATE.time_s = 0;
    STATE.failed = [];
    STATE.disabled_links = [];
    refreshNetwork("configure scenario", true);
  });

  // Navigation tabs
  $("nav-tabs").addEventListener("click", (e) => {
    const btn = e.target.closest(".tab");
    if (!btn) return;
    const target = btn.dataset.tab;
    $("nav-tabs").querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b === btn));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${target}`));

    if (target === "benchmarks") loadBenchmarks();
    if (target === "docs") loadDocs();
    if (target === "routing" && !STATE.route && STATE.network) computeRoute();
    // Trigger resize so Plotly plots inside newly visible tabs fill width
    setTimeout(() => window.dispatchEvent(new Event("resize")), 40);
  });

  // Dashboard topology controls
  $("view-toggle").addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    STATE.viewMode = btn.dataset.view;
    $("view-toggle").querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
    if (STATE.network) renderMainTopology(STATE.network);
  });
  ["show-all-links", "show-mst", "show-critical"].forEach((id) => {
    $(id).addEventListener("change", () => {
      if (STATE.network) renderMainTopology(STATE.network);
    });
  });

  // Explorer controls
  $("explorer-sat-select").addEventListener("change", updateSatInspector);
  $("sat-search").addEventListener("input", () => {
    if (STATE.network) renderTelemetryTable(STATE.network.satellites);
  });

  // Shortest-path controls
  $("compute-route-btn").addEventListener("click", computeRoute);
  $("swap-route-btn").addEventListener("click", () => {
    const tmp = $("route-src").value;
    $("route-src").value = $("route-dst").value;
    $("route-dst").value = tmp;
    computeRoute();
  });

  // Dynamic simulation controls
  document.querySelectorAll(".step-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const dt = Number(btn.dataset.dt);
      STATE.time_s += dt;
      refreshNetwork(`advance +${dt / 60} min`, false);
    });
  });
  $("reset-clock-btn").addEventListener("click", () => {
    STATE.time_s = 0;
    refreshNetwork("reset clock t=0", false);
  });
  $("toggle-sat-btn").addEventListener("click", () => {
    const idx = Number($("fail-sat-select").value);
    const pos = STATE.failed.indexOf(idx);
    const id = STATE.network?.satellites[idx]?.sat_id || idx;
    if (pos >= 0) {
      STATE.failed.splice(pos, 1);
      refreshNetwork(`restore ${id}`, false);
    } else {
      STATE.failed.push(idx);
      refreshNetwork(`disable ${id}`, false);
    }
  });
  $("disable-link-btn").addEventListener("click", () => {
    const val = $("fail-link-select").value;
    if (!val) return;
    const [a, b] = val.split(":").map(Number);
    const pair = [Math.min(a, b), Math.max(a, b)];
    if (!STATE.disabled_links.some((p) => p[0] === pair[0] && p[1] === pair[1])) {
      STATE.disabled_links.push(pair);
      refreshNetwork(`cut link ${STATE.network.satellites[pair[0]].sat_id}↔${STATE.network.satellites[pair[1]].sat_id}`, false);
    }
  });
  $("restore-all-btn").addEventListener("click", () => {
    STATE.failed = [];
    STATE.disabled_links = [];
    refreshNetwork("restore all faults", false);
  });
  $("run-resilience-btn").addEventListener("click", runResilience);

  // Benchmarks family toggle
  $("bench-family-toggle").addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    STATE.benchFamily = btn.dataset.family;
    $("bench-family-toggle").querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
    renderBenchmarks();
  });

  // Docs sub-tabs
  $("doc-toggle").addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    STATE.activeDoc = btn.dataset.doc;
    $("doc-toggle").querySelectorAll(".seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
    loadDocs();
  });
}

document.addEventListener("DOMContentLoaded", () => {
  wireEvents();
  refreshNetwork("initialise", true);
});

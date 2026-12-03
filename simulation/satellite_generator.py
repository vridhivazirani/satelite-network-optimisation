"""Simulated satellite constellations (Mode 1).

Orbits are idealised **circular Keplerian orbits** (no J2, drag or
perturbations). For a satellite with orbital radius r = R_E + h, inclination
i, right ascension of the ascending node Ω and argument of latitude u(t):

    n    = sqrt(μ / r³)                 mean motion (rad/s)
    v    = sqrt(μ / r)                  orbital speed (km/s)
    u(t) = u₀ + n t
    r_ECI = r · [ cosΩ cos u − sinΩ sin u cos i,
                  sinΩ cos u + cosΩ sin u cos i,
                  sin u sin i ]

Satellites are laid out as a **Walker constellation** i:T/P/F (T satellites
in P equally spaced planes, inter-plane phasing F), the pattern used by many
real LEO designs. A "random" layout is also available for unstructured tests.
Everything here is synthetic and labelled as such.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import List, Optional

import numpy as np

from core.constants import EARTH_MU_KM3_S2, EARTH_RADIUS_KM, EARTH_ROTATION_RAD_S
from simulation.geometry import ecef_to_latlon, eci_to_ecef

PRESET_SIZES = (10, 25, 50, 100, 250, 500)


@dataclass
class Satellite:
    sat_id: str
    name: str
    altitude_km: float
    inclination_deg: float
    raan_deg: float
    arg_latitude0_deg: float
    plane: int
    health: float = 1.0          # simulated terminal health factor in (0, 1]
    source: str = "simulated"
    norad_id: Optional[int] = None

    @property
    def radius_km(self) -> float:
        return EARTH_RADIUS_KM + self.altitude_km

    @property
    def velocity_km_s(self) -> float:
        return math.sqrt(EARTH_MU_KM3_S2 / self.radius_km)

    @property
    def period_min(self) -> float:
        return 2 * math.pi * math.sqrt(self.radius_km ** 3 / EARTH_MU_KM3_S2) / 60.0


class ConstellationModel:
    """Interface for anything that can report satellite positions over time."""

    satellites: List[Satellite]
    label: str = "constellation"

    @property
    def size(self) -> int:
        return len(self.satellites)

    def positions_eci(self, t_s: float) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def velocities_eci(self, t_s: float) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def sidereal_angle(self, t_s: float) -> float:  # pragma: no cover - abstract
        raise NotImplementedError

    def epoch_description(self, t_s: float) -> str:
        return f"T+{t_s / 60:.1f} min (simulation clock)"

    def state_rows(self, t_s: float) -> List[dict]:
        """Per-satellite records: identity, orbital elements, lat/lon, speed."""
        r = self.positions_eci(t_s)
        v = self.velocities_eci(t_s)
        ecef = eci_to_ecef(r, self.sidereal_angle(t_s))
        lat, lon, alt = ecef_to_latlon(ecef)
        speed = np.linalg.norm(v, axis=1)
        rows: List[dict] = []
        for k, s in enumerate(self.satellites):
            rows.append(
                {
                    "index": k,
                    "sat_id": s.sat_id,
                    "name": s.name,
                    "norad_id": s.norad_id,
                    "source": s.source,
                    "plane": s.plane,
                    "altitude_km": float(alt[k]),
                    "inclination_deg": s.inclination_deg,
                    "latitude_deg": float(lat[k]),
                    "longitude_deg": float(lon[k]),
                    "velocity_km_s": float(speed[k]),
                    "health": s.health,
                    "x_km": float(r[k, 0]),
                    "y_km": float(r[k, 1]),
                    "z_km": float(r[k, 2]),
                    "ecef_x_km": float(ecef[k, 0]),
                    "ecef_y_km": float(ecef[k, 1]),
                    "ecef_z_km": float(ecef[k, 2]),
                }
            )
        return rows

    def state_table(self, t_s: float):
        """Per-satellite DataFrame: identity, orbital elements, lat/lon, speed."""
        import pandas as pd

        cols = [
            "index", "sat_id", "name", "norad_id", "source", "plane",
            "altitude_km", "inclination_deg", "latitude_deg", "longitude_deg",
            "velocity_km_s", "health", "x_km", "y_km", "z_km",
        ]
        rows = [{c: r[c] for c in cols} for r in self.state_rows(t_s)]
        return pd.DataFrame(rows)


@dataclass
class ConstellationConfig:
    num_satellites: int = 50
    altitude_km: float = 550.0
    inclination_deg: float = 53.0
    layout: str = "walker_delta"        # walker_delta | walker_star | random
    num_planes: int = 0                 # 0 → chosen automatically
    phasing: int = 1                    # Walker F parameter
    altitude_jitter_km: float = 0.0     # ± random spread (multi-shell flavour)
    health_min: float = 0.90            # simulated terminal health ∈ [min, 1]
    seed: int = 42

    def to_dict(self) -> dict:
        return asdict(self)


def _auto_planes(n: int) -> int:
    """Divisor of n closest to √n (fall back to round(√n) for primes)."""
    if n <= 3:
        return 1
    root = math.sqrt(n)
    divisors = [d for d in range(2, n) if n % d == 0]
    if not divisors:
        return max(1, round(root))
    return min(divisors, key=lambda d: (abs(d - root), d))


class SimulatedConstellation(ConstellationModel):
    def __init__(self, satellites: List[Satellite], label: str = "Simulated constellation"):
        self.satellites = satellites
        self.label = label
        self._r = np.array([s.radius_km for s in satellites], dtype=float)
        self._inc = np.radians([s.inclination_deg for s in satellites])
        self._raan = np.radians([s.raan_deg for s in satellites])
        self._u0 = np.radians([s.arg_latitude0_deg for s in satellites])
        self._n = np.sqrt(EARTH_MU_KM3_S2 / self._r ** 3) if satellites else np.array([])

    def _frame(self, t_s: float):
        u = self._u0 + self._n * t_s
        return u, np.cos(u), np.sin(u), np.cos(self._raan), np.sin(self._raan), np.cos(self._inc), np.sin(self._inc)

    def positions_eci(self, t_s: float) -> np.ndarray:
        if not self.satellites:
            return np.zeros((0, 3))
        _, cu, su, cO, sO, ci, si = self._frame(t_s)
        r = self._r
        return np.column_stack(
            (r * (cO * cu - sO * su * ci), r * (sO * cu + cO * su * ci), r * su * si)
        )

    def velocities_eci(self, t_s: float) -> np.ndarray:
        if not self.satellites:
            return np.zeros((0, 3))
        _, cu, su, cO, sO, ci, si = self._frame(t_s)
        v = np.sqrt(EARTH_MU_KM3_S2 / self._r)        # d/du of position × r n
        return np.column_stack(
            (v * (-cO * su - sO * cu * ci), v * (-sO * su + cO * cu * ci), v * cu * si)
        )

    def sidereal_angle(self, t_s: float) -> float:
        return (EARTH_ROTATION_RAD_S * t_s) % (2 * math.pi)


def generate_constellation(cfg: ConstellationConfig) -> SimulatedConstellation:
    n = int(cfg.num_satellites)
    if n < 0:
        raise ValueError("num_satellites must be non-negative")
    if cfg.altitude_km <= 0:
        raise ValueError("altitude must be positive")
    rng = np.random.default_rng(cfg.seed)
    sats: List[Satellite] = []

    if cfg.layout == "random":
        for k in range(n):
            alt = cfg.altitude_km + rng.uniform(-cfg.altitude_jitter_km, cfg.altitude_jitter_km)
            sats.append(
                Satellite(
                    sat_id=f"SIM-{k:03d}",
                    name=f"SimSat {k:03d}",
                    altitude_km=float(alt),
                    inclination_deg=float(rng.uniform(0, 98)),
                    raan_deg=float(rng.uniform(0, 360)),
                    arg_latitude0_deg=float(rng.uniform(0, 360)),
                    plane=-1,
                    health=float(rng.uniform(cfg.health_min, 1.0)),
                )
            )
        return SimulatedConstellation(sats, f"Random LEO set ({n} sats, simulated)")

    if cfg.layout not in ("walker_delta", "walker_star"):
        raise ValueError(f"unknown layout {cfg.layout!r}")
    planes = cfg.num_planes if cfg.num_planes > 0 else _auto_planes(n) if n else 1
    planes = max(1, min(planes, max(n, 1)))
    raan_span = 360.0 if cfg.layout == "walker_delta" else 180.0
    per_plane = [n // planes + (1 if p < n % planes else 0) for p in range(planes)]
    k = 0
    for p in range(planes):
        s_count = per_plane[p]
        for j in range(s_count):
            alt = cfg.altitude_km + (
                rng.uniform(-cfg.altitude_jitter_km, cfg.altitude_jitter_km)
                if cfg.altitude_jitter_km > 0
                else 0.0
            )
            phase = 360.0 * j / s_count + 360.0 * cfg.phasing * p / max(n, 1)
            sats.append(
                Satellite(
                    sat_id=f"SIM-{k:03d}",
                    name=f"SimSat P{p:02d}-S{j:02d}",
                    altitude_km=float(alt),
                    inclination_deg=float(cfg.inclination_deg),
                    raan_deg=raan_span * p / planes,
                    arg_latitude0_deg=phase % 360.0,
                    plane=p,
                    health=float(rng.uniform(cfg.health_min, 1.0)),
                )
            )
            k += 1
    kind = "Walker-delta" if cfg.layout == "walker_delta" else "Walker-star"
    label = f"{kind} {cfg.inclination_deg:.0f}°:{n}/{planes}/{cfg.phasing} @ {cfg.altitude_km:.0f} km (simulated)"
    return SimulatedConstellation(sats, label)


CSV_COLUMNS = ["sat_id", "name", "altitude_km", "inclination_deg", "raan_deg", "arg_latitude0_deg", "plane", "health"]


def constellation_to_csv(model: SimulatedConstellation, path: str) -> None:
    import pandas as pd

    df = pd.DataFrame([{c: getattr(s, c) for c in CSV_COLUMNS} for s in model.satellites])
    df.to_csv(path, index=False)


def load_constellation_csv(path_or_buffer) -> SimulatedConstellation:
    """Load satellites (circular-orbit elements) from CSV. Invalid rows raise."""
    import pandas as pd

    df = pd.read_csv(path_or_buffer)
    missing = [c for c in CSV_COLUMNS[:6] if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing columns: {missing}")
    sats = []
    for row in df.itertuples(index=False):
        alt = float(row.altitude_km)
        if not (100.0 <= alt <= 50000.0):
            raise ValueError(f"{row.sat_id}: altitude {alt} km outside 100..50000")
        sats.append(
            Satellite(
                sat_id=str(row.sat_id),
                name=str(row.name),
                altitude_km=alt,
                inclination_deg=float(row.inclination_deg),
                raan_deg=float(row.raan_deg),
                arg_latitude0_deg=float(row.arg_latitude0_deg),
                plane=int(getattr(row, "plane", -1)),
                health=float(getattr(row, "health", 1.0)),
            )
        )
    return SimulatedConstellation(sats, f"CSV constellation ({len(sats)} sats, simulated)")

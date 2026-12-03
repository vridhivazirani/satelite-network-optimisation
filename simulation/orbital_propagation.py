"""Real orbital data (Mode 2): CelesTrak TLEs propagated with SGP4.

What this module does
---------------------
* Downloads Two-Line Element sets from CelesTrak (``gp.php`` endpoint) or
  loads them from a local file / uploaded text.
* Validates every record (line structure, checksums, catalogue-number match,
  SGP4 initialisation) and reports invalid records instead of crashing.
* Propagates positions with the official ``sgp4`` library (TEME frame, km).
* Falls back to bundled TLE snapshots in ``data/`` when offline.

What it does NOT do
-------------------
TLEs describe *orbits only*. They contain no information about inter-satellite
link hardware, pointing, frequency plans or operator routing policy. Any graph
built from TLE positions is a **geometric what-if model**: an edge means "two
satellites are within the chosen range and have line of sight", never "these
satellites actually communicate".
"""

from __future__ import annotations

import math
import os
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import List, Optional, Tuple

import numpy as np
from sgp4.api import WGS72, Satrec, SatrecArray

from core.constants import EARTH_MU_KM3_S2, EARTH_RADIUS_KM
from simulation.geometry import gmst_rad, julian_date
from simulation.satellite_generator import ConstellationModel, Satellite

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
CELESTRAK_URL = "https://celestrak.org/NORAD/elements/gp.php?GROUP={group}&FORMAT=tle"
CELESTRAK_GROUPS = {
    "iridium-NEXT": "Iridium NEXT (LEO, ~780 km)",
    "gps-ops": "GPS operational (MEO, ~20,200 km)",
    "stations": "Space stations (LEO)",
    "oneweb": "OneWeb (LEO, ~1,200 km)",
    "galileo": "Galileo (MEO)",
    "starlink": "Starlink (LEO, very large)",
}


@dataclass
class TLERecord:
    name: str
    line1: str
    line2: str
    satrec: Satrec

    @property
    def norad_id(self) -> int:
        return int(self.satrec.satnum)

    @property
    def epoch(self) -> datetime:
        jd = self.satrec.jdsatepoch + self.satrec.jdsatepochF
        return datetime(2000, 1, 1, 12, tzinfo=timezone.utc) + timedelta(days=jd - 2451545.0)

    @property
    def inclination_deg(self) -> float:
        return math.degrees(self.satrec.inclo)

    @property
    def mean_altitude_km(self) -> float:
        n_rad_s = self.satrec.no_kozai / 60.0          # rad/min → rad/s
        a = (EARTH_MU_KM3_S2 / n_rad_s ** 2) ** (1.0 / 3.0)
        return a - EARTH_RADIUS_KM


def _checksum_ok(line: str) -> bool:
    total = 0
    for ch in line[:68]:
        if ch.isdigit():
            total += int(ch)
        elif ch == "-":
            total += 1
    return line[68].isdigit() and total % 10 == int(line[68])


def validate_tle_lines(line1: str, line2: str) -> Optional[str]:
    """Return an error message, or ``None`` if the pair is structurally valid."""
    if len(line1) < 69 or len(line2) < 69:
        return "line shorter than 69 characters"
    if not line1.startswith("1 ") or not line2.startswith("2 "):
        return "lines must start with '1 ' and '2 '"
    if not _checksum_ok(line1):
        return "line 1 checksum mismatch"
    if not _checksum_ok(line2):
        return "line 2 checksum mismatch"
    if line1[2:7] != line2[2:7]:
        return "catalogue numbers on line 1 and line 2 differ"
    return None


def parse_tle_text(text: str) -> Tuple[List[TLERecord], List[str]]:
    """Parse 2-line or 3-line (named) TLE text. Returns (records, errors)."""
    lines = [ln.rstrip() for ln in text.replace("\r", "").split("\n")]
    lines = [ln for ln in lines if ln.strip()]
    records: List[TLERecord] = []
    errors: List[str] = []
    seen = set()
    i = 0
    while i < len(lines):
        name = None
        if lines[i].startswith("1 ") and i + 1 < len(lines) and lines[i + 1].startswith("2 "):
            l1, l2 = lines[i], lines[i + 1]
            i += 2
        elif i + 2 < len(lines) and lines[i + 1].startswith("1 "):
            name, l1, l2 = lines[i].strip(), lines[i + 1], lines[i + 2]
            i += 3
        else:
            errors.append(f"line {i + 1}: unexpected content {lines[i][:30]!r}")
            i += 1
            continue
        label = name or (l1[2:7].strip() if len(l1) > 7 else "?")
        problem = validate_tle_lines(l1, l2)
        if problem:
            errors.append(f"{label}: {problem}")
            continue
        try:
            sat = Satrec.twoline2rv(l1, l2, WGS72)
        except Exception as exc:  # malformed numeric fields
            errors.append(f"{label}: SGP4 could not parse record ({exc})")
            continue
        if sat.error != 0:
            errors.append(f"{label}: SGP4 initialisation error code {sat.error}")
            continue
        if sat.satnum in seen:
            errors.append(f"{label}: duplicate catalogue number {sat.satnum}, skipped")
            continue
        seen.add(sat.satnum)
        records.append(TLERecord(name or f"NORAD {sat.satnum}", l1, l2, sat))
    return records, errors


def fetch_tle_group(group: str, timeout_s: float = 10.0, use_network: bool = True) -> Tuple[str, str]:
    """Return (tle_text, provenance) for a CelesTrak group.

    Order of preference: live download → previously cached download →
    bundled snapshot ``data/tle/<group>.txt`` → ``data/sample_tle.txt``.
    """
    cache_dir = os.path.join(DATA_DIR, "cache")
    cache_path = os.path.join(cache_dir, f"{group}.txt")
    if use_network:
        try:
            req = urllib.request.Request(
                CELESTRAK_URL.format(group=group),
                headers={"User-Agent": "satellite-network-optimization (academic project)"},
            )
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                text = resp.read().decode("utf-8", errors="replace")
            recs, _ = parse_tle_text(text)
            if recs:
                try:
                    os.makedirs(cache_dir, exist_ok=True)
                    with open(cache_path, "w") as fh:
                        fh.write(text)
                except OSError:
                    pass  # read-only serverless filesystem (e.g. Vercel)
                stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
                return text, f"CelesTrak live download ({group}, {stamp})"
        except Exception:
            pass
    for path, desc in (
        (cache_path, f"cached CelesTrak download ({group})"),
        (os.path.join(DATA_DIR, "tle", f"{group}.txt"), f"bundled offline snapshot ({group})"),
        (os.path.join(DATA_DIR, "sample_tle.txt"), "bundled fallback sample_tle.txt"),
    ):
        if os.path.exists(path):
            with open(path) as fh:
                return fh.read(), desc
    raise FileNotFoundError("no TLE source available (offline and no bundled data)")


class TLEConstellation(ConstellationModel):
    """SGP4-propagated constellation. ``t_s`` is seconds after ``base_time``."""

    def __init__(self, records: List[TLERecord], base_time: Optional[datetime] = None, label: str = "TLE set"):
        self.records = records
        self.base_time = base_time or datetime.now(timezone.utc)
        self.label = label
        self._array = SatrecArray([r.satrec for r in records]) if records else None
        self.satellites = [
            Satellite(
                sat_id=f"NORAD-{r.norad_id}",
                name=r.name,
                altitude_km=r.mean_altitude_km,
                inclination_deg=r.inclination_deg,
                raan_deg=math.degrees(r.satrec.nodeo),
                arg_latitude0_deg=0.0,
                plane=-1,
                health=1.0,
                source="CelesTrak TLE",
                norad_id=r.norad_id,
            )
            for r in records
        ]
        self._cache_t: Optional[float] = None
        self._cache = (np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, dtype=int))

    def _propagate(self, t_s: float):
        if self._cache_t == t_s:
            return self._cache
        if self._array is None:
            return self._cache
        jd, fr = julian_date(self.base_time + timedelta(seconds=float(t_s)))
        err, r, v = self._array.sgp4(np.array([jd]), np.array([fr]))
        r, v, err = r[:, 0, :].copy(), v[:, 0, :].copy(), err[:, 0].copy()
        r[err != 0] = np.nan
        v[err != 0] = np.nan
        self._cache_t = t_s
        self._cache = (r, v, err)
        return self._cache

    def positions_eci(self, t_s: float) -> np.ndarray:
        return self._propagate(t_s)[0]

    def velocities_eci(self, t_s: float) -> np.ndarray:
        return self._propagate(t_s)[1]

    def propagation_errors(self, t_s: float) -> np.ndarray:
        """SGP4 error codes per satellite (0 = OK). Failed ones are excluded."""
        return self._propagate(t_s)[2]

    def sidereal_angle(self, t_s: float) -> float:
        jd, fr = julian_date(self.base_time + timedelta(seconds=float(t_s)))
        return gmst_rad(jd, fr)

    def epoch_description(self, t_s: float) -> str:
        when = self.base_time + timedelta(seconds=float(t_s))
        return when.strftime("%Y-%m-%d %H:%M:%S UTC")

    def epoch_ages_days(self, t_s: float = 0.0) -> np.ndarray:
        when = self.base_time + timedelta(seconds=float(t_s))
        return np.array([(when - r.epoch).total_seconds() / 86400.0 for r in self.records])

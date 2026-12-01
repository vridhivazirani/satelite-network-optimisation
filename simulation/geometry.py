"""Coordinate-frame utilities.

Frames used
-----------
* **ECI** (Earth-Centred Inertial): origin at Earth's centre, axes fixed with
  respect to the stars. Simulated orbits are propagated in ECI; SGP4 outputs
  TEME, which we treat as ECI (sub-arc-second differences are irrelevant to
  kilometre-scale link geometry).
* **ECEF** (Earth-Centred Earth-Fixed): rotates with Earth. Obtained from ECI
  by a rotation of −θ about z, where θ is the Greenwich sidereal angle.
* **Geocentric latitude / longitude** on a spherical Earth (R = 6371 km).
  The spherical model is adequate for visualisation; it is *not* WGS-84
  geodetic latitude.

Inter-satellite distances are frame-independent (rotations preserve length),
so all graph weights are computed directly in ECI.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Tuple

import numpy as np

from core.constants import EARTH_RADIUS_KM


def eci_to_ecef(r_eci: np.ndarray, theta_rad: float) -> np.ndarray:
    """Rotate (N, 3) ECI vectors into ECEF given Greenwich sidereal angle θ."""
    c, s = math.cos(theta_rad), math.sin(theta_rad)
    x, y, z = r_eci[:, 0], r_eci[:, 1], r_eci[:, 2]
    return np.column_stack((c * x + s * y, -s * x + c * y, z))


def ecef_to_latlon(r_ecef: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Geocentric latitude (deg), longitude (deg, −180..180), altitude (km)."""
    x, y, z = r_ecef[:, 0], r_ecef[:, 1], r_ecef[:, 2]
    r = np.sqrt(x * x + y * y + z * z)
    with np.errstate(invalid="ignore", divide="ignore"):
        lat = np.degrees(np.arcsin(np.clip(z / r, -1.0, 1.0)))
    lon = np.degrees(np.arctan2(y, x))
    return lat, lon, r - EARTH_RADIUS_KM


def julian_date(dt: datetime) -> Tuple[float, float]:
    """Split Julian date (jd, fraction) for a timezone-aware UTC datetime."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    dt = dt.astimezone(timezone.utc)
    y, m = dt.year, dt.month
    d = dt.day
    if m <= 2:
        y -= 1
        m += 12
    a = y // 100
    b = 2 - a + a // 4
    jd = math.floor(365.25 * (y + 4716)) + math.floor(30.6001 * (m + 1)) + d + b - 1524.5
    fr = (dt.hour + dt.minute / 60 + (dt.second + dt.microsecond / 1e6) / 3600) / 24
    return float(jd), float(fr)


def gmst_rad(jd: float, fr: float) -> float:
    """Greenwich Mean Sidereal Time (IAU 1982 model, UT1 ≈ UTC), radians."""
    t_ut1 = ((jd - 2451545.0) + fr) / 36525.0
    gmst_sec = (
        67310.54841
        + (876600.0 * 3600 + 8640184.812866) * t_ut1
        + 0.093104 * t_ut1 ** 2
        - 6.2e-6 * t_ut1 ** 3
    )
    return (gmst_sec % 86400.0) / 86400.0 * 2 * math.pi


def segment_clears_earth(a: np.ndarray, b: np.ndarray, min_radius_km: float) -> np.ndarray:
    """Vectorised line-of-sight test.

    For segments a[k] → b[k] (arrays of shape (K, 3)) return a boolean array
    that is True when the closest point of the segment to Earth's centre is
    at least ``min_radius_km`` away (i.e. the link does not pass through Earth
    plus the atmospheric margin).
    """
    d = b - a
    dd = np.einsum("ij,ij->i", d, d)
    with np.errstate(invalid="ignore", divide="ignore"):
        t = -np.einsum("ij,ij->i", a, d) / dd
    t = np.clip(np.nan_to_num(t, nan=0.0), 0.0, 1.0)
    closest = a + t[:, None] * d
    return np.einsum("ij,ij->i", closest, closest) >= min_radius_km ** 2

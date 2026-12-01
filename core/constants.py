"""Physical constants used throughout the project (SI-derived, kilometre based).

All geometric quantities in this code base are expressed in **kilometres** and
**seconds** unless a variable name explicitly says otherwise (e.g. ``_ms``).
"""

EARTH_RADIUS_KM: float = 6371.0
"""Mean Earth radius (km). Used for line-of-sight and lat/lon conversion."""

EARTH_MU_KM3_S2: float = 398600.4418
"""Standard gravitational parameter of Earth, GM (km^3 / s^2)."""

EARTH_ROTATION_RAD_S: float = 7.2921150e-5
"""Sidereal rotation rate of Earth (rad / s)."""

SPEED_OF_LIGHT_KM_S: float = 299_792.458
"""Speed of light in vacuum (km / s). Used for propagation-delay weights."""

DEFAULT_ATMOSPHERE_MARGIN_KM: float = 80.0
"""Grazing altitude below which an inter-satellite line of sight is treated as
blocked (Earth + dense atmosphere). A modelling assumption, not a standard."""

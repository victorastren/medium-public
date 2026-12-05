"""Physical constants and derived solar scales (IAU 2015 Resolution B3).

All derived quantities are computed programmatically at full IEEE-754 double
precision from the two primary nominal IAU solar constants R_SUN and GM_SUN
(Prsa et al., 2016, AJ 152, 41). Rounded display values are never used as
inputs to downstream calculations.
"""

from __future__ import annotations

import math

# Primary nominal solar constants (IAU 2015 Resolution B3; Prsa et al. 2016)
R_SUN: float = 6.957e8  # Nominal solar equatorial radius [m]
GM_SUN: float = 1.3271244e20  # Nominal solar gravitational parameter [m^3 s^-2]

# Programmatically derived characteristic solar scales
G_SURFACE: float = GM_SUN / (R_SUN ** 2)  # Surface gravity g_sun [m s^-2]
TAU_SUN: float = math.sqrt((R_SUN ** 3) / GM_SUN)  # Characteristic timescale tau_sun [s]
TAU_SUN_MIN: float = TAU_SUN / 60.0  # Characteristic timescale tau_sun [min]
V_SUN: float = R_SUN / TAU_SUN  # Characteristic velocity v_sun [m s^-1]
V_SUN_KM_S: float = V_SUN / 1.0e3  # Characteristic velocity v_sun [km s^-1]

# Auxiliary gravitational constant (CODATA 2018/2022) used ONLY for optional
# mass/density unit conversions (never in the dimensionless or physical dynamics,
# which depend solely on R_SUN and GM_SUN).
G_NEWTON: float = 6.67430e-11  # [m^3 kg^-1 s^-2]
M_SUN_IAU: float = GM_SUN / G_NEWTON  # Implied solar mass [kg]
RHO_MEAN_SUN_IAU: float = 3.0 * M_SUN_IAU / (4.0 * math.pi * (R_SUN ** 3))  # [kg m^-3]

# Native BS2005-OP normalization constants (Bahcall, Serenelli, & Basu 2005),
# retained strictly for the density-to-mass internal consistency check.
BS05_R_SUN_M: float = 6.9598e8  # From bs05op.dat footer: Rsun = 6.9598E+10 cm [m]
BS05_L_SUN_ERG_S: float = 3.8418e33  # From bs05op.dat footer: Lsun = 3.8418E+33 erg s^-1
BS05_M_SUN_KG: float = 1.9891e30  # Standard Bahcall solar mass [kg]
RHO_MEAN_SUN_BS05: float = 3.0 * BS05_M_SUN_KG / (
    4.0 * math.pi * (BS05_R_SUN_M ** 3)
)  # [kg m^-3]

# Unit conversion factors
CGS_TO_SI_DENSITY: float = 1.0e3  # 1 g cm^-3 = 10^3 kg m^-3
SECONDS_PER_MINUTE: float = 60.0
METERS_PER_KILOMETER: float = 1.0e3


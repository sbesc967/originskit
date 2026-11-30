"""Planetary and geochronology estimates used in the course: radiometric dating, habitable-zone
scaling, equilibrium temperature, faint young Sun, transit/RV/contrast estimates, bulk density.

Units: distances in AU unless stated (radii in km), luminosity in solar units, flux in W/m²,
temperatures in K, ages in years, decay constants in 1/yr.
"""
from __future__ import annotations

import math

__all__ = [
    "LAMBDA", "SIGMA_SB", "AU_KM", "R_SUN_KM", "R_EARTH_KM", "S_SUN", "decay_age", "daughter_ratio",
    "ar_ar_age", "hz_edges", "hz_seff_from_edges", "t_eq", "t_effective", "gough_luminosity",
    "transit_depth", "rv_true_mass", "reflected_contrast", "transmission_signal", "bulk_density",
]

LAMBDA = {"U238": 1.55125e-10, "U235": 9.8485e-10, "K40": 5.543e-10, "Rb87": 1.42e-11}  # 1/yr (Steiger & Jäger 1977)
SIGMA_SB = 5.670374419e-8
AU_KM = 1.495978707e8
R_SUN_KM = 695700.0
R_EARTH_KM = 6371.0
S_SUN = 1361.0
HZ_SUN = (0.99, 1.67)  # inner/outer edges for the Sun quoted in lecture 60 (Kopparapu et al. 2013)


def decay_age(D_over_P, lam):
    """t = ln(1 + D/P)/λ (years); D/P = 1 gives one half-life."""
    return math.log1p(D_over_P) / lam


def daughter_ratio(t_yr, lam):
    """D/P = e^{λt} - 1."""
    return math.expm1(lam * t_yr)


def ar_ar_age(R_40_39, J, lam=LAMBDA["K40"]):
    """40Ar/39Ar age t = ln(1 + J R)/λ."""
    return math.log1p(J * R_40_39) / lam


def hz_seff_from_edges(edges_au=HZ_SUN):
    return tuple(1.0 / d ** 2 for d in edges_au)


def hz_edges(L_sun, edges_au=HZ_SUN):
    """Scale the Sun's habitable-zone edges to a star of luminosity L: d = sqrt(L / S_eff).
    (Holds the effective-flux thresholds fixed, i.e. ignores the spectral-type dependence of S_eff.)"""
    return tuple(math.sqrt(L_sun / s) for s in hz_seff_from_edges(edges_au))


def t_eq(T_star, R_star_km, a_au, albedo=0.3, f=0.25):
    """Equilibrium temperature T_eq = T_* sqrt(R_*/a) (f (1 - A))^{1/4}; f = 1/4 full redistribution
    (equivalently T_* sqrt(R_*/2a) (1-A)^{1/4})."""
    return T_star * math.sqrt(R_star_km / (a_au * AU_KM)) * (f * (1 - albedo)) ** 0.25


def t_effective(S=S_SUN, albedo=0.3):
    """T_e = [S (1 - A) / (4 σ)]^{1/4}."""
    return (S * (1 - albedo) / (4 * SIGMA_SB)) ** 0.25


def gough_luminosity(t_gyr, t_sun=4.57):
    """Gough (1981): L(t)/L_now = 1 / (1 + 0.4 (1 - t/t_sun))."""
    return 1.0 / (1 + 0.4 * (1 - t_gyr / t_sun))


def transit_depth(R_p_km, R_star_km=R_SUN_KM):
    return (R_p_km / R_star_km) ** 2


def rv_true_mass(m_min, inclination_deg):
    return m_min / math.sin(math.radians(inclination_deg))


def reflected_contrast(albedo_geom, R_p_km, a_au):
    return albedo_geom * (R_p_km / (a_au * AU_KM)) ** 2


def transmission_signal(R_p_km, H_km, n_scale_heights=5, R_star_km=R_SUN_KM):
    """Annulus area of n scale heights / stellar disc ≈ 2 R_p n H / R_*²."""
    return 2 * R_p_km * n_scale_heights * H_km / R_star_km ** 2


def bulk_density(M_kg, R_km):
    """g/cm³."""
    V = 4.0 / 3.0 * math.pi * (R_km * 1e5) ** 3
    return M_kg * 1000.0 / V

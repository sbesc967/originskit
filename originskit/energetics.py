"""Thermodynamics, kinetics, redox and bioenergetics under real conditions, plus metabolic scaling.

Units (all functions): energies in **kJ/mol** unless the name ends in ``_J`` (joules per event);
entropies in **J/(mol·K)**; temperatures in **K**; potentials in **V**; concentrations in **mol/L**
(activities relative to 1 M) and gas partial pressures in **bar** (relative to 1 bar);
ionic strength in **mol/L**.  Standard states: 298.15 K, 1 bar, 1 M; "biochemical" ΔG°' means
pH 7 unless a pH is given.  Temperature corrections assume ΔH and ΔS independent of T (van 't Hoff),
and activity corrections use the extended Debye–Hückel form adopted by Alberty (B = 1.6 L^½/mol^½),
valid to I ≈ 0.25 M; beyond that use measured activity coefficients.
"""
from __future__ import annotations

import math
from typing import Dict, Mapping, Optional

import numpy as np

__all__ = [
    "R", "FARADAY", "KB", "H_PLANCK", "NA", "EV", "LN10",
    "gibbs", "equilibrium_constant", "dG_from_K", "crossover_temperature", "vant_hoff_K",
    "debye_huckel_alpha", "ln_activity_coefficient", "activity", "reaction_quotient", "delta_g",
    "ph_adjusted_dG0", "transformed_dG0", "arrhenius", "eyring_rate", "lifetime", "half_life",
    "mte_temperature_factor", "q10", "dG_from_potential", "potential_from_dG", "nernst",
    "proton_motive_force", "proton_motive_free_energy", "atp_hydrolysis_dG", "min_protons_per_atp",
    "coupled_dG", "discrimination", "proofreading", "error_rate_chain", "landauer_min_energy_J",
    "ribosome_landauer_ratio", "water_gas_shift_dG", "methanogenesis_dG", "kleiber", "damuth_density",
    "population_energy_use", "diffusion_uptake", "diffusion_profile", "oxidation_state_carbon",
]

R = 8.314462618          # J/(mol K)
FARADAY = 96485.33212    # C/mol
KB = 1.380649e-23        # J/K
H_PLANCK = 6.62607015e-34  # J s
NA = 6.02214076e23       # 1/mol
EV = 1.602176634e-19     # J
LN10 = math.log(10.0)


# ---- equilibrium -----------------------------------------------------------------------------------
def gibbs(dH_kJ, dS_J_per_K, T=298.15):
    """ΔG = ΔH - TΔS (kJ/mol)."""
    return dH_kJ - T * dS_J_per_K / 1000.0


def equilibrium_constant(dG_kJ, T=298.15):
    """K = exp(-ΔG°/RT)."""
    return math.exp(-dG_kJ * 1000.0 / (R * T))


def dG_from_K(K, T=298.15):
    return -R * T * math.log(K) / 1000.0


def crossover_temperature(dH_kJ, dS_J_per_K):
    """T* = ΔH/ΔS at which ΔG changes sign (K)."""
    return dH_kJ * 1000.0 / dS_J_per_K


def vant_hoff_K(K_ref, dH_kJ, T, T_ref=298.15):
    """K(T) from K(T_ref) assuming constant ΔH."""
    return K_ref * math.exp(-dH_kJ * 1000.0 / R * (1.0 / T - 1.0 / T_ref))


# ---- activities ------------------------------------------------------------------------------------
def debye_huckel_alpha(T=298.15):
    """Alberty's Debye–Hückel constant α(T) in (L/mol)^½ for natural logs: RTα (kJ/mol) =
    9.20483e-3 T - 1.28467e-5 T² + 4.95199e-8 T³ (Alberty 2003, valid 273-313 K); α(298.15) = 1.1758."""
    RTalpha = 9.20483e-3 * T - 1.28467e-5 * T ** 2 + 4.95199e-8 * T ** 3
    return RTalpha * 1000.0 / (R * T)


def ln_activity_coefficient(z, I, T=298.15, B=1.6):
    """Extended Debye–Hückel: ln γ = -α z² √I / (1 + B √I)."""
    s = math.sqrt(max(I, 0.0))
    return -debye_huckel_alpha(T) * z * z * s / (1 + B * s)


def activity(conc_M, z=0, I=0.0, T=298.15):
    """Activity of a solute from its molar concentration and charge at ionic strength I."""
    return conc_M * math.exp(ln_activity_coefficient(z, I, T))


def reaction_quotient(stoich: Mapping[str, float], conc: Mapping[str, float], charges: Optional[Mapping[str, int]] = None,
                      I=0.0, T=298.15, unit_activity=("H2O", "H2O(l)", "water")):
    """Q = Π a_i^ν_i with ν < 0 for reactants.  ``conc`` holds M for solutes and bar for gases (gas
    keys conventionally end in '(g)').  Water and species missing from ``conc`` but listed in
    ``unit_activity`` get activity 1.  Charges + ionic strength apply Debye–Hückel to solutes."""
    charges = charges or {}
    lnQ = 0.0
    for sp, nu in stoich.items():
        if sp in unit_activity and sp not in conc:
            continue
        if sp not in conc:
            raise KeyError(f"no concentration/pressure for {sp!r}")
        a = conc[sp]
        if not sp.endswith("(g)") and charges.get(sp):
            a = activity(a, charges[sp], I, T)
        lnQ += nu * math.log(a)
    return math.exp(lnQ)


def delta_g(dG0_kJ, Q=None, T=298.15, stoich=None, conc=None, charges=None, I=0.0):
    """ΔG = ΔG° + RT ln Q.  Pass Q directly or (stoich, conc[, charges, I])."""
    if Q is None:
        Q = reaction_quotient(stoich, conc, charges, I, T)
    return dG0_kJ + R * T * math.log(Q) / 1000.0


def ph_adjusted_dG0(dG0_kJ, n_H_produced, pH=7.0, T=298.15):
    """Biochemical standard ΔG°' at a given pH for a reaction written with explicit H+:
    ΔG°' = ΔG° - n_H RT ln(10) pH  (n_H = protons produced; negative if consumed)."""
    return dG0_kJ - n_H_produced * R * T * LN10 * pH / 1000.0


def transformed_dG0(dG0_kJ, delta_nH, delta_z2, pH=7.0, I=0.0, T=298.15, B=1.6):
    """Alberty transformed reaction energy at specified pH and ionic strength, for a reaction whose
    species (excluding free H+) change total H-atom count by ``delta_nH`` = Σν·N_H and Σν·z² by
    ``delta_z2``:  ΔrG'° = ΔrG° + ΔN_H RT ln10 pH - RTα (Δz² - ΔN_H) √I/(1+B√I)."""
    s = math.sqrt(max(I, 0.0))
    RT = R * T / 1000.0
    return dG0_kJ + delta_nH * RT * LN10 * pH - RT * debye_huckel_alpha(T) * (delta_z2 - delta_nH) * s / (1 + B * s)


# ---- kinetics --------------------------------------------------------------------------------------
def arrhenius(A, Ea_kJ, T):
    return A * math.exp(-Ea_kJ * 1000.0 / (R * T))


def eyring_rate(dG_act_kJ, T=298.15, kappa=1.0):
    """Transition-state rate k = κ (k_B T / h) exp(-ΔG‡/RT)  (1/s)."""
    return kappa * KB * T / H_PLANCK * math.exp(-dG_act_kJ * 1000.0 / (R * T))


def lifetime(k):
    """Mean lifetime τ = 1/k (s)."""
    return 1.0 / k


def half_life(k):
    return math.log(2) / k


def mte_temperature_factor(T1, T2, E_eV=0.65):
    """Metabolic-theory Boltzmann factor ratio B(T2)/B(T1) = exp(E/k (1/T1 - 1/T2))."""
    k_eV = KB / EV
    return math.exp(E_eV / k_eV * (1.0 / T1 - 1.0 / T2))


def q10(rate1, rate2, T1, T2):
    return (rate2 / rate1) ** (10.0 / (T2 - T1))


# ---- redox and membranes ---------------------------------------------------------------------------
def dG_from_potential(n, dE_V):
    """ΔG = -n F ΔE  (kJ/mol); ΔE = E(acceptor) - E(donor)."""
    return -n * FARADAY * dE_V / 1000.0


def potential_from_dG(n, dG_kJ):
    return -dG_kJ * 1000.0 / (n * FARADAY)


def nernst(E0_V, n, Q, T=298.15):
    """E = E° - (RT/nF) ln Q  (V)."""
    return E0_V - R * T / (n * FARADAY) * math.log(Q)


def proton_motive_force(dpsi_V=0.0, dpH=0.0, T=298.15):
    """Δp = Δψ + (2.303 RT/F) ΔpH in volts, both components taken positive when they push H+ into the
    cell (ΔpH = pH_in - pH_out > 0, Δψ = inside negative magnitude)."""
    return dpsi_V + LN10 * R * T / FARADAY * dpH


def proton_motive_free_energy(dpH=0.0, dpsi_V=0.0, T=298.15):
    """Δμ_H+ = 2.303 RT ΔpH + F Δψ  (kJ/mol of H+ moved down the gradient)."""
    return (LN10 * R * T * dpH + FARADAY * dpsi_V) / 1000.0


def atp_hydrolysis_dG(ATP=5e-3, ADP=1e-3, Pi=1e-3, T=310.15, dG0p=-30.5):
    """ATP + H2O -> ADP + Pi under cellular concentrations (M); ΔG°' = -30.5 kJ/mol (pH 7)."""
    return delta_g(dG0p, Q=ADP * Pi / ATP, T=T)


def min_protons_per_atp(dG_atp_kJ, dmu_kJ):
    """Minimum H+ per ATP synthesised: n >= |ΔG_ATP| / Δμ_H+."""
    return abs(dG_atp_kJ) / dmu_kJ


def coupled_dG(*dGs):
    """Free energy of coupled reactions = Σ ΔG_i (kJ/mol); negative => the coupled set proceeds."""
    return float(sum(dGs))


# ---- fidelity and information ----------------------------------------------------------------------
def discrimination(ddG_kJ=None, T=298.15, ddG_kcal=None):
    """Equilibrium discrimination factor exp(ΔΔG/RT) between right and wrong substrates."""
    if ddG_kcal is not None:
        ddG_kJ = ddG_kcal * 4.184
    return math.exp(ddG_kJ * 1000.0 / (R * T))


def proofreading(ddG_kJ=None, T=298.15, stages=2, ddG_kcal=None):
    """Hopfield–Ninio kinetic proofreading: each irreversible (energy-consuming) discrimination stage
    multiplies selectivity: factor = discrimination^stages."""
    return discrimination(ddG_kJ, T, ddG_kcal) ** stages


def error_rate_chain(*rates):
    """Sequential independent fidelity stages: overall error rate = product."""
    return float(np.prod(rates))


def landauer_min_energy_J(n_choices=20, T=300.0):
    """Minimum energy to select one of n equiprobable options: k_B T ln n (J per event)."""
    return KB * T * math.log(n_choices)


def ribosome_landauer_ratio(n_phosphate_bonds=4, dG_per_bond_kJ=50.0, T=310.15, n_choices=20):
    """Actual cost per amino acid (n high-energy phosphate bonds × |ΔG|) / Landauer bound k_BT ln 20."""
    actual = n_phosphate_bonds * dG_per_bond_kJ * 1000.0 / NA
    return actual / landauer_min_energy_J(n_choices, T)


# ---- named reactions -------------------------------------------------------------------------------
def water_gas_shift_dG(p_CO, p_CO2, p_H2, a_H2O=1.0, T=298.15, dG0=-20.06):
    """CO + H2O(l) -> CO2 + H2.  ΔG° = -20.06 kJ/mol with liquid water (= -394.36 - (-137.17) - (-237.13));
    partial pressures in bar.  No temperature correction of ΔG° (use vant_hoff_K for that)."""
    return delta_g(dG0, Q=p_CO2 * p_H2 / (p_CO * a_H2O), T=T)


def methanogenesis_dG(dE_V=0.181, n=8):
    """CO2 + 4 H2 -> CH4 + 2 H2O via ΔG = -nFΔE (8 electrons)."""
    return dG_from_potential(n, dE_V)


def oxidation_state_carbon(formula_counts: Mapping[str, int], charge=0):
    """Average carbon oxidation state from element counts (H = +1, O = -2, N = -3, S = -2, P = +5)."""
    val = {"H": 1, "O": -2, "N": -3, "S": -2, "P": 5}
    c = formula_counts.get("C", 0)
    if not c:
        raise ValueError("no carbon")
    others = sum(val[e] * n for e, n in formula_counts.items() if e != "C")
    return (charge - others) / c


# ---- scaling ---------------------------------------------------------------------------------------
def kleiber(M, B0=1.0, exponent=0.75):
    """Metabolic rate B = B0 M^(3/4)."""
    return B0 * np.asarray(M, float) ** exponent


def damuth_density(M, N0=1.0, exponent=-0.75):
    return N0 * np.asarray(M, float) ** exponent


def population_energy_use(M, B0=1.0, N0=1.0):
    """N(M) B(M) ∝ M^0 (energetic equivalence)."""
    return damuth_density(M, N0) * kleiber(M, B0)


def diffusion_uptake(D_m2_s, C_inf_mol_m3, R_m):
    """Diffusion-limited uptake by a perfectly absorbing sphere: U = 4π D C∞ R (mol/s)."""
    return 4 * math.pi * D_m2_s * C_inf_mol_m3 * R_m


def diffusion_profile(r, R_m, C_inf):
    """Steady concentration around the absorbing sphere: C(r) = C∞ (1 - R/r), r from the centre."""
    r = np.asarray(r, float)
    return C_inf * (1 - R_m / r)

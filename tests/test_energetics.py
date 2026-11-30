import math

import pytest

from originskit import energetics as en


def test_gibbs_equilibrium_crossover():
    dG = en.gibbs(-10, -20, 298)
    assert dG == pytest.approx(-4.04)
    assert en.equilibrium_constant(dG, 298) == pytest.approx(5.11, abs=0.005)
    assert en.crossover_temperature(-10, -20) == pytest.approx(500)
    assert en.vant_hoff_K(1.0, -10, 298.15) == pytest.approx(1.0)


def test_eyring():
    assert en.KB * 298.15 / en.H_PLANCK == pytest.approx(6.21e12, rel=1e-3)
    k = en.eyring_rate(100, 298.15)
    assert k == pytest.approx(1.88e-5, rel=2e-3)
    assert en.lifetime(k) / 3600 == pytest.approx(14.8, abs=0.05)


def test_redox_and_membranes():
    assert en.dG_from_potential(2, 0.414) == pytest.approx(-79.9, abs=0.05)
    assert en.methanogenesis_dG() == pytest.approx(-139.7, abs=0.05)
    assert en.proton_motive_free_energy(dpH=4, T=298.15) == pytest.approx(22.8, abs=0.05)
    assert en.proton_motive_free_energy(dpsi_V=0.18) == pytest.approx(17.37, abs=0.01)
    assert en.min_protons_per_atp(50, en.proton_motive_free_energy(dpsi_V=0.18)) == pytest.approx(2.88, abs=0.01)
    assert en.atp_hydrolysis_dG() == pytest.approx(-52.5, abs=0.05)
    assert en.coupled_dG(20, -30) == -10
    assert en.nernst(0.0, 2, 1.0) == 0.0
    assert en.potential_from_dG(2, en.dG_from_potential(2, 0.3)) == pytest.approx(0.3)


def test_real_conditions_quotient_ph_ionic_strength():
    # ATP hydrolysis written from species concentrations (water at unit activity)
    st = {"ATP": -1, "H2O": -1, "ADP": 1, "Pi": 1}
    dG = en.delta_g(-30.5, T=310.15, stoich=st, conc={"ATP": 5e-3, "ADP": 1e-3, "Pi": 1e-3})
    assert dG == pytest.approx(-52.46, abs=0.01)
    assert en.debye_huckel_alpha(298.15) == pytest.approx(1.1758, abs=1e-3)       # Alberty
    # divalent ion at I = 0.25 M: ln γ = -1.1758 * 4 * 0.5 / (1 + 1.6 * 0.5) = -1.3064 -> γ = 0.2708
    assert math.exp(en.ln_activity_coefficient(2, 0.25)) == pytest.approx(0.2708, abs=5e-4)
    # releasing one H+ at pH 7: ΔG°' = ΔG° - RT ln10 * 7
    assert en.ph_adjusted_dG0(0.0, 1, 7, 298.15) == pytest.approx(-39.96, abs=0.01)
    assert en.transformed_dG0(0.0, 0, 0, pH=7, I=0.25) == pytest.approx(0.0)
    # water-gas shift on the Hadean Earth (lecture 75)
    assert en.water_gas_shift_dG(1, 1, 3.1e-4) == pytest.approx(-40.1, abs=0.05)
    assert en.delta_g(-20.06, Q=3.35) == pytest.approx(-17.06, abs=0.01)


def test_fidelity():
    assert en.discrimination(ddG_kcal=2.5, T=298.15) == pytest.approx(68.0, abs=0.05)
    assert en.discrimination(ddG_kcal=2.5, T=310.15) == pytest.approx(57.8, abs=0.05)
    assert en.proofreading(ddG_kcal=2.5, T=298.15) == pytest.approx(4624, abs=1)   # notes said 4626 (see README)
    assert en.proofreading(ddG_kcal=2.5, T=310.15) == pytest.approx(3336, abs=1)
    assert en.error_rate_chain(1e-4, 1e-2) == pytest.approx(1e-6)


def test_landauer_ribosome():
    assert en.landauer_min_energy_J(20, 300) == pytest.approx(1.24e-20, rel=1e-3)
    r = en.ribosome_landauer_ratio()                  # 4 bonds x 50 kJ/mol at 310 K
    assert r == pytest.approx(25.9, abs=0.05)
    assert 20 <= r <= 27                              # lecture: "~20x"; notes: ~27 with 80 kT


def test_scaling_and_diffusion():
    assert en.kleiber(16) / en.kleiber(1) == pytest.approx(8)
    assert (en.kleiber(16) / 16) / en.kleiber(1) == pytest.approx(0.5)
    assert en.kleiber(1e4) / en.kleiber(1) == pytest.approx(1000)
    assert en.population_energy_use(123.0) == pytest.approx(1.0)
    assert en.damuth_density(16) == pytest.approx(1 / 8)
    U = en.diffusion_uptake(1e-9, 1.0, 1e-6)
    assert U == pytest.approx(1.257e-14, rel=1e-3)
    assert U * en.NA == pytest.approx(7.57e9, rel=1e-2)
    assert en.mte_temperature_factor(283.15, 293.15) == pytest.approx(2.48, abs=0.01)
    assert en.oxidation_state_carbon({"C": 1, "O": 2}) == 4 and en.oxidation_state_carbon({"C": 1, "H": 4}) == -4

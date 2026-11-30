"""Quasispecies tests pinned to lectures 16-18 (Kempes, Lachmann) plus arbitrary-landscape checks."""
import math

import numpy as np
import pytest

from originskit import quasispecies as qs


def test_single_peak_closed_form():
    assert qs.single_peak_Q(0.01, 100) == pytest.approx(0.366032, abs=1e-6)
    assert qs.single_peak_steady_state(10, 0.01, 100) == pytest.approx(0.295591, abs=1e-6)
    assert qs.single_peak_threshold(10, 100) == pytest.approx(0.022763, abs=1e-6)
    assert qs.single_peak_threshold_approx(10, 100) == pytest.approx(0.023026, abs=1e-6)
    assert qs.single_peak_steady_state(10, 0.03, 100) == 0.0          # f0 Q = 0.476 < 1
    assert qs.eigen_Lmax(math.e, 0.99) == pytest.approx(100.0)


def test_two_type_WM():
    for mu, lam, v0 in ((0.01, 1.089, 0.9360), (0.08, 1.012, 0.4493), (0.2, 0.95, 0.0)):
        l, v = qs.two_type_dominant(1.1, 0.95, mu)
        assert l == pytest.approx(lam, abs=1e-9)
        assert v[0] == pytest.approx(v0, abs=1e-4)
    assert qs.two_type_threshold(1.1, 0.95) == pytest.approx(0.136364, abs=1e-6)
    l, _ = qs.two_type_dominant(1.1, 0.95, 0.1364, back=0.1364 / 100)
    assert l == pytest.approx(0.9633, abs=1e-4) and l > 0.95                   # avoided crossing


def test_eigen_schuster_chain():
    lam, v = qs.chain_dominant(10, 0.01, 0.3)
    assert lam == pytest.approx(1.17485, abs=1e-5)
    np.testing.assert_allclose(v[:6], [0.645, 0.241, 0.081, 0.025, 0.007, 0.001], atol=6e-4)
    assert qs.chain_dominant(10, 0.01, 0.2)[0] == pytest.approx(1.0868, abs=1e-4)
    assert qs.chain_dominant(10, 0.01, 0.2)[1][0] == pytest.approx(0.479, abs=1e-3)
    l, v = qs.chain_dominant(10, 0.01, 0.08)
    assert l == pytest.approx(1.00046, abs=1e-5) and int(np.argmax(v)) == 5 and v[5] == pytest.approx(0.240, abs=1e-3)
    l, v = qs.chain_dominant(10, 0.01, 0.1)
    assert v[0] == pytest.approx(0.051, abs=1e-3) and int(np.argmax(v)) in (4, 5)
    assert qs.chain_dominant(10, 0.01, 0.8)[1][0] == pytest.approx(0.863, abs=1e-3)


def test_class_model_without_back_mutation_matches_closed_form():
    land = qs.Landscape.single_peak(10, 100)
    r = qs.steady_state(land, 0.01, back_mutation=False)
    assert r["master_freq"] == pytest.approx(0.295591, abs=1e-6)
    assert r["mean_fitness"] == pytest.approx(10 * 0.99 ** 100, rel=1e-9)        # phi* = f0 Q


def test_class_matrix_is_stochastic_and_symmetric_alphabet():
    for k in (2, 4):
        M = qs.class_mutation_matrix(30, 0.05, k)
        np.testing.assert_allclose(M.sum(axis=0), 1, atol=1e-12)
    # neutral landscape: stationary class distribution is Binomial(L, (k-1)/k)
    from scipy.stats import binom
    land = qs.Landscape.classes(np.ones(21), 20, k=4)
    r = qs.steady_state(land, 0.03)
    np.testing.assert_allclose(r["x"], binom.pmf(np.arange(21), 20, 0.75), atol=1e-8)


@pytest.mark.parametrize("k,L,alphabet", [(2, 8, "01"), (4, 5, "ACGU")])
def test_full_space_equals_class_reduction(k, L, alphabet):
    f = np.ones(k ** L)
    f[0] = 10
    full = qs.steady_state(qs.Landscape(f, L, alphabet), 0.05)
    cls = qs.steady_state(qs.Landscape.single_peak(10, L, k=k), 0.05)
    np.testing.assert_allclose(full["class_x"], cls["x"], atol=1e-9)
    assert full["mean_fitness"] == pytest.approx(cls["mean_fitness"], rel=1e-9)


def test_landscape_constructors_and_large_matrix_free():
    L = 6
    fn = lambda s: 5.0 if s == "GGGAAA" else (2.0 if s.count("G") >= 5 else 1.0)
    a = qs.Landscape.from_function(fn, L, "ACGU")
    assert a.values.size == 4 ** 6 and a.master_sequence() == "GGGAAA"
    b = qs.Landscape.from_dict({"GGGAAA": 5.0}, L, "ACGU")
    assert b.values.max() == 5.0 and b.values.sum() == 4 ** 6 - 1 + 5
    r = qs.steady_state(a, 0.02)
    assert abs(r["x"].sum() - 1) < 1e-9 and r["master_freq"] > 0.3
    # 2**18 sequences, matrix-free ARPACK, agrees with the class model
    f = np.ones(2 ** 18)
    f[0] = 10
    full = qs.steady_state(qs.Landscape(f, 18), 0.03)
    cls = qs.steady_state(qs.Landscape.single_peak(10, 18), 0.03)
    assert full["master_freq"] == pytest.approx(cls["master_freq"], rel=1e-7)


def test_numerical_threshold_any_landscape():
    land = qs.Landscape.single_peak(10, 100)
    # without back-mutation the 'master' criterion converges on the exact threshold
    r = qs.error_threshold(land, criterion="master", level=1e-6, back_mutation=False)
    assert r["mu_c"] == pytest.approx(0.022763, rel=1e-3)
    # with back-mutation the localisation transition sits within 2 % of it at L = 100 ...
    r = qs.error_threshold(land, n_grid=40)
    assert r["mu_c"] == pytest.approx(0.022763, rel=0.02)
    # ... and the finite-size gap shrinks with L
    r3 = qs.error_threshold(qs.Landscape.single_peak(10, 300), n_grid=30)
    assert abs(r3["mu_c"] / qs.single_peak_threshold(10, 300) - 1) < 0.01


def test_threshold_on_rugged_and_smooth_landscapes():
    rug = qs.Landscape.random_rugged(8, "01", seed=2, sigma=0.7)
    r = qs.error_threshold(rug, n_grid=25)
    assert 1e-3 < r["mu_c"] < 0.5 and np.all(np.diff(r["localization"]) <= 1e-2)  # ~monotone (noise near mu = 1/2)
    # smooth multiplicative landscape: localisation decays gradually (no jump) - a crossover
    sm = qs.error_threshold(qs.Landscape.multiplicative(0.1, 50), n_grid=40)
    assert np.max(-np.diff(sm["localization"])) < 0.2


def test_replicator_mutator_dynamics_reach_steady_state():
    land = qs.Landscape.single_peak(10, 20)
    t, X = qs.simulate_replicator_mutator(land, 0.02, t_max=60)
    ss = qs.steady_state(land, 0.02)
    np.testing.assert_allclose(X[-1], ss["x"], atol=1e-5)

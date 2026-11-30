import math

import numpy as np
import pytest

from originskit import replicator as rp


def test_replicator_is_bayes():
    np.testing.assert_allclose(rp.bayes_update([0.5, 0.5], [0.8, 0.2]), [0.8, 0.2])
    np.testing.assert_allclose(rp.replicator_iterate([0.5, 0.5], [0.8, 0.2], 2)[-1], [0.941176, 0.058824], atol=1e-6)


def test_entropy_declines():
    xs = rp.replicator_iterate(np.ones(4) / 4, [2, 1, 1, 1], 3)
    assert xs[-1][0] == pytest.approx(8 / 11)
    H = rp.entropy_trajectory(np.ones(4) / 4, [2, 1, 1, 1], 10)
    assert H[0] == pytest.approx(math.log(4)) and np.all(np.diff(H) < 0)


def test_rps_conserves_product():
    t, X = rp.replicator_ode(rp.rps_matrix(), [0.5, 0.3, 0.2], 60)
    np.testing.assert_allclose(X.prod(axis=1), 0.03, atol=1e-8)
    t, X = rp.replicator_ode(rp.rps_matrix(), [1 / 3] * 3, 10)
    np.testing.assert_allclose(X[-1], 1 / 3, atol=1e-10)


def test_selection_only_and_fisher():
    assert rp.selection_only_solution([0.5, 0.5], [2, 1], math.log(9))[0] == pytest.approx(0.9)
    assert rp.fisher_rate([0.5, 0.5], [2, 1]) == pytest.approx(0.25)


def test_price_equation():
    r = rp.price_equation([1, 2, 3], [0, 1, 2])
    assert r["delta_zbar"] == pytest.approx(2 / 3) and r["direct"] == pytest.approx(2 / 3)
    r = rp.price_equation([1, 2, 3], [0, 1, 2], dz=0.5)
    assert r["delta_zbar"] == pytest.approx(7 / 6) and r["direct"] == pytest.approx(7 / 6)


def test_fixation_and_coalescent():
    assert rp.moran_fixation(1.1, 100) == pytest.approx(0.0909, abs=1e-4)
    assert rp.moran_fixation(1.0, 100) == pytest.approx(0.01)
    assert rp.moran_simulate_fixation(1.5, 20, trials=3000, seed=1) == pytest.approx(rp.moran_fixation(1.5, 20), abs=0.03)
    np.testing.assert_allclose(rp.coalescent_pmf(100, [1, 2]), [0.01, 0.0099])
    assert (1 - 1 / 100) ** 100 == pytest.approx(0.366, abs=1e-3)
    assert rp.kimura_fixation(0.0, 50) == pytest.approx(0.01)


def test_gene_retention():
    assert rp.keep_gene(0.5, 1, 4) and not rp.keep_gene(0.8, 1, 4)
    genes = {"replicase": (1, 10), "coat": (1, 10), "lysis": (1, 10)}
    assert rp.genome_after_supply(genes, {"replicase": 1.0}) == ["coat", "lysis"]
    assert rp.genome_after_supply(genes, {g: 1.0 for g in genes}) == []

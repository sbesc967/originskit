import math

import numpy as np
import pytest

from originskit import astro, seqtools as sq


def test_dating():
    assert astro.daughter_ratio(3.9e9, astro.LAMBDA["U238"]) == pytest.approx(0.8312, abs=1e-4)
    assert astro.decay_age(1.0, astro.LAMBDA["K40"]) / 1e9 == pytest.approx(1.25, abs=0.005)


def test_habitable_zone_and_temperatures():
    lo, hi = astro.hz_edges(0.25)
    assert lo == pytest.approx(0.495, abs=5e-4) and hi == pytest.approx(0.835, abs=5e-4)
    assert astro.t_eq(5772, astro.R_SUN_KM, 1.0) == pytest.approx(254.6, abs=0.05)
    assert astro.t_effective() == pytest.approx(254.6, abs=0.05)
    assert astro.t_effective(0.7 * 1361) == pytest.approx(232.9, abs=0.05)
    assert astro.gough_luminosity(0.8) == pytest.approx(0.752, abs=1e-3)


def test_exoplanet_estimates():
    assert astro.transit_depth(6371) == pytest.approx(8.39e-5, rel=1e-3)
    assert astro.rv_true_mass(1.0, 30) == pytest.approx(2.0)
    assert astro.reflected_contrast(0.3, 6371, 1) == pytest.approx(5.4e-10, rel=0.01)
    assert astro.transmission_signal(6371, 8.5) == pytest.approx(1.1e-6, rel=0.03)
    assert astro.bulk_density(4.7998e22, 1560.8) == pytest.approx(3.01, abs=0.01)


def test_jc69():
    assert sq.jc69_distance(0.3) == pytest.approx(0.3831, abs=1e-4)
    assert sq.jc69_p_same(0.1) == pytest.approx(0.90638, abs=1e-5)
    assert math.isinf(sq.jc69_distance(0.75))


def test_selex():
    f = sq.selex_rounds(1e-10, 0.5, 1e-3, 4)
    assert f[3] == pytest.approx(0.0123, abs=1e-4) and f[4] == pytest.approx(0.862, abs=1e-3)
    assert sq.selex_rounds_to(0.5, 1e-10, 0.5, 1e-3) == 4


def test_rule150_and_life_and_code():
    assert sq.eca_counts(150, 5) == [1, 3, 3, 5, 3, 9]
    assert sq.eca_rows(150, 5) == ["#", "###", "#.#.#", "##.#.##", "#...#...#", "###.###.###"]
    g = np.zeros((8, 8), np.uint8)
    g[3, 2:5] = 1                                                   # blinker
    assert np.array_equal(sq.life_step(sq.life_step(g)), g) and not np.array_equal(sq.life_step(g), g)
    glider = np.zeros((10, 10), np.uint8)
    glider[[0, 1, 2, 2, 2], [1, 2, 0, 1, 2]] = 1
    g4 = glider
    for _ in range(4):
        g4 = sq.life_step(g4)
    assert np.array_equal(g4, np.roll(np.roll(glider, 1, 0), 1, 1))
    assert sq.translate(sq.transcribe("ATGGCCTTTTAA")) == "MAF*"
    assert sq.decode_bits("0110100011") == (13, 3)


def test_genetic_algorithm_onemax():
    best, hist = sq.genetic_algorithm(lambda b: b.mean(), 20, pop=50, generations=200, seed=1)
    assert hist[:, 1].max() >= 0.95 and hist[-1, 0] > hist[0, 0]

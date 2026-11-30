import math

import numpy as np
import pytest

from originskit import patterns as pt


def test_gray_scott_uniform_states():
    st = pt.gs_uniform_states(0.04, 0.06)
    assert len(st) == 2 and st[1] == pytest.approx((0.5, 0.2))
    assert pt.gs_saddle_node_k(0.04) == pytest.approx(0.06)
    assert len(pt.gs_uniform_states(0.04, 0.07)) == 1          # beyond the saddle-node: only (1, 0)
    assert len(pt.gs_uniform_states(0.04, 0.05)) == 3
    tr = pt.gs_turing(*pt.PEARSON["coral"])
    assert tr[0]["stable_homogeneous"] and not tr[0]["turing"]  # trivial state stable


def test_gray_scott_regimes():
    names = ["coral", "spots", "holes", "uniform"]
    F = [pt.PEARSON[n][0] for n in names]
    K = [pt.PEARSON[n][1] for n in names]
    u, v, snaps = pt.gray_scott(F, K, n=96, steps=8000, snapshots=10, dtype=np.float32)
    labels = [pt.classify_pattern(v[i], snaps[-2][i])["label"] for i in range(4)]
    assert labels == ["stripes", "spots", "holes", "trivial"]


def test_gray_scott_float64_uniform_is_steady():
    u, v = pt.gray_scott(0.04, 0.06, n=16, steps=200, u0=np.full((16, 16), 0.5), v0=np.full((16, 16), 0.2))
    np.testing.assert_allclose(u, 0.5, atol=1e-12)
    np.testing.assert_allclose(v, 0.2, atol=1e-12)


def test_brusselator():
    assert pt.brusselator_hopf_b(1.0) == 2.0
    tr = np.trace(pt.brusselator_jacobian(1, 1.5))
    assert tr < 0 and np.trace(pt.brusselator_jacobian(1, 3)) > 0
    t, Z = pt.brusselator_simulate(1, 1.5)
    np.testing.assert_allclose(Z[-1], [1.0, 1.5], atol=1e-6)
    t, Z = pt.brusselator_simulate(1, 3)
    st = pt.limit_cycle_stats(t, Z[:, 0])
    assert st["amplitude"] > 2 and 6 < st["period"] < 8
    t, Z = pt.brusselator_simulate(1, 2.05, t_max=800, n_out=40001)
    assert pt.limit_cycle_stats(t, Z[:, 0])["period"] == pytest.approx(2 * math.pi, rel=0.02)   # ω ≈ a at onset


def test_formose():
    t, Y = pt.formose_simulate(t_eval=[0, 10, 13, 15, 20, 30])
    np.testing.assert_allclose(Y[1:, 1], [0.0211, 0.235, 0.434, 0.4995, 0.5], atol=6e-4)
    np.testing.assert_allclose(Y[:, 0] + 2 * Y[:, 1], 1.0, atol=1e-8)     # carbon conserved


def test_lorenz_via_chaoskit():
    pts = pt.lorenz_fixed_points()
    np.testing.assert_allclose(sorted(p[0] for p in pts), [-8.485281, 0, 8.485281], atol=1e-6)
    assert pt.lorenz_hopf_rho() == pytest.approx(24.737, abs=1e-3)
    assert pt.import_chaoskit() is not None
    lam = pt.lyapunov_max(pt.lorenz, [1, 1, 1], n_steps=15000)
    assert lam == pytest.approx(0.906, rel=0.05)
    lc = pt.lyapunov_max(lambda t, z: np.array(pt.brusselator(t, z, 1, 3)), [1.2, 1.0], n_steps=10000)
    assert abs(lc) < 0.02                                                  # limit cycle: λ = 0

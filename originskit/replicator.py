"""Selection dynamics: replicator equation (discrete = Bayes), entropy, games, Price equation,
fixation probabilities, coalescent, gene retention.

Conventions: frequencies are arrays summing to 1; fitness is relative (per generation); population
size N counts individuals (haploid Moran / Wright–Fisher).
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np
from scipy.integrate import solve_ivp

__all__ = [
    "replicator_step", "replicator_iterate", "bayes_update", "entropy", "entropy_trajectory",
    "replicator_ode", "rps_matrix", "fisher_rate", "price_equation", "moran_fixation", "kimura_fixation",
    "moran_simulate_fixation", "coalescent_pmf", "coalescent_mean", "keep_gene", "genome_after_supply",
    "selection_only_solution",
]


def replicator_step(x, f):
    """Discrete replicator x_i' = x_i f_i / sum_j x_j f_j.  Identical to Bayes' rule with prior x and
    likelihoods f (Harper 2009; Shalizi 2009)."""
    x, f = np.asarray(x, float), np.asarray(f, float)
    w = x * f
    s = w.sum()
    if s <= 0:
        raise ValueError("mean fitness is zero")
    return w / s


bayes_update = replicator_step


def replicator_iterate(x, f, t):
    """t discrete generations; returns array of shape (t+1, n)."""
    out = [np.asarray(x, float)]
    for _ in range(t):
        out.append(replicator_step(out[-1], f))
    return np.array(out)


def selection_only_solution(x0, f, t):
    """Closed form of continuous selection dx_i/dt = x_i (f_i - phi): x_i(0) e^{f_i t} / sum."""
    x0, f = np.asarray(x0, float), np.asarray(f, float)
    w = x0 * np.exp(f * t - (f * t).max())
    return w / w.sum()


def entropy(x, base=math.e):
    """Shannon entropy of a frequency vector (0 log 0 = 0)."""
    x = np.asarray(x, float)
    x = x[x > 0]
    return float(-(x * np.log(x)).sum() / math.log(base))


def entropy_trajectory(x, f, t, base=math.e):
    return np.array([entropy(v, base) for v in replicator_iterate(x, f, t)])


def rps_matrix(win=1.0, lose=1.0):
    """Rock–paper–scissors payoff A[i, j] = payoff of i against j (zero-sum when win == lose)."""
    return np.array([[0, -lose, win], [win, 0, -lose], [-lose, win, 0]], float)


def replicator_ode(A, x0, t_max, n_out=500, rtol=1e-10, atol=1e-12):
    """Continuous replicator dx_i/dt = x_i [(A x)_i - x^T A x] for a payoff matrix A."""
    A = np.asarray(A, float)

    def rhs(t, x):
        ax = A @ x
        return x * (ax - x @ ax)

    t = np.linspace(0, t_max, n_out)
    sol = solve_ivp(rhs, (0, t_max), np.asarray(x0, float), t_eval=t, rtol=rtol, atol=atol, method="DOP853")
    return sol.t, sol.y.T


def fisher_rate(x, f):
    """Fisher's fundamental theorem for continuous selection: d(phi)/dt = Var_x(f) >= 0."""
    x, f = np.asarray(x, float), np.asarray(f, float)
    m = x @ f
    return float(x @ (f - m) ** 2)


def price_equation(z, w, dz=None, freqs=None):
    """Price equation w̄ Δz̄ = Cov(w, z) + E(w Δz) (population moments, weights ``freqs``, default
    uniform).  Returns dict with delta_zbar, selection term Cov/w̄, transmission term E(wΔz)/w̄, and
    the direct check (offspring-weighted mean minus parental mean)."""
    z, w = np.asarray(z, float), np.asarray(w, float)
    p = np.full(z.size, 1.0 / z.size) if freqs is None else np.asarray(freqs, float) / np.sum(freqs)
    dz = np.zeros_like(z) if dz is None else np.broadcast_to(np.asarray(dz, float), z.shape)
    wbar, zbar = p @ w, p @ z
    cov = p @ ((w - wbar) * (z - zbar))
    trans = p @ (w * dz)
    direct = (p @ (w * (z + dz))) / wbar - zbar
    return {"delta_zbar": (cov + trans) / wbar, "selection": cov / wbar, "transmission": trans / wbar,
            "wbar": wbar, "zbar": zbar, "cov": cov, "direct": direct}


def moran_fixation(r, N, i=1):
    """Exact fixation probability in the Moran process of i mutants of relative fitness r in a
    population of N: (1 - r^-i)/(1 - r^-N); neutral limit i/N."""
    if abs(r - 1.0) < 1e-12:
        return i / N
    return (1 - r ** (-i)) / (1 - r ** (-N))


def kimura_fixation(s, N, p=None, Ne=None):
    """Kimura diffusion approximation u = (1 - e^{-4 Ne s p}) / (1 - e^{-4 Ne s}) for a diploid
    Wright–Fisher population; default p = 1/(2N), Ne = N.  Haploid: pass N_haploid/2."""
    Ne = N if Ne is None else Ne
    p = 1.0 / (2 * N) if p is None else p
    if abs(s) < 1e-14:
        return p
    return -math.expm1(-4 * Ne * s * p) / -math.expm1(-4 * Ne * s)


def moran_simulate_fixation(r, N, trials=2000, seed=0):
    """Monte-Carlo check of ``moran_fixation`` (embedded birth–death chain, one mutant start)."""
    rng = np.random.default_rng(seed)
    fixed = 0
    for _ in range(trials):
        i = 1
        while 0 < i < N:
            p_up = r * i / (r * i + N - i) * (N - i) / N
            p_dn = (N - i) / (r * i + N - i) * i / N
            i += 1 if rng.random() < p_up / (p_up + p_dn) else -1
        fixed += i == N
    return fixed / trials


def coalescent_pmf(N, t):
    """Discrete-generation coalescence time of two lineages in a population of N (one parent each,
    uniform): P(T = t) = (1/N)(1 - 1/N)^{t-1}."""
    t = np.asarray(t)
    return (1.0 / N) * (1 - 1.0 / N) ** (t - 1)


def coalescent_mean(N):
    return float(N)


def keep_gene(p_supply, cost, benefit):
    """Gene retention rule: encoding g costs ``cost`` always and gives ``benefit`` only when the
    environment fails to supply its product (probability 1 - p_supply).  Keep iff
    benefit (1 - p_supply) > cost, i.e. p_supply < 1 - cost/benefit."""
    return p_supply < 1.0 - cost / benefit


def genome_after_supply(genes, p_supply):
    """genes: dict name -> (cost, benefit); p_supply: dict name -> probability environment supplies it.
    Returns the retained gene list (Spiegelman's Qβ: supplied => lost)."""
    return [g for g, (c, b) in genes.items() if keep_gene(p_supply.get(g, 0.0), c, b)]

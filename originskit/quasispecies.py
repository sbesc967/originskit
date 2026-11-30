"""Eigen quasispecies and error thresholds on arbitrary fitness landscapes.

Model (Eigen 1971; Eigen & Schuster 1979).  Sequences i have replication rate f_i; a copy of i comes
out as j with probability Q_ij (per-site mutation rate ``mu``, alphabet size k: a site keeps its
letter with probability 1 - mu and becomes each other letter with probability mu/(k-1)).  The
continuous replicator–mutator equation

    dx_j/dt = sum_i x_i f_i Q_ij - phi x_j,     phi = sum_i f_i x_i (mean fitness)

has as its stable steady state the Perron eigenvector of ``M F`` (M column-stochastic, M[j, i] = Q_ij,
F = diag f) and phi* = its eigenvalue.  The discrete-time ``x' = W M x`` of Lachmann's lecture
(mutate, then select) has the same eigenvalues; its eigenvector is that of ``W M`` (``order='WM'``).

Three representations, all exact for their inputs:

* **full sequence space** (``Landscape`` with ``k**L`` entries): the mutation operator is a Kronecker
  product of L site matrices and is applied axis-by-axis, never formed, so the eigenproblem is solved
  matrix-free with ARPACK.  Practical to ~2**22 sequences (binary L=22, ACGU L=11).
* **Hamming classes**: if fitness depends only on the distance d from a master sequence (single
  peak, staircases, smooth multiplicative landscapes...), the L+1 classes form an exact Markov
  lumping, including back-mutation and k>2 alphabets.  Practical to L of a few thousand.
* the textbook two-class model without back-mutation, with closed forms.

Units: ``mu`` is a per-site, per-replication probability; fitness is relative (any positive scale);
time is in generations.
"""
from __future__ import annotations

import itertools
import math
from typing import Callable, Optional, Sequence, Union

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, eigs
from scipy.stats import binom

__all__ = [
    "single_peak_Q", "single_peak_steady_state", "single_peak_threshold", "single_peak_threshold_approx",
    "eigen_Lmax", "two_type_WM", "two_type_dominant", "two_type_threshold", "chain_matrices",
    "chain_dominant", "site_matrix", "sequences", "hamming_to", "Landscape", "class_mutation_matrix",
    "steady_state_classes", "steady_state_full", "steady_state", "error_threshold", "simulate_replicator_mutator",
]


# --------------------------------------------------------------------------------------------------
# closed forms (lectures 17, 18)
# --------------------------------------------------------------------------------------------------
def single_peak_Q(mu, L):
    """Error-free copy probability Q = (1 - mu)^L."""
    return (1.0 - mu) ** L


def single_peak_steady_state(f0, mu, L):
    """Master frequency x0* = (f0 Q - 1)/(f0 - 1) (clipped at 0) for the two-class model without
    back-mutation (master fitness f0, all others 1)."""
    Q = single_peak_Q(mu, L)
    return max((f0 * Q - 1.0) / (f0 - 1.0), 0.0)


def single_peak_threshold(f0, L):
    """Exact error threshold of the two-class model: f0 (1-mu)^L = 1  ->  mu_c = 1 - f0^(-1/L)."""
    return 1.0 - f0 ** (-1.0 / L)


def single_peak_threshold_approx(f0, L):
    """Small-mu approximation mu_c ~ ln(f0)/L."""
    return math.log(f0) / L


def eigen_Lmax(sigma, q):
    """Maximum length that can be maintained: L_max = ln(sigma)/(1 - q), q per-site copying fidelity."""
    return math.log(sigma) / (1.0 - q)


def two_type_WM(w1, w2, mu, back=0.0):
    """W M for two types: type 1 -> 2 with prob mu, 2 -> 1 with prob ``back`` (column-stochastic M)."""
    W = np.diag([w1, w2])
    M = np.array([[1 - mu, back], [mu, 1 - back]])
    return W @ M


def two_type_dominant(w1, w2, mu, back=0.0):
    """(dominant eigenvalue, normalised non-negative eigenvector) of W M."""
    vals, vecs = np.linalg.eig(two_type_WM(w1, w2, mu, back))
    i = int(np.argmax(vals.real))
    v = np.abs(vecs[:, i].real)
    return float(vals[i].real), v / v.sum()


def two_type_threshold(w1, w2):
    """mu at which w1 (1 - mu) = w2 (eigenvalue crossing, no back-mutation)."""
    return 1.0 - w2 / w1


def chain_matrices(L, nu, s):
    """Lachmann's Eigen–Schuster chain: state i = number of mismatches (0..L); one mutation per step at
    most: P(i -> i+1) = (L - i) nu, P(i -> i-1) = i nu.  W = diag(1 + s, 1, ..., 1).  Requires L nu <= 1."""
    if L * nu > 1:
        raise ValueError("L*nu must be <= 1 for the one-mutation-per-step chain")
    M = np.zeros((L + 1, L + 1))
    for i in range(L + 1):
        up, down = (L - i) * nu, i * nu
        M[i, i] = 1 - up - down
        if i < L:
            M[i + 1, i] = up
        if i > 0:
            M[i - 1, i] = down
    W = np.eye(L + 1)
    W[0, 0] = 1 + s
    return W, M


def chain_dominant(L, nu, s):
    W, M = chain_matrices(L, nu, s)
    vals, vecs = np.linalg.eig(W @ M)
    i = int(np.argmax(vals.real))
    v = np.abs(vecs[:, i].real)
    return float(vals[i].real), v / v.sum()


# --------------------------------------------------------------------------------------------------
# sequence spaces and landscapes
# --------------------------------------------------------------------------------------------------
def site_matrix(mu, k=2):
    """k x k per-site mutation matrix (symmetric, column-stochastic)."""
    S = np.full((k, k), mu / (k - 1))
    np.fill_diagonal(S, 1 - mu)
    return S


def sequences(L, alphabet="01"):
    """All sequences in the index order used throughout (first position most significant)."""
    return ["".join(t) for t in itertools.product(alphabet, repeat=L)]


def hamming_to(master_index, L, k=2):
    """Hamming distance of every sequence (by index) to the sequence with index ``master_index``."""
    digits = np.indices((k,) * L).reshape(L, -1)
    m = np.array(np.unravel_index(master_index, (k,) * L))
    return (digits != m[:, None]).sum(axis=0)


class Landscape:
    """A fitness landscape on sequences of length L over ``alphabet``.

    Build it with one of:
      * ``Landscape(values, L, alphabet)``  – array of k**L fitnesses in ``sequences()`` order;
      * ``Landscape.from_function(fn, L, alphabet)`` – fn(str) -> fitness, evaluated on all k**L strings;
      * ``Landscape.from_dict(d, L, alphabet, default)`` – listed sequences, others ``default``;
      * ``Landscape.classes(class_fitness, L, k, master)`` – fitness by Hamming class (vector of L+1
        values or callable d -> f); never enumerates sequences.
    """

    def __init__(self, values=None, L=None, alphabet="01", class_fitness=None, master=None, k=None):
        self.alphabet = alphabet if isinstance(alphabet, str) else "".join(alphabet)
        self.k = int(k or len(self.alphabet))
        self.L = int(L)
        self.class_fitness = None if class_fitness is None else np.asarray(class_fitness, float)
        self.values = None if values is None else np.asarray(values, float)
        if self.values is not None and self.values.size != self.k ** self.L:
            raise ValueError(f"need {self.k ** self.L} fitness values, got {self.values.size}")
        if self.values is not None and (self.values < 0).any():
            raise ValueError("fitness must be non-negative")
        self.master = master

    @property
    def is_class(self):
        return self.class_fitness is not None

    @classmethod
    def from_function(cls, fn: Callable[[str], float], L, alphabet="01", max_states=2 ** 22):
        k = len(alphabet)
        if k ** L > max_states:
            raise ValueError(f"{k}^{L} sequences is too many to enumerate; if fitness depends only on the "
                             "distance from a master sequence use Landscape.classes()")
        return cls(np.array([fn(s) for s in sequences(L, alphabet)], float), L, alphabet)

    @classmethod
    def from_dict(cls, d, L, alphabet="01", default=1.0):
        k = len(alphabet)
        idx = {c: i for i, c in enumerate(alphabet)}
        v = np.full(k ** L, float(default))
        for s, f in d.items():
            if len(s) != L:
                raise ValueError(f"sequence {s!r} has length {len(s)} != {L}")
            v[int(np.ravel_multi_index([idx[c] for c in s], (k,) * L))] = f
        return cls(v, L, alphabet)

    @classmethod
    def classes(cls, class_fitness, L, k=2, master=None):
        cf = np.array([class_fitness(d) for d in range(L + 1)], float) if callable(class_fitness) else np.asarray(class_fitness, float)
        if cf.size != L + 1:
            raise ValueError("class fitness needs L+1 values (d = 0..L)")
        return cls(None, L, "".join(chr(65 + i) for i in range(k)), class_fitness=cf, master=master, k=k)

    @classmethod
    def single_peak(cls, f0, L, k=2, f1=1.0):
        return cls.classes(np.r_[f0, np.full(L, f1)], L, k)

    @classmethod
    def multiplicative(cls, s, L, k=2):
        """f(d) = (1 - s)^d: smooth landscape, no sharp threshold (a known non-example)."""
        return cls.classes((1 - s) ** np.arange(L + 1), L, k)

    @classmethod
    def random_rugged(cls, L, alphabet="01", seed=0, sigma=0.5):
        """House-of-cards landscape: i.i.d. log-normal fitness per sequence."""
        rng = np.random.default_rng(seed)
        return cls(np.exp(sigma * rng.standard_normal(len(alphabet) ** L)), L, alphabet)

    def master_index(self):
        if self.is_class:
            return 0
        return int(np.argmax(self.values)) if self.master is None else int(self.master)

    def master_sequence(self):
        if self.is_class:
            return None
        return sequences_at(self.master_index(), self.L, self.alphabet)


def sequences_at(index, L, alphabet):
    k = len(alphabet)
    digits = np.unravel_index(index, (k,) * L)
    return "".join(alphabet[int(d)] for d in digits)


# --------------------------------------------------------------------------------------------------
# Hamming-class reduction
# --------------------------------------------------------------------------------------------------
def class_mutation_matrix(L, mu, k=2, back_mutation=True, tol=1e-300):
    """(L+1)x(L+1) column-stochastic matrix M[j, i] = P(class i -> class j) for one replication.

    From class i (i mismatches): each mismatched site reverts to the master letter with probability
    mu/(k-1) (moves to another wrong letter otherwise: stays a mismatch); each of the L-i matched sites
    mutates with probability mu.  j = i - a + b with a ~ Bin(i, mu/(k-1)), b ~ Bin(L-i, mu).
    ``back_mutation=False`` sets the revert probability to 0 (Eigen's usual simplification)."""
    r = mu / (k - 1) if back_mutation else 0.0
    M = np.zeros((L + 1, L + 1))
    for i in range(L + 1):
        pa = binom.pmf(np.arange(i + 1), i, r) if r > 0 else np.r_[1.0, np.zeros(i)]
        pb = binom.pmf(np.arange(L - i + 1), L - i, mu)
        a_nz = np.flatnonzero(pa > tol)
        b_nz = np.flatnonzero(pb > tol)
        pa_t, pb_t = pa[a_nz[0]:a_nz[-1] + 1], pb[b_nz[0]:b_nz[-1] + 1]
        conv = np.convolve(pa_t[::-1], pb_t)       # index t <-> (b - a) offset
        # b - a ranges from b_nz[0] - a_nz[-1] to b_nz[-1] - a_nz[0]
        start = i + b_nz[0] - a_nz[-1]
        js = start + np.arange(conv.size)
        ok = (js >= 0) & (js <= L)
        M[js[ok], i] += conv[ok]
    M /= M.sum(axis=0, keepdims=True)
    return M


def _perron(A_matvec, n, v0=None, dense=None):
    """Dominant (Perron) eigenpair of a non-negative operator."""
    if dense is not None and n <= 600:
        vals, vecs = np.linalg.eig(dense)
        i = int(np.argmax(vals.real))
        v = np.abs(vecs[:, i].real)
        return float(vals[i].real), v / v.sum()
    op = LinearOperator((n, n), matvec=A_matvec, dtype=float)
    vals, vecs = eigs(op, k=1, which="LR", v0=v0, tol=1e-12, maxiter=20000)
    v = np.abs(vecs[:, 0].real)
    return float(vals[0].real), v / v.sum()


def steady_state_classes(landscape: Landscape, mu, order="MW", back_mutation=True):
    """Quasispecies over Hamming classes.  Returns dict with ``x`` (class frequencies, d = 0..L),
    ``mean_fitness`` (phi* = dominant eigenvalue), ``master_freq`` (frequency of the single master
    sequence = x[0]), ``mean_distance``."""
    L, k = landscape.L, landscape.k
    M = class_mutation_matrix(L, mu, k, back_mutation)
    F = landscape.class_fitness
    A = (M * F[None, :]) if order == "MW" else (F[:, None] * M)
    lam, x = _perron(lambda v: A @ v, L + 1, dense=A)
    d = np.arange(L + 1)
    return {"x": x, "mean_fitness": lam, "master_freq": float(x[0]), "mean_distance": float(d @ x),
            "L": L, "k": k, "mu": mu}


def _kron_apply(v, S, L, k):
    """Apply S^{(x)L} (Kronecker power) to v without forming it."""
    t = v.reshape((k,) * L)
    for ax in range(L):
        t = np.moveaxis(np.tensordot(S, t, axes=([1], [ax])), 0, ax)
    return t.reshape(-1)


def steady_state_full(landscape: Landscape, mu, order="MW"):
    """Quasispecies over all k**L sequences (matrix-free).  Also returns the class distribution with
    respect to the master (fittest) sequence."""
    L, k, f = landscape.L, landscape.k, landscape.values
    S = site_matrix(mu, k)
    n = k ** L
    if order == "MW":
        mv = lambda v: _kron_apply(f * v, S, L, k)
    else:
        mv = lambda v: f * _kron_apply(v, S, L, k)
    dense = None
    if n <= 600:
        Mfull = S
        for _ in range(L - 1):
            Mfull = np.kron(Mfull, S)
        dense = Mfull * f[None, :] if order == "MW" else f[:, None] * Mfull
    lam, x = _perron(mv, n, v0=np.full(n, 1.0 / n), dense=dense)
    mi = landscape.master_index()
    d = hamming_to(mi, L, k)
    cls = np.bincount(d, weights=x, minlength=L + 1)
    return {"x": x, "mean_fitness": lam, "master_freq": float(x[mi]), "master_index": mi,
            "class_x": cls, "mean_distance": float(d @ x), "L": L, "k": k, "mu": mu}


def steady_state(landscape: Landscape, mu, order="MW", back_mutation=True):
    """Dispatch to the class or full-space solver."""
    if landscape.is_class:
        return steady_state_classes(landscape, mu, order, back_mutation)
    return steady_state_full(landscape, mu, order)


def error_threshold(landscape: Landscape, mu_range=None, n_grid=60, criterion="localization", level=None,
                    back_mutation=True, tol=1e-6):
    """Numerical error threshold for any landscape.

    criterion:
      * 'localization' (default, level 0.5) – smallest mu at which the localisation
        ell(mu) = 1 - <d>/(L (k-1)/k) falls below ``level``.  <d> is the mean Hamming distance from
        the master (fittest) sequence; ell = 1 means the population sits on the master, ell = 0 means
        it is as spread as random sequences.  This is the order parameter used for the class model
        with back-mutation, where x_master never reaches exactly 0.
      * 'master' (level 1e-3) – smallest mu at which the master-sequence frequency falls below
        ``level``.  Without back-mutation this converges to the exact threshold as level -> 0.
    The mu grid is log-spaced over ``mu_range``; the crossing is refined by bisection to relative
    ``tol``.  Returns dict with mu_c and the scanned curve (mu, master_freq, localization,
    mean_fitness).  For a smooth landscape (e.g. multiplicative) the curve has no jump: the value is a
    crossover, not a phase transition - inspect the curve.
    """
    L, k = landscape.L, landscape.k
    if criterion not in ("localization", "master"):
        raise ValueError("criterion must be 'localization' or 'master'")
    if level is None:
        level = 0.5 if criterion == "localization" else 1e-3
    if mu_range is None:
        mu_range = (1e-4 / max(L, 1), min(0.5, (k - 1) / k * 0.999))
    mus = np.geomspace(mu_range[0], mu_range[1], n_grid)
    dmax = L * (k - 1) / k
    idx = 1 if criterion == "localization" else 0

    def evaluate(mu):
        r = steady_state(landscape, mu, back_mutation=back_mutation)
        return r["master_freq"], 1.0 - r["mean_distance"] / dmax, r["mean_fitness"]

    vals = np.array([evaluate(m) for m in mus])
    xm, ell, phi = vals[:, 0], vals[:, 1], vals[:, 2]
    y = vals[:, idx]
    below = np.flatnonzero(y < level)
    if below.size == 0:
        mu_c = float("nan")
    elif below[0] == 0:
        mu_c = float(mus[0])
    else:
        a, b = mus[below[0] - 1], mus[below[0]]
        while (b - a) > tol * a:
            m = math.sqrt(a * b)
            if evaluate(m)[idx] < level:
                b = m
            else:
                a = m
        mu_c = math.sqrt(a * b)
    return {"mu_c": float(mu_c), "criterion": criterion, "level": level, "mu": mus, "master_freq": xm,
            "localization": ell, "mean_fitness": phi}


def simulate_replicator_mutator(landscape: Landscape, mu, x0=None, t_max=200.0, n_out=200):
    """Integrate dx/dt = M F x - phi x over Hamming classes or full space (scipy solve_ivp, LSODA)."""
    from scipy.integrate import solve_ivp
    if landscape.is_class:
        M = class_mutation_matrix(landscape.L, mu, landscape.k)
        F = landscape.class_fitness
        A = lambda x: M @ (F * x)
        n = landscape.L + 1
    else:
        S = site_matrix(mu, landscape.k)
        F = landscape.values
        A = lambda x: _kron_apply(F * x, S, landscape.L, landscape.k)
        n = F.size
    if x0 is None:
        x0 = np.zeros(n)
        x0[landscape.master_index()] = 1.0
    rhs = lambda t, x: A(x) - (F @ x) * x
    t = np.linspace(0, t_max, n_out)
    sol = solve_ivp(rhs, (0, t_max), x0, t_eval=t, method="LSODA", rtol=1e-8, atol=1e-11)
    return sol.t, sol.y.T

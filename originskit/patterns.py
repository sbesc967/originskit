"""Chemical pattern formation and oscillation: Gray–Scott reaction–diffusion (simulation, batched
parameter sweeps, regime classification, homogeneous states and Turing analysis), the Brusselator,
the formose autocatalytic cycle, and Lorenz checks (via chaoskit when available).

Gray–Scott (Pearson 1993 conventions):
    u_t = D_u ∇²u - u v² + F (1 - u)
    v_t = D_v ∇²v + u v² - (F + k) v
with D_u = 2e-5, D_v = 1e-5 on a periodic square of side 2.5 discretised by 256 points (h = 2.5/256),
forward Euler with dt = 1.  ``gray_scott`` keeps h fixed when you change the grid size, so a smaller
grid is a smaller window on the same chemistry (patterns keep their wavelength).
"""
from __future__ import annotations

import math
import os
import sys
from typing import Optional, Sequence

import numpy as np
from scipy import ndimage
from scipy.integrate import solve_ivp

__all__ = [
    "gs_uniform_states", "gs_saddle_node_k", "gs_jacobian", "gs_dispersion", "gs_turing", "gray_scott",
    "classify_pattern", "gs_sweep", "PEARSON", "brusselator", "brusselator_fixed_point",
    "brusselator_jacobian", "brusselator_hopf_b", "brusselator_simulate", "limit_cycle_stats",
    "formose_rhs", "formose_simulate", "lorenz", "lorenz_fixed_points", "lorenz_hopf_rho", "lyapunov_max", "import_chaoskit",
]

PEARSON = {
    "coral": (0.0545, 0.062),     # worms / labyrinth ("kappa"-like)
    "spots": (0.0367, 0.0649),    # self-replicating spots ("mitosis", lambda/mu)
    "holes": (0.039, 0.058),      # negative spots (delta-like)
    "chaos": (0.026, 0.051),      # beta: spatiotemporal chaos
    "uniform": (0.09, 0.059),     # outside the pattern region: decays to (1, 0)
}
DU, DV, H = 2e-5, 1e-5, 2.5 / 256


# --------------------------------------------------------------------------------------------------
# homogeneous states and linear stability
# --------------------------------------------------------------------------------------------------
def gs_uniform_states(F, k, tol=1e-12):
    """All spatially uniform steady states (u, v): the trivial (1, 0) plus the non-trivial pair
    v = [F ± sqrt(F² - 4F(F+k)²)] / (2(F+k)), u = (F+k)/v, which exist iff F >= 4 (F+k)²
    (a single double root on the boundary)."""
    out = [(1.0, 0.0)]
    a = F + k
    disc = F * F - 4 * F * a * a
    if disc < -tol:
        return out
    disc = max(disc, 0.0)
    roots = {(F + s * math.sqrt(disc)) / (2 * a) for s in (+1, -1)}
    if disc <= tol:
        roots = {F / (2 * a)}
    for v in sorted(roots, reverse=True):
        out.append((a / v, v))
    return out


def gs_saddle_node_k(F):
    """k on the saddle-node curve F = 4 (F + k)²:  k = sqrt(F)/2 - F."""
    return math.sqrt(F) / 2 - F


def gs_jacobian(u, v, F, k):
    return np.array([[-v * v - F, -2 * u * v], [v * v, 2 * u * v - (F + k)]])


def gs_dispersion(u, v, F, k, q, Du=DU, Dv=DV):
    """Largest real part of the growth rate of a perturbation exp(i q x) about a uniform state
    (q in inverse length units of the PDE, i.e. 1/(domain units))."""
    J = gs_jacobian(u, v, F, k)
    q = np.atleast_1d(q)
    out = np.empty(q.size)
    for i, qq in enumerate(q):
        out[i] = np.linalg.eigvals(J - qq * qq * np.diag([Du, Dv])).real.max()
    return out


def gs_turing(F, k, Du=DU, Dv=DV, qmax=None):
    """Linear analysis of every uniform state: stable without diffusion?  Turing-unstable (a band
    of q > 0 grows while q = 0 decays)?  Returns a list of dicts."""
    qmax = qmax or math.pi / H
    qs = np.linspace(0, qmax, 2000)
    res = []
    for (u, v) in gs_uniform_states(F, k):
        g = gs_dispersion(u, v, F, k, qs, Du, Dv)
        res.append({"u": u, "v": v, "growth_q0": float(g[0]), "max_growth": float(g.max()),
                    "q_max": float(qs[int(np.argmax(g))]),
                    "stable_homogeneous": bool(g[0] < 0), "turing": bool(g[0] < 0 and g.max() > 0)})
    return res


# --------------------------------------------------------------------------------------------------
# simulation
# --------------------------------------------------------------------------------------------------
def _lap(a, out=None, pad=None):
    """Periodic 5-point Laplacian over the last two axes (grid units), using a reusable padded buffer."""
    if pad is None:
        pad = np.empty(a.shape[:-2] + (a.shape[-2] + 2, a.shape[-1] + 2), a.dtype)
    if out is None:
        out = np.empty_like(a)
    pad[..., 1:-1, 1:-1] = a
    pad[..., 0, 1:-1] = a[..., -1, :]
    pad[..., -1, 1:-1] = a[..., 0, :]
    pad[..., 1:-1, 0] = a[..., :, -1]
    pad[..., 1:-1, -1] = a[..., :, 0]
    np.add(pad[..., :-2, 1:-1], pad[..., 2:, 1:-1], out=out)
    out += pad[..., 1:-1, :-2]
    out += pad[..., 1:-1, 2:]
    out -= 4 * a
    return out


def gray_scott(F, k, n=128, steps=10000, Du=DU, Dv=DV, h=H, dt=1.0, seed=0, seed_size=None, noise=0.01,
               u0=None, v0=None, snapshots=0, dtype=np.float64):
    """Simulate Gray–Scott on an n×n periodic grid (vectorised over parameters: ``F`` and ``k`` may be
    arrays of the same length P, giving a batch of P independent simulations).

    Initial condition (Pearson): u = 1, v = 0 except a central square (side n*20/256, at least 6
    cells) with u = 0.5, v = 0.25, then ±``noise`` multiplicative noise everywhere.
    Returns (u, v) with shape (n, n) or (P, n, n); with ``snapshots`` > 0 also a list of v arrays
    taken at evenly spaced times (for dynamics detection).  ``dtype=np.float32`` roughly halves the
    run time (used by ``gs_sweep``); patterns are unaffected, but use float64 for quantitative work.
    """
    F = np.atleast_1d(np.asarray(F, float))
    k = np.atleast_1d(np.asarray(k, float))
    P = max(F.size, k.size)
    F = np.broadcast_to(F, (P,))[:, None, None].astype(dtype)
    k = np.broadcast_to(k, (P,))[:, None, None].astype(dtype)
    ru, rv = Du * dt / h ** 2, Dv * dt / h ** 2
    if max(ru, rv) > 0.25:
        raise ValueError(f"explicit scheme unstable: D dt/h^2 = {max(ru, rv):.3f} > 0.25")
    rng = np.random.default_rng(seed)
    if u0 is None:
        u = np.ones((P, n, n))
        v = np.zeros((P, n, n))
        s = seed_size or max(6, int(round(n * 20 / 256)))
        a, b = n // 2 - s // 2, n // 2 - s // 2 + s
        u[:, a:b, a:b] = 0.5
        v[:, a:b, a:b] = 0.25
        u *= 1 + noise * (2 * rng.random(u.shape) - 1)
        v *= 1 + noise * (2 * rng.random(v.shape) - 1)
    else:
        u = np.broadcast_to(np.asarray(u0, float), (P, n, n)).copy()
        v = np.broadcast_to(np.asarray(v0, float), (P, n, n)).copy()
    u, v = u.astype(dtype), v.astype(dtype)
    ru, rv, dt = dtype(ru), dtype(rv), dtype(dt)
    snaps = []
    every = steps // snapshots if snapshots else 0
    pad = np.empty((P, n + 2, n + 2), dtype)
    Lu, Lv, uvv = np.empty_like(u), np.empty_like(v), np.empty_like(u)
    Fk = F + k
    for t in range(1, steps + 1):
        _lap(u, Lu, pad)
        _lap(v, Lv, pad)
        np.multiply(v, v, out=uvv)
        uvv *= u
        # u += ru Lu - dt uvv + dt F (1 - u);  v += rv Lv + dt uvv - dt (F + k) v
        uvv *= dt
        Lu *= ru
        Lu -= uvv
        Lu += dt * F * (1 - u)
        Lv *= rv
        Lv += uvv
        Lv -= dt * Fk * v
        u += Lu
        v += Lv
        if every and t % every == 0:
            snaps.append(v.copy() if P > 1 else v[0].copy())
    if P == 1:
        u, v = u[0], v[0]
    if snapshots:
        return u, v, snaps
    return u, v


def classify_pattern(v, v_prev=None, uniform_tol=1e-3):
    """Classify a Gray–Scott v-field (2-D array).  Heuristic, documented:

    * 'uniform' : std(v) < uniform_tol ('trivial' if mean v < 1e-3, else 'uniform_nontrivial').
    * Otherwise threshold v at mid-range; the minority phase (``holes`` if the high-v phase covers
      > 55 %) is labelled into connected components (periodic wrap merged).
    * 'spots' : >= 3 components, median component compact (area / bounding-circle area > 0.35 and
      aspect ratio < 2.5);  'stripes' : otherwise (labyrinths, worms, coral, long fronts);
      'holes' : low-v spots in a high-v background;  'single' : one or two blobs covering < 20 % of
      the domain (the seed has not spread yet, or a lone pulse).
    * ``dynamic`` = True when the field still changed by > 2 % (mean |Δv| / mean v) since ``v_prev``.
    """
    v = np.asarray(v, float)
    out = {"std": float(v.std()), "mean": float(v.mean())}
    if v_prev is not None:
        out["change"] = float(np.abs(v - v_prev).mean() / max(v.mean(), 1e-12))
        out["dynamic"] = out["change"] > 0.02
    else:
        out["change"], out["dynamic"] = None, False
    if v.std() < uniform_tol:
        out["label"] = "uniform" if v.mean() >= 1e-3 else "trivial"
        out["n_components"] = 0
        return out
    thr = 0.5 * (v.min() + v.max())
    high = v > thr
    frac = float(high.mean())
    out["high_fraction"] = frac
    minority = ~high if frac > 0.55 else high
    lab, ncomp = _label_periodic(minority)
    out["n_components"] = ncomp
    if ncomp == 0:
        out["label"] = "uniform"
        return out
    sizes, compact, aspect = [], [], []
    for i in range(1, ncomp + 1):
        ys, xs = np.nonzero(lab == i)
        area = ys.size
        sizes.append(area)
        # second moments (wrap ignored inside a component: periodic merge keeps the label, but
        # moments of a wrapped blob are inflated; acceptable for classification)
        cy, cx = ys.mean(), xs.mean()
        cov = np.cov(np.vstack([ys - cy, xs - cx])) if area > 2 else np.eye(2)
        ev = np.sort(np.linalg.eigvalsh(cov))[::-1]
        aspect.append(math.sqrt(max(ev[0], 1e-9) / max(ev[1], 1e-9)))
        r = math.sqrt(max(ev[0], 1e-9)) * 2
        compact.append(area / (math.pi * r * r + 1e-9))
    sizes, compact, aspect = map(np.array, (sizes, compact, aspect))
    out.update({"median_area": float(np.median(sizes)), "median_aspect": float(np.median(aspect)),
                "median_compactness": float(np.median(compact)), "largest_fraction": float(sizes.max() / sizes.sum())})
    minority_frac = float(minority.mean())
    out["minority_fraction"] = minority_frac
    if ncomp <= 2 and minority_frac < 0.2:
        out["label"] = "single"
    elif ncomp >= 3 and np.median(aspect) < 2.5 and np.median(compact) > 0.35 and out["largest_fraction"] < 0.5:
        out["label"] = "holes" if frac > 0.55 else "spots"
    else:
        out["label"] = "stripes"
    return out


def _label_periodic(mask):
    lab, n = ndimage.label(mask)
    if n == 0:
        return lab, 0
    parent = list(range(n + 1))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in list(zip(lab[0, :], lab[-1, :])) + list(zip(lab[:, 0], lab[:, -1])):
        if a and b:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
    roots = sorted({find(i) for i in range(1, n + 1)})
    remap = np.zeros(n + 1, dtype=int)
    for i in range(1, n + 1):
        remap[i] = roots.index(find(i)) + 1
    return remap[lab], len(roots)


def gs_sweep(Fs, ks, n=64, steps=8000, seed=0):
    """Batched sweep over the grid Fs × ks.  Returns dict with 'F', 'k' (2-D grids), 'label' (2-D
    object array), 'v' (final fields, shape (len(ks), len(Fs), n, n)) and per-run metrics.  All runs
    are integrated together as one vectorised batch."""
    Fg, kg = np.meshgrid(np.asarray(Fs, float), np.asarray(ks, float))
    u, v, snaps = gray_scott(Fg.ravel(), kg.ravel(), n=n, steps=steps, seed=seed, snapshots=10, dtype=np.float32)
    prev = snaps[-2]
    labels, metrics = [], []
    for i in range(Fg.size):
        c = classify_pattern(v[i], prev[i])
        labels.append(c["label"] + ("*" if c.get("dynamic") and c["label"] not in ("trivial", "uniform") else ""))
        # '*' = still changing at the end: replicating spots, moving fronts, spatiotemporal chaos
        metrics.append(c)
    return {"F": Fg, "k": kg, "label": np.array(labels, dtype=object).reshape(Fg.shape),
            "v": v.reshape(Fg.shape + (n, n)), "metrics": metrics}


# --------------------------------------------------------------------------------------------------
# Brusselator
# --------------------------------------------------------------------------------------------------
def brusselator(t, z, a=1.0, b=3.0):
    """dx/dt = a - (b+1) x + x² y,  dy/dt = b x - x² y (dimensionless)."""
    x, y = z
    return [a - (b + 1) * x + x * x * y, b * x - x * x * y]


def brusselator_fixed_point(a, b):
    return (a, b / a)


def brusselator_jacobian(a, b):
    return np.array([[b - 1, a * a], [-b, -a * a]])


def brusselator_hopf_b(a):
    """Hopf bifurcation at b_c = 1 + a² (trace of the Jacobian = b - 1 - a²; det = a² > 0)."""
    return 1 + a * a


def brusselator_simulate(a=1.0, b=3.0, z0=(1.2, 1.0), t_max=200.0, n_out=20001):
    t = np.linspace(0, t_max, n_out)
    sol = solve_ivp(brusselator, (0, t_max), z0, args=(a, b), t_eval=t, rtol=1e-9, atol=1e-11, method="LSODA")
    return sol.t, sol.y.T


def limit_cycle_stats(t, x, discard=0.5):
    """Amplitude (max - min) and mean period from upward crossings of the mean, after discarding the
    first ``discard`` fraction."""
    i0 = int(len(t) * discard)
    tt, xx = t[i0:], x[i0:]
    m = xx.mean()
    up = np.flatnonzero((xx[:-1] < m) & (xx[1:] >= m))
    if len(up) < 2:
        return {"amplitude": float(xx.max() - xx.min()), "period": float("nan")}
    tc = tt[up] + (m - xx[up]) / (xx[up + 1] - xx[up]) * (tt[up + 1] - tt[up])
    return {"amplitude": float(xx.max() - xx.min()), "period": float(np.diff(tc).mean())}


# --------------------------------------------------------------------------------------------------
# formose
# --------------------------------------------------------------------------------------------------
def formose_rhs(t, z, k0=1e-6, k=1.0):
    """Core formose kinetics (mass action), C1 = formaldehyde, X = glycolaldehyde-equivalents:
       2 C1 -> X (k0, slow initiation);  X + 2 C1 -> 2 X (k, autocatalytic cycle, rate k C1 X).
    dC1/dt = -2 k0 C1² - 2 k C1 X;  dX/dt = k0 C1² + k C1 X.  Carbon C1 + 2X is conserved."""
    c1, x = z
    return [-2 * k0 * c1 * c1 - 2 * k * c1 * x, k0 * c1 * c1 + k * c1 * x]


def formose_simulate(k0=1e-6, k=1.0, C1=1.0, X0=0.0, t_eval=None, t_max=40.0):
    t_eval = np.linspace(0, t_max, 4001) if t_eval is None else np.asarray(t_eval, float)
    sol = solve_ivp(formose_rhs, (0, float(t_eval.max())), [C1, X0], args=(k0, k), t_eval=t_eval,
                    rtol=1e-10, atol=1e-14, method="LSODA")
    return sol.t, sol.y.T


# --------------------------------------------------------------------------------------------------
# Lorenz (reuses chaoskit)
# --------------------------------------------------------------------------------------------------
def import_chaoskit():
    """Import chaoskit if installed, else from /workspace/chaoskit (sibling checkout); None if absent."""
    try:
        import chaoskit  # noqa: F401
        return chaoskit
    except ImportError:
        for cand in (os.environ.get("CHAOSKIT_PATH"), os.path.join(os.path.dirname(__file__), "..", "..", "chaoskit"),
                     "/workspace/chaoskit"):
            if cand and os.path.isdir(os.path.join(cand, "chaoskit")):
                sys.path.insert(0, os.path.abspath(cand))
                try:
                    import chaoskit  # noqa: F401
                    return chaoskit
                except ImportError:
                    sys.path.pop(0)
    return None


def lorenz_fixed_points(sigma=10.0, rho=28.0, beta=8.0 / 3.0):
    ck = import_chaoskit()
    if ck is not None:
        from chaoskit.fixedpoints import lorenz_fixed_points as lfp
        return [np.asarray(p, float) for p in lfp(sigma, rho, beta)]
    c = math.sqrt(beta * (rho - 1)) if rho > 1 else 0.0
    pts = [np.zeros(3)]
    if rho > 1:
        pts += [np.array([c, c, rho - 1]), np.array([-c, -c, rho - 1])]
    return pts


def lyapunov_max(F, x0, dt=0.01, n_steps=20000, transient=2000, d0=1e-8):
    """Largest Lyapunov exponent of a flow F(t, x) by Benettin two-trajectory renormalisation, using
    chaoskit's RK4 step when available (same integrator as chaoskit's tests), else a local RK4.
    Returns exponent per time unit (0 for a limit cycle, < 0 for a stable fixed point)."""
    ck = import_chaoskit()
    if ck is not None:
        from chaoskit.flows import rk4_step
    else:
        def rk4_step(F, t, x, h):
            k1 = np.asarray(F(t, x)); k2 = np.asarray(F(t + h / 2, x + h / 2 * k1))
            k3 = np.asarray(F(t + h / 2, x + h / 2 * k2)); k4 = np.asarray(F(t + h, x + h * k3))
            return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    x = np.asarray(x0, float)
    for _ in range(transient):
        x = rk4_step(F, 0.0, x, dt)
    y = x + d0 / math.sqrt(x.size)
    acc = 0.0
    for _ in range(n_steps):
        x = rk4_step(F, 0.0, x, dt)
        y = rk4_step(F, 0.0, y, dt)
        d = np.linalg.norm(y - x)
        acc += math.log(d / d0)
        y = x + (y - x) * (d0 / d)
    return acc / (n_steps * dt)


def lorenz(t, z, sigma=10.0, rho=28.0, beta=8.0 / 3.0):
    ck = import_chaoskit()
    if ck is not None:
        from chaoskit.flows import lorenz as lz
        return lz(t, z, sigma, rho, beta)
    x, y, w = z
    return np.array([sigma * (y - x), x * (rho - w) - y, x * y - beta * w])


def lorenz_hopf_rho(sigma=10.0, beta=8.0 / 3.0):
    """Subcritical Hopf of C± at rho_H = sigma (sigma + beta + 3)/(sigma - beta - 1)."""
    return sigma * (sigma + beta + 3) / (sigma - beta - 1)

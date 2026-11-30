"""Information and sequence tools: Jukes–Cantor distance, SELEX enrichment, genetic code, 1-D
elementary cellular automata (rule 150), Game of Life, and a small genetic algorithm.
"""
from __future__ import annotations

import math
from typing import Callable, Optional

import numpy as np

__all__ = [
    "jc69_distance", "jc69_p_same", "selex_rounds", "selex_rounds_to", "CODON_TABLE", "transcribe",
    "translate", "eca_run", "eca_counts", "eca_rows", "life_step", "genetic_algorithm", "decode_bits",
]


def jc69_distance(p):
    """Jukes–Cantor corrected distance d = -3/4 ln(1 - 4p/3) (substitutions/site); inf for p >= 3/4."""
    if p >= 0.75:
        return math.inf
    return -0.75 * math.log(1 - 4.0 * p / 3.0)


def jc69_p_same(d):
    """Probability a site is unchanged after branch length d: 1/4 + 3/4 e^{-4d/3}."""
    return 0.25 + 0.75 * math.exp(-4.0 * d / 3.0)


def selex_rounds(f0, p_active, p_inactive, rounds):
    """In-vitro selection: f' = p_a f / (p_a f + p_i (1 - f)).  Returns f_0..f_rounds."""
    f = [f0]
    for _ in range(rounds):
        x = f[-1]
        f.append(p_active * x / (p_active * x + p_inactive * (1 - x)))
    return np.array(f)


def selex_rounds_to(target, f0, p_active, p_inactive, max_rounds=1000):
    """Rounds needed for the active fraction to reach ``target``."""
    f = f0
    for t in range(1, max_rounds + 1):
        f = p_active * f / (p_active * f + p_inactive * (1 - f))
        if f >= target:
            return t
    return None


_BASES = "UCAG"
_AA = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
CODON_TABLE = {a + b + c: _AA[16 * i + 4 * j + k] for i, a in enumerate(_BASES) for j, b in enumerate(_BASES)
               for k, c in enumerate(_BASES)}


def transcribe(dna_coding):
    return dna_coding.upper().replace("T", "U")


def translate(rna, stop_at_stop=False):
    rna = rna.upper().replace("T", "U")
    out = []
    for i in range(0, len(rna) - 2, 3):
        aa = CODON_TABLE[rna[i:i + 3]]
        out.append(aa)
        if aa == "*" and stop_at_stop:
            break
    return "".join(out)


def eca_run(rule=150, steps=5, width=None, init=None):
    """Elementary CA from a single 1 (or ``init``) on a 0 background wide enough never to wrap."""
    width = width or 2 * steps + 3
    x = np.zeros(width, dtype=np.uint8) if init is None else np.asarray(init, np.uint8)
    if init is None:
        x[width // 2] = 1
    table = np.array([(rule >> i) & 1 for i in range(8)], np.uint8)
    rows = [x.copy()]
    for _ in range(steps):
        idx = (np.roll(x, 1) << 2) | (x << 1) | np.roll(x, -1)
        x = table[idx]
        rows.append(x.copy())
    return np.array(rows)


def eca_counts(rule=150, steps=5):
    return [int(r.sum()) for r in eca_run(rule, steps)]


def eca_rows(rule=150, steps=5):
    out = []
    for r in eca_run(rule, steps):
        nz = np.flatnonzero(r)
        out.append("".join("#" if c else "." for c in r[nz[0]:nz[-1] + 1]) if nz.size else "")
    return out


def life_step(grid):
    """Conway's Game of Life (B3/S23) on a periodic grid."""
    g = np.asarray(grid, np.uint8)
    n = sum(np.roll(np.roll(g, i, 0), j, 1) for i in (-1, 0, 1) for j in (-1, 0, 1) if (i, j) != (0, 0))
    return ((n == 3) | ((g == 1) & (n == 2))).astype(np.uint8)


def decode_bits(bits, n_parts=2):
    L = len(bits) // n_parts
    return tuple(int(bits[i * L:(i + 1) * L], 2) for i in range(n_parts))


def genetic_algorithm(fitness: Callable[[np.ndarray], float], L, pop=50, generations=200, p_mut=None,
                      p_cross=0.7, seed=0):
    """Roulette-wheel GA with one-point crossover and bit-flip mutation.  Returns (best, history) where
    history rows are (mean fitness, best fitness) per generation."""
    rng = np.random.default_rng(seed)
    p_mut = 1.0 / L if p_mut is None else p_mut
    P = rng.integers(0, 2, (pop, L), dtype=np.uint8)
    hist = []
    best, best_f = None, -np.inf
    for _ in range(generations):
        f = np.array([fitness(ind) for ind in P], float)
        i = int(np.argmax(f))
        if f[i] > best_f:
            best, best_f = P[i].copy(), f[i]
        hist.append((f.mean(), f.max()))
        w = f - f.min() + 1e-12
        parents = P[rng.choice(pop, size=pop, p=w / w.sum())]
        children = parents.copy()
        for a in range(0, pop - 1, 2):
            if rng.random() < p_cross:
                c = rng.integers(1, L)
                children[a, c:], children[a + 1, c:] = parents[a + 1, c:].copy(), parents[a, c:].copy()
        flips = rng.random(children.shape) < p_mut
        P = children ^ flips.astype(np.uint8)
    return best, np.array(hist)

"""originskit: computable models from the SFI Origins of Life course.

Modules: raf (autocatalytic sets on real reaction networks), quasispecies (Eigen error thresholds on
arbitrary landscapes), replicator (selection dynamics, Price, fixation), patterns (Gray–Scott,
Brusselator, formose, Lorenz), energetics (thermo/kinetics/redox/bioenergetics/scaling under real
conditions), astro (dating, habitable zone, exoplanet estimates), seqtools (JC69, SELEX, CA, GA).
"""
from . import raf, quasispecies, replicator, patterns, energetics, astro, seqtools  # noqa: F401

__version__ = "0.1.0"
__all__ = ["raf", "quasispecies", "replicator", "patterns", "energetics", "astro", "seqtools"]

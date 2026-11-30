"""Command line.

  python -m originskit demo [--out DIR] [--quick]
  python -m originskit raf NETWORK [--food A,B | --food-file F] [--format sbml|json|csv|text]
                           [--catalysts auto|modifiers|genes|both] [--genes-as-food] [--compartment-food e]
                           [--spontaneous] [--irr 5] [--seed 0] [--time-budget 30] [--json OUT]
  python -m originskit threshold --f0 10 --L 100 [--k 2]
  python -m originskit gs-sweep [--F0 .01 --F1 .08 --nF 8 --k0 .045 --k1 .07 --nk 6 --n 64 --steps 6000]
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np


def _cmd_raf(a):
    from .raf import Network, report
    food = set()
    if a.food:
        food |= {x.strip() for x in a.food.split(",") if x.strip()}
    if a.food_file:
        with open(a.food_file) as fh:
            food |= {x.strip() for line in fh for x in line.replace(",", " ").split() if x.strip() and not x.startswith("#")}
    kw = {}
    fmt = a.format
    p = a.network.lower()
    is_sbml = fmt == "sbml" or (fmt is None and p.endswith((".xml", ".sbml")))
    if is_sbml:
        kw.update(catalysts=a.catalysts, include_compartment_food=a.compartment_food)
    net = Network.load(a.network, fmt=fmt, **kw)
    if a.genes_as_food:
        genes = {m for r in net.reactions for alt in r.catalysts for m in alt}
        genes -= {m for r in net.reactions for m in list(r.reactants) + list(r.products)}
        food |= genes
    if food:
        unknown = sorted(f for f in food if f not in net.mol_index)
        if unknown and not a.genes_as_food:
            print(f"note: {len(unknown)} food molecules do not occur in the network: {unknown[:10]}", file=sys.stderr)
        net = net.with_food(set(net.food) | food)
    if not net.food:
        print("warning: empty food set - nothing can be produced. Pass --food or --food-file "
              "(SBML: boundaryCondition species are food by default).", file=sys.stderr)
    rep = report(net, spontaneous=a.spontaneous, n_irr=a.irr, seed=a.seed, time_budget=a.time_budget)
    print(rep["text"])
    if a.list:
        print("\nmaxRAF reactions:")
        for rid in rep["maxraf"]:
            print("  " + str(net.reactions[net.rxn_index[rid]]))
    if a.json:
        out = {k: v for k, v in rep.items() if k != "text"}
        with open(a.json, "w") as fh:
            json.dump(out, fh, indent=1)
        print(f"\nwrote {a.json}")
    return 0 if rep["maxraf_size"] else 1


def _cmd_demo(a):
    from .plotting import demo
    res = demo(a.out, quick=a.quick)
    for k, p in res["paths"].items():
        print(f"{k}: {p}")
    print(f"Gray–Scott classification: {res['gray_scott_labels']}  ({res['seconds']} s)")
    return 0


def _cmd_threshold(a):
    from . import quasispecies as qs
    land = qs.Landscape.single_peak(a.f0, a.L, k=a.k)
    r = qs.error_threshold(land)
    print(f"single peak f0={a.f0}, L={a.L}, k={a.k}")
    print(f"  numerical (localisation 0.5, with back-mutation): mu_c = {r['mu_c']:.6f}")
    print(f"  two-class exact 1 - f0^(-1/L) = {qs.single_peak_threshold(a.f0, a.L):.6f};  ln(f0)/L = {qs.single_peak_threshold_approx(a.f0, a.L):.6f}")
    return 0


def _cmd_gs(a):
    from .patterns import gs_sweep
    Fs, ks = np.linspace(a.F0, a.F1, a.nF), np.linspace(a.k0, a.k1, a.nk)
    r = gs_sweep(Fs, ks, n=a.n, steps=a.steps)
    print("F \\ k  " + " ".join(f"{k:>9.4f}" for k in ks))
    for j, F in enumerate(Fs[::-1]):
        jj = len(Fs) - 1 - j
        print(f"{F:6.4f} " + " ".join(f"{r['label'][i, jj]:>9}" for i in range(len(ks))))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m originskit", description="originskit command line")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="write demo plots")
    d.add_argument("--out", default="/workspace/work/ool/demo")
    d.add_argument("--quick", action="store_true")
    r = sub.add_parser("raf", help="maxRAF / irrRAF analysis of a reaction network")
    r.add_argument("network")
    r.add_argument("--food")
    r.add_argument("--food-file")
    r.add_argument("--format", choices=["sbml", "json", "csv", "text"])
    r.add_argument("--catalysts", default="auto", choices=["auto", "modifiers", "genes", "both"])
    r.add_argument("--genes-as-food", action="store_true", help="treat enzymes/gene products as available")
    r.add_argument("--compartment-food", help="add every species of this SBML compartment to the food set")
    r.add_argument("--spontaneous", action="store_true", help="uncatalysed reactions may be in a RAF")
    r.add_argument("--irr", type=int, default=5, help="number of irreducible RAFs to sample")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--time-budget", type=float, default=30.0)
    r.add_argument("--list", action="store_true", help="print every maxRAF reaction")
    r.add_argument("--json")
    t = sub.add_parser("threshold", help="single-peak error threshold")
    t.add_argument("--f0", type=float, default=10.0)
    t.add_argument("--L", type=int, default=100)
    t.add_argument("--k", type=int, default=2)
    g = sub.add_parser("gs-sweep", help="Gray–Scott regime map")
    for nm, df in (("--F0", 0.01), ("--F1", 0.08), ("--k0", 0.045), ("--k1", 0.07)):
        g.add_argument(nm, type=float, default=df)
    g.add_argument("--nF", type=int, default=8)
    g.add_argument("--nk", type=int, default=6)
    g.add_argument("--n", type=int, default=64)
    g.add_argument("--steps", type=int, default=6000)
    a = ap.parse_args(argv)
    return {"raf": _cmd_raf, "demo": _cmd_demo, "threshold": _cmd_threshold, "gs-sweep": _cmd_gs}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())

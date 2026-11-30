"""RAF tests: course cases (lecture 46), parsers, a real metabolic network (BiGG e_coli_core), and
the binary polymer model."""
import json
import os
import subprocess
import sys
import time

import numpy as np
import pytest

from conftest import DATA, ROOT
from originskit.raf import (Network, Reaction, binary_polymer_model, closure, essential_reactions, irr_raf,
                            is_raf, max_caf, max_raf, parse_gene_rule, raf_probability, report,
                            sample_irr_rafs, with_enzyme_synthesis)

VK = """food: A, B
r1: A + A -> AA [BB]
r2: B + B -> BB [AA]
"""
TOY = """food: a, b
r1: a + b -> ab [abb]
r2: ab + b -> abb [ab]
r3: a + a -> aa [zz]
r4: aa + b -> aab [a]
"""


def test_von_kiedrowski_pair_is_raf_not_caf():
    net = Network.from_text(VK)
    r = max_raf(net)
    assert sorted(r.reactions) == ["r1", "r2"]
    assert is_raf(net, ["r1", "r2"])
    assert not is_raf(net, ["r1"])                      # r1 alone: BB never produced
    assert len(max_caf(net)) == 0                       # cannot start from food alone


def test_vk_bootstrap_becomes_caf():
    net = Network.from_text(VK.replace("[AA]", "[AA, A]"))
    assert sorted(max_caf(net).reactions) == ["r1", "r2"]


def test_course_toy_network_and_prune_reasons():
    net = Network.from_text(TOY)
    r = max_raf(net)
    assert sorted(r.reactions) == ["r1", "r2"]
    assert r.removed["r3"] == (1, "no catalyst producible")
    assert r.removed["r4"] == (2, "reactant not producible")
    assert closure(net) == {"a", "b", "ab", "abb", "aa", "aab"}


def test_text_format_features():
    net = Network.from_text("""
        food: A, B, C          # comment
        r1: 2 A -> A2 [E & C]  # joint catalysis
        r2: A2 + B <-> P [A2] {P}
        A + C -> E [P]         # auto id
    """)
    assert {r.id for r in net.reactions} == {"r1", "r2", "r2_rev", "r3"}
    r1 = net.reactions[net.rxn_index["r1"]]
    assert r1.reactants == {"A": 2.0} and r1.catalysts == [frozenset({"E", "C"})]
    res = max_raf(net)
    assert sorted(res.reactions) == ["r1", "r2", "r2_rev", "r3"]
    rep = report(net)
    assert set(rep["inhibited_in_maxraf"]) == {"r2", "r2_rev"}     # inhibitor P is producible
    # breaking the joint catalyst (C missing) kills the whole cycle
    assert len(max_raf(net.with_food({"A", "B"}))) == 0


def test_csv_loader(tmp_path):
    p = tmp_path / "net.csv"
    p.write_text("id,reactants,products,catalysts,reversible\nfood,A;B,,,\n"
                 "r1,A + A,AA,BB,0\nr2,B + B,BB,AA|X&Y,0\n")
    net = Network.from_csv(str(p))
    assert net.food == {"A", "B"}
    assert net.reactions[1].catalysts == [frozenset({"AA"}), frozenset({"X", "Y"})]
    assert len(max_raf(net)) == 2


def test_sbml_modifiers_inline():
    sbml = """<?xml version="1.0"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1"><model id="vk">
<listOfSpecies><species id="A" compartment="c" boundaryCondition="true"/><species id="B" compartment="c" boundaryCondition="true"/>
<species id="AA" compartment="c"/><species id="BB" compartment="c"/></listOfSpecies>
<listOfReactions>
<reaction id="r1" reversible="false"><listOfReactants><speciesReference species="A" stoichiometry="2"/></listOfReactants>
<listOfProducts><speciesReference species="AA"/></listOfProducts><listOfModifiers><modifierSpeciesReference species="BB"/></listOfModifiers></reaction>
<reaction id="r2" reversible="false"><listOfReactants><speciesReference species="B" stoichiometry="2"/></listOfReactants>
<listOfProducts><speciesReference species="BB"/></listOfProducts><listOfModifiers><modifierSpeciesReference species="AA"/></listOfModifiers></reaction>
</listOfReactions></model></sbml>"""
    net = Network.from_sbml(sbml)
    assert net.food == {"A", "B"}
    assert net.reactions[0].reactants == {"A": 2.0}
    assert sorted(max_raf(net).reactions) == ["r1", "r2"]


def test_gene_rule_dnf():
    assert parse_gene_rule("b1 or (b2 and b3)") == [frozenset({"b1"}), frozenset({"b2", "b3"})]
    assert set(parse_gene_rule("(b1 or b2) and b3")) == {frozenset({"b1", "b3"}), frozenset({"b2", "b3"})}
    assert parse_gene_rule("") == []


# ---- real data: E. coli core metabolism (BiGG e_coli_core, Orth et al. 2010) ---------------------------
MED = ["glc__D_e", "nh4_e", "pi_e", "o2_e", "h2o_e", "h_e", "co2_e"]
COF = ["atp_c", "adp_c", "nad_c", "nadp_c", "coa_c", "q8_c"]
PREC = {m: 1.0 for m in ["3pg_c", "accoa_c", "e4p_c", "f6p_c", "g3p_c", "g6p_c", "gln__L_c", "glu__L_c",
                         "oaa_c", "pep_c", "pyr_c", "r5p_c", "atp_c", "nadph_c"]}


@pytest.fixture(scope="module")
def ecoli():
    return Network.from_cobra_json(os.path.join(DATA, "e_coli_core.json"))


def test_ecoli_json_and_sbml_agree(ecoli):
    sb = Network.from_sbml(os.path.join(DATA, "e_coli_core.xml"))
    strip = lambda s: s[2:] if s[:2] in ("R_", "M_") else s
    assert len(ecoli) == len(sb) == 115           # 75 internal reactions + 40 reverse directions
    a = {r.id: (r.reactants, r.products, set(r.catalysts)) for r in ecoli.reactions}
    b = {strip(r.id): ({strip(k): v for k, v in r.reactants.items()}, {strip(k): v for k, v in r.products.items()},
                       set(r.catalysts)) for r in sb.reactions}
    assert a == b
    genes = {m for r in ecoli.reactions for al in r.catalysts for m in al}
    assert len(genes) == 137 and len(ecoli.molecules) - len(genes) == 72


def test_ecoli_needs_seed_to_start(ecoli):
    """With enzymes given, glucose + inorganic medium alone reaches only 13 metabolites: the PTS glucose
    transporter needs PEP and nothing makes ATP/NAD from scratch in the core model.  Adding six
    cofactors and a single PEP seed makes 68 of 72 metabolites and the biomass reaction reachable."""
    genes = {m for r in ecoli.reactions for al in r.catalysts for m in al}
    net = ecoli.with_food(set(MED) | genes)
    r = max_raf(net, spontaneous=True)
    assert len(r.closure - genes) == 13 and "BIOMASS_Ecoli_core_w_GAM" not in r
    net = ecoli.with_food(set(MED + COF + ["pep_c"]) | genes)
    r = max_raf(net, spontaneous=True)
    assert len(r.closure - genes) == 68 and "BIOMASS_Ecoli_core_w_GAM" in r and len(r) == 111
    # without the seed, cofactors alone do not suffice
    assert "BIOMASS_Ecoli_core_w_GAM" not in max_raf(ecoli.with_food(set(MED + COF) | genes), spontaneous=True)


def test_ecoli_with_enzyme_synthesis_is_raf_not_caf(ecoli):
    net = with_enzyme_synthesis(ecoli.with_food(set(MED + COF + ["pep_c"])), PREC)
    r = max_raf(net, spontaneous=True)
    assert len(r) == 249 and "SYN_ribosome" in r and "BIOMASS_Ecoli_core_w_GAM" in r
    assert len(max_caf(net, spontaneous=True)) == 0          # nothing starts without a ribosome
    assert len(max_raf(with_enzyme_synthesis(ecoli.with_food(set(MED + COF)), PREC), spontaneous=True)) == 0
    ess = set(essential_reactions(net, r))
    # anaplerosis + the oxidative TCA arm to 2-oxoglutarate + N assimilation + the ribosome
    assert {"PPC", "CS", "ACONTa", "ACONTb", "ICDHyr", "GLUDy_rev", "GLNS", "NH4t", "SYN_ribosome"} <= ess
    irr = irr_raf(net, r, seed=3)
    assert is_raf(net, irr, spontaneous=True)
    assert 35 <= len(irr) <= 60
    for rid in irr[:: max(1, len(irr) // 8)]:                 # irreducible: no reaction can go
        assert not is_raf(net, [x for x in irr if x != rid], spontaneous=True)
        assert len(max_raf(net, [x for x in irr if x != rid], spontaneous=True)) == 0


# ---- binary polymer model ------------------------------------------------------------------------------
def test_binary_polymer_sizes():
    for n in (4, 6):
        net = binary_polymer_model(n, 1.0, seed=0)
        assert len(net.molecules) == 2 ** (n + 1) - 2
        assert len(net) == 2 * ((n - 2) * 2 ** (n + 1) + 4)        # pairs, each as ligation + cleavage
        assert len(net.food) == 6


def test_maxraf_scales_to_tens_of_thousands_of_reactions():
    net = binary_polymer_model(10, 1.5, seed=1)
    assert len(net) == 32776
    t = time.perf_counter()
    r = max_raf(net)
    assert time.perf_counter() - t < 3.0
    assert len(r) > 0


def test_irr_rafs_are_irreducible_on_random_instance():
    net = binary_polymer_model(6, 2.5, seed=4)
    r = max_raf(net)
    assert len(r) > 0
    irrs = sample_irr_rafs(net, r, n=3, seed=0)
    assert irrs
    for irr in irrs:
        assert is_raf(net, irr)
        for rid in irr:
            assert len(max_raf(net, [x for x in irr if x != rid])) == 0


def test_raf_probability_rises_between_one_and_two():
    """Stochastic (fixed seeds): RAFs are rare at f = 0.5 and near-certain at f = 2.5 (n = 7), with the
    50 % point inside the course's 1-2 window (Hordijk & Steel 2004)."""
    fs = [0.5, 1.0, 1.5, 2.5]
    p = raf_probability(fs, n=7, samples=30, seed=0)
    assert p[0] <= 0.25 and p[-1] >= 0.9
    assert p[1] < 0.6 < p[2] or (p[1] <= 0.5 <= p[2])
    assert np.all(np.diff(p) >= -0.15)


def test_cli_raf(tmp_path):
    p = tmp_path / "vk.txt"
    p.write_text(VK)
    out = tmp_path / "r.json"
    res = subprocess.run([sys.executable, "-m", "originskit", "raf", str(p), "--json", str(out)], cwd=ROOT,
                         capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    assert "maxRAF: 2 reactions" in res.stdout
    d = json.loads(out.read_text())
    assert d["maxcaf_size"] == 0 and d["irr_raf_sizes"] == [2]
    res = subprocess.run([sys.executable, "-m", "originskit", "raf", os.path.join(DATA, "e_coli_core.xml"),
                          "--food", ",".join("M_" + m for m in MED + COF + ["pep_c"]), "--genes-as-food",
                          "--spontaneous", "--irr", "1"], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0 and "maxRAF: 111 reactions" in res.stdout


def test_closure_paths_agree():
    """The vectorised (large active set) and queue (small subnetwork) closures give identical results."""
    from originskit.raf import _closure_idx, _closure_vec
    net = binary_polymer_model(7, 1.5, seed=5)
    rng = np.random.default_rng(0)
    for frac in (1.0, 0.7, 0.3, 0.05):
        act = rng.random(len(net)) < frac
        a = _closure_vec(net, act)
        b = _closure_idx(net, act)
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_sample_irr_rafs_respects_time_budget():
    net = binary_polymer_model(10, 1.5, seed=1)
    t = time.perf_counter()
    out = sample_irr_rafs(net, n=5, time_budget=1.0)
    assert time.perf_counter() - t < 4.0 and isinstance(out, list)

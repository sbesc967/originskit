"""Reflexively autocatalytic, food-generated (RAF) sets: Hordijk–Steel algorithms on real networks.

A *catalytic reaction system* (CRS) is a set of reactions, each with reactants, products and zero or
more catalyst alternatives, plus a food set F of molecules assumed available.  A RAF is a nonempty
subset R' of reactions such that

1. every reaction in R' is catalysed by at least one molecule (or joint set) in ``cl_R'(F)``, and
2. every reactant of every reaction in R' is in ``cl_R'(F)``,

where ``cl_R'(F)`` is the closure of F under R' (food plus everything producible from it by R',
ignoring catalysis).  The maxRAF (the union of all RAFs) is found in polynomial time by repeatedly
computing the closure and dropping reactions that lack a reactant or a catalyst in it.

Catalysts
---------
``Reaction.catalysts`` is a list of *alternatives*; each alternative is a frozenset of molecules that
must all be present together (joint catalysis, e.g. an enzyme complex ``b0001 & b0002``).  A reaction
with an empty list is uncatalysed; by default an uncatalysed reaction can never be in a RAF
(``spontaneous=False``).  Pass ``spontaneous=True`` to treat uncatalysed reactions as always
allowed (useful for metabolic models whose transport/diffusion steps carry no enzyme).

Inputs
------
* ``Network.from_text`` – CatlyzeNet-like plain text::

      food: A, B
      r1: A + A -> AA [BB]
      r2: 2 B -> BB [AA, A & C]      # two alternatives; the second is a joint catalyst
      r3: X <-> Y [E] {I}            # reversible; {...} lists inhibitors (reported, see limits)

* ``Network.from_csv`` – columns ``id, reactants, products, catalysts[, inhibitors, reversible]``.
  Species lists are ``2 A + B`` or ``A;B``; catalyst alternatives are separated by ``|`` or ``,``
  and joint catalysts by ``&``.
* ``Network.from_sbml`` – SBML Level 2/3 via ElementTree (no libsbml).  Reactants/products from
  ``listOfReactants/Products``; catalysts from ``listOfModifiers`` (any modifier, or only those with a
  catalysis SBO term when ``modifier_sbo='catalyst'``) and/or the fbc ``geneProductAssociation``
  (``or`` = alternatives, ``and`` = joint).  Species with ``boundaryCondition="true"`` become food
  by default.  ``reversible="true"`` (or a negative fbc lower bound) adds the reverse reaction.
* ``Network.from_cobra_json`` – COBRA/BiGG JSON (``gene_reaction_rule`` gives catalysts).

Limits (documented honestly)
----------------------------
* Inhibition is parsed and reported but the maxRAF ignores it: finding a maximal *uninhibited* RAF
  is NP-hard in general (Mossel & Steel 2005).  ``report()`` flags maxRAF reactions whose inhibitor
  is producible.
* Irreducible RAFs are *sampled* (random removal order); enumerating all irrRAFs is exponential.
* Stoichiometry and kinetics are ignored: a RAF says a network *can* be self-sustaining, not that it
  will be dynamically (no concentrations, no dilution, no rates).
"""
from __future__ import annotations

import csv
import io
import json
import math
import random
import re
import time
import xml.etree.ElementTree as ET
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

__all__ = [
    "Reaction", "Network", "RAFResult", "closure", "max_raf", "max_caf", "is_raf",
    "irr_raf", "sample_irr_rafs", "essential_reactions", "report", "binary_polymer_model",
    "raf_probability", "parse_gene_rule", "with_enzyme_synthesis",
]


# --------------------------------------------------------------------------------------------------
# data model
# --------------------------------------------------------------------------------------------------
@dataclass
class Reaction:
    id: str
    reactants: Dict[str, float]
    products: Dict[str, float]
    catalysts: List[frozenset] = field(default_factory=list)
    inhibitors: frozenset = field(default_factory=frozenset)
    name: str = ""

    def __str__(self):
        def side(d):
            return " + ".join((f"{c:g} {m}" if c != 1 else m) for m, c in d.items()) or "∅"
        cat = ", ".join(" & ".join(sorted(a)) for a in self.catalysts)
        s = f"{self.id}: {side(self.reactants)} -> {side(self.products)}"
        if cat:
            s += f" [{cat}]"
        if self.inhibitors:
            s += " {" + ", ".join(sorted(self.inhibitors)) + "}"
        return s


class Network:
    """A catalytic reaction system with an integer index built for fast closure computations."""

    def __init__(self, reactions: Sequence[Reaction], food: Iterable[str], name: str = "network"):
        self.name = name
        self.reactions: List[Reaction] = list(reactions)
        ids = [r.id for r in self.reactions]
        if len(set(ids)) != len(ids):
            seen, dup = set(), set()
            for i in ids:
                (dup if i in seen else seen).add(i)
            raise ValueError(f"duplicate reaction ids: {sorted(dup)[:10]}")
        mols = set(food)
        for r in self.reactions:
            mols.update(r.reactants)
            mols.update(r.products)
            for a in r.catalysts:
                mols.update(a)
            mols.update(r.inhibitors)
        self.molecules: List[str] = sorted(mols)
        self.mol_index = {m: i for i, m in enumerate(self.molecules)}
        self.food = frozenset(food)
        self.rxn_index = {r.id: i for i, r in enumerate(self.reactions)}
        self._build()

    # ---- index -----------------------------------------------------------------------------------
    def _build(self):
        mi = self.mol_index
        self._reac = [np.array(sorted({mi[m] for m in r.reactants}), dtype=np.int64) for r in self.reactions]
        self._prod = [np.array(sorted({mi[m] for m in r.products}), dtype=np.int64) for r in self.reactions]
        self._cat = [[tuple(mi[m] for m in a) for a in r.catalysts] for r in self.reactions]
        consumers: List[List[int]] = [[] for _ in self.molecules]
        for j, rr in enumerate(self._reac):
            for m in rr:
                consumers[m].append(j)
        self._consumers = consumers
        self._nreac = np.array([len(x) for x in self._reac], dtype=np.int64)
        self._food_idx = np.array(sorted(mi[m] for m in self.food), dtype=np.int64)
        nR, nM = len(self.reactions), len(self.molecules)
        self._A = _csr_from_lists(self._reac, nR, nM)          # reactants (distinct)
        self._B = _csr_from_lists(self._prod, nR, nM)            # products (R x M)
        self._BT = self._B.T.tocsr()                            # transposed (M x R)
        self._set_catalysis([[a for a in alts] for alts in self._cat])

    def _set_catalysis(self, cat):
        """Install a catalyst table (list per reaction of tuples of molecule indices)."""
        self._cat = cat
        alt_rxn, alt_mols = [], []
        for j, alts in enumerate(cat):
            for a in alts:
                alt_rxn.append(j)
                alt_mols.append(a)
        self._alt_rxn = np.array(alt_rxn, dtype=np.int64)
        self._alt = _csr_from_lists(alt_mols, len(alt_mols), len(self.molecules))
        self._alt_size = np.array([len(a) for a in alt_mols], dtype=np.int64)
        self._has_cat = np.zeros(len(self.reactions), dtype=bool)
        self._has_cat[self._alt_rxn] = True

    def __len__(self):
        return len(self.reactions)

    def __repr__(self):
        return f"Network({self.name!r}: {len(self.reactions)} reactions, {len(self.molecules)} molecules, {len(self.food)} food)"

    def mask(self, ids=None):
        """Boolean reaction mask (all reactions if ``ids`` is None)."""
        if ids is None:
            return np.ones(len(self.reactions), dtype=bool)
        m = np.zeros(len(self.reactions), dtype=bool)
        for i in ids:
            m[self.rxn_index[i]] = True
        return m

    def ids(self, mask) -> List[str]:
        return [self.reactions[j].id for j in np.flatnonzero(mask)]

    def with_food(self, food: Iterable[str]) -> "Network":
        return Network(self.reactions, food, self.name)

    def subnetwork(self, ids) -> "Network":
        keep = set(ids)
        return Network([r for r in self.reactions if r.id in keep], self.food, self.name + "_sub")

    def to_text(self) -> str:
        out = ["food: " + ", ".join(sorted(self.food))]
        out += [str(r) for r in self.reactions]
        return "\n".join(out) + "\n"

    # ---- loaders ---------------------------------------------------------------------------------
    @classmethod
    def from_text(cls, text: str, food: Optional[Iterable[str]] = None, name: str = "network") -> "Network":
        """Parse the plain-text format described in the module docstring. ``#`` starts a comment."""
        food_set = set(food or [])
        parsed = []
        for raw in text.splitlines():
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            low = line.lower()
            if low.startswith("food:") or low.startswith("food ="):
                food_set.update(_split_list(line.split(":", 1)[1] if ":" in line else line.split("=", 1)[1]))
                continue
            m = re.match(r"^([^:\s][^:]*?)\s*:\s*(.*)$", line)
            if m and ("->" in m.group(2) or "=>" in m.group(2)):
                parsed.append((m.group(1).strip(), m.group(2)))
            else:
                parsed.append((None, line))
        used = {rid for rid, _ in parsed if rid}
        rxns, auto = [], 0
        for rid, body in parsed:
            if rid is None:
                auto += 1
                while f"r{auto}" in used:
                    auto += 1
                rid = f"r{auto}"
                used.add(rid)
            rxns.extend(_parse_reaction_body(rid, body))
        return cls(rxns, food_set, name)

    @classmethod
    def from_csv(cls, path_or_text: str, food: Optional[Iterable[str]] = None, name: Optional[str] = None,
                 delimiter: Optional[str] = None) -> "Network":
        """CSV/TSV with a header containing id, reactants, products, catalysts (optional inhibitors,
        reversible).  Rows whose id is ``food`` list food molecules in the reactants column."""
        text = _read(path_or_text)
        if delimiter is None:
            delimiter = "\t" if text.split("\n", 1)[0].count("\t") > text.split("\n", 1)[0].count(",") else ","
        rows = list(csv.DictReader(io.StringIO(text), delimiter=delimiter))
        food_set = set(food or [])
        rxns = []
        for k, row in enumerate(rows):
            row = {(a or "").strip().lower(): (b or "").strip() for a, b in row.items()}
            rid = row.get("id") or row.get("reaction") or f"r{k + 1}"
            if rid.lower() == "food":
                food_set.update(_split_list(row.get("reactants", "")))
                continue
            reac = _parse_side(row.get("reactants", ""))
            prod = _parse_side(row.get("products", ""))
            cats = _parse_catalysts(row.get("catalysts", ""))
            inh = frozenset(_split_list(row.get("inhibitors", "")))
            rev = row.get("reversible", "").lower() in ("1", "true", "yes", "y")
            rxns.append(Reaction(rid, reac, prod, cats, inh, row.get("name", "")))
            if rev:
                rxns.append(Reaction(rid + "_rev", prod, reac, cats, inh))
        return cls(rxns, food_set, name or "csv_network")

    @classmethod
    def from_sbml(cls, path_or_text: str, food: Optional[Iterable[str]] = None, catalysts: str = "auto",
                  modifier_sbo: str = "any", boundary_as_food: bool = True, split_reversible: bool = True,
                  include_compartment_food: Optional[str] = None, name: Optional[str] = None) -> "Network":
        """Lightweight SBML reader (ElementTree, namespace-agnostic).

        catalysts: 'modifiers' | 'genes' | 'both' | 'auto' (modifiers if any reaction has them, else genes).
        modifier_sbo: 'any' – every modifier is a catalyst; 'catalyst' – only modifiers whose sboTerm is
            SBO:0000013 (catalyst) or a child (SBO:0000460 enzymatic catalyst), or that have no sboTerm.
        Species with ``boundaryCondition=true`` are added to the food set when ``boundary_as_food``.
        ``include_compartment_food='e'`` also adds every species in that compartment id.
        Reactions with no products (exchange/sink pseudo-reactions) are skipped.
        """
        text = _read(path_or_text)
        root = ET.fromstring(text.encode() if isinstance(text, str) else text)

        def ln(tag):
            return tag.rsplit("}", 1)[-1]

        def attr(el, key):
            for k, v in el.attrib.items():
                if ln(k) == key:
                    return v
            return None

        model = next((e for e in root.iter() if ln(e.tag) == "model"), None)
        if model is None:
            raise ValueError("no <model> element: not an SBML file?")
        mname = name or attr(model, "id") or attr(model, "name") or "sbml_model"
        species_comp, boundary = {}, set()
        for sp in (e for e in model.iter() if ln(e.tag) == "species"):
            sid = attr(sp, "id")
            species_comp[sid] = attr(sp, "compartment")
            if (attr(sp, "boundaryCondition") or "").lower() == "true":
                boundary.add(sid)
        gene_label = {}
        for gp in (e for e in model.iter() if ln(e.tag) == "geneProduct"):
            gid = attr(gp, "id")
            gene_label[gid] = attr(gp, "label") or gid
        params = {}
        for p in (e for e in model.iter() if ln(e.tag) == "parameter"):
            try:
                params[attr(p, "id")] = float(attr(p, "value"))
            except (TypeError, ValueError):
                pass

        reactions_el = [e for e in model.iter() if ln(e.tag) == "reaction"]
        any_modifiers = any(ln(c.tag) == "modifierSpeciesReference" for r in reactions_el for c in r.iter())
        use_mod = catalysts in ("modifiers", "both") or (catalysts == "auto" and any_modifiers)
        use_gene = catalysts in ("genes", "both") or (catalysts == "auto" and not any_modifiers)

        rxns = []
        for rel in reactions_el:
            rid = attr(rel, "id")
            reac, prod, mods, gene_alts = {}, {}, [], []
            for child in rel:
                t = ln(child.tag)
                if t in ("listOfReactants", "listOfProducts"):
                    tgt = reac if t == "listOfReactants" else prod
                    for sr in child:
                        s = attr(sr, "species")
                        st = attr(sr, "stoichiometry")
                        tgt[s] = tgt.get(s, 0.0) + (float(st) if st not in (None, "") else 1.0)
                elif t == "listOfModifiers":
                    for sr in child:
                        s = attr(sr, "species")
                        sbo = (attr(sr, "sboTerm") or "").upper()
                        if modifier_sbo == "any" or sbo in ("", "SBO:0000013", "SBO:0000460"):
                            mods.append(s)
                elif t == "geneProductAssociation":
                    for sub in child:
                        gene_alts = _gpa_to_alternatives(sub, ln, attr, gene_label)
            cats: List[frozenset] = []
            if use_mod:
                cats += [frozenset([m]) for m in mods]
            if use_gene:
                cats += gene_alts
            cats = list(dict.fromkeys(cats))
            if not prod or not reac:
                continue
            rev = (attr(rel, "reversible") or "false").lower() == "true"
            lb = attr(rel, "lowerFluxBound")
            if lb is not None and lb in params:
                rev = params[lb] < 0
            rxns.append(Reaction(rid, reac, prod, cats, frozenset(), attr(rel, "name") or ""))
            if rev and split_reversible:
                rxns.append(Reaction(rid + "_rev", prod, reac, cats, frozenset(), attr(rel, "name") or ""))
        food_set = set(food or [])
        if boundary_as_food:
            food_set |= boundary
        if include_compartment_food:
            food_set |= {s for s, c in species_comp.items() if c == include_compartment_food}
        return cls(rxns, food_set, mname)

    @classmethod
    def from_cobra_json(cls, path_or_text: str, food: Optional[Iterable[str]] = None, split_reversible: bool = True,
                        skip_exchange: bool = True, name: Optional[str] = None) -> "Network":
        """COBRA/BiGG JSON model.  Catalysts come from ``gene_reaction_rule``; reversibility from
        ``lower_bound < 0``.  Exchange/demand/sink reactions (one-sided) are skipped."""
        d = json.loads(_read(path_or_text))
        rxns = []
        for r in d["reactions"]:
            reac = {m: -c for m, c in r["metabolites"].items() if c < 0}
            prod = {m: c for m, c in r["metabolites"].items() if c > 0}
            if skip_exchange and (not reac or not prod):
                continue
            cats = parse_gene_rule(r.get("gene_reaction_rule", ""))
            rxns.append(Reaction(r["id"], reac, prod, cats, frozenset(), r.get("name", "")))
            if split_reversible and r.get("lower_bound", 0) < 0:
                rxns.append(Reaction(r["id"] + "_rev", prod, reac, cats, frozenset(), r.get("name", "")))
        return cls(rxns, set(food or []), name or d.get("id", "cobra_model"))

    @classmethod
    def load(cls, path: str, fmt: Optional[str] = None, **kw) -> "Network":
        """Dispatch on file extension: .xml/.sbml, .json, .csv/.tsv, anything else = text format."""
        p = path.lower()
        fmt = fmt or ("sbml" if p.endswith((".xml", ".sbml")) else "json" if p.endswith(".json")
                      else "csv" if p.endswith((".csv", ".tsv")) else "text")
        if fmt == "sbml":
            return cls.from_sbml(path, **kw)
        if fmt == "json":
            return cls.from_cobra_json(path, **kw)
        if fmt == "csv":
            return cls.from_csv(path, **kw)
        return cls.from_text(_read(path), name=kw.pop("name", path.rsplit("/", 1)[-1]), **kw)


# --------------------------------------------------------------------------------------------------
# parsing helpers
# --------------------------------------------------------------------------------------------------
def _read(path_or_text: str) -> str:
    if "\n" in path_or_text or "<" in path_or_text[:200] or path_or_text.lstrip().startswith("{"):
        return path_or_text
    with open(path_or_text, encoding="utf-8") as fh:
        return fh.read()


def _split_list(s: str) -> List[str]:
    return [t.strip() for t in re.split(r"[,;\s]+", s) if t.strip()]


def _parse_side(s: str) -> Dict[str, float]:
    s = s.strip()
    if not s or s in ("∅", "0", "-"):
        return {}
    parts = re.split(r"\s+\+\s+|;", s) if (" + " in s or ";" in s) else ([s] if "+" not in s else s.split("+"))
    out: Dict[str, float] = {}
    for p in parts:
        p = p.strip()
        if not p:
            continue
        m = re.match(r"^(\d+(?:\.\d+)?)\s*\*?\s+(\S.*)$", p) or re.match(r"^(\d+(?:\.\d+)?)\*(\S+)$", p)
        c, sp = (float(m.group(1)), m.group(2).strip()) if m else (1.0, p)
        out[sp] = out.get(sp, 0.0) + c
    return out


def _parse_catalysts(s: str) -> List[frozenset]:
    s = s.strip()
    if not s:
        return []
    alts = []
    for a in re.split(r"[|,]", s):
        mols = [m.strip() for m in re.split(r"[&*]", a) if m.strip()]
        if mols:
            alts.append(frozenset(mols))
    return list(dict.fromkeys(alts))


def _parse_reaction_body(rid: str, body: str) -> List[Reaction]:
    inh = frozenset()
    m = re.search(r"\{([^}]*)\}", body)
    if m:
        inh = frozenset(_split_list(m.group(1)))
        body = body[:m.start()] + body[m.end():]
    cats: List[frozenset] = []
    m = re.search(r"\[([^\]]*)\]", body)
    if m:
        cats = _parse_catalysts(m.group(1))
        body = body[:m.start()] + body[m.end():]
    rev = "<->" in body or "<=>" in body
    lhs, rhs = re.split(r"<->|<=>|->|=>", body, maxsplit=1)
    reac, prod = _parse_side(lhs), _parse_side(rhs)
    out = [Reaction(rid, reac, prod, cats, inh)]
    if rev:
        out.append(Reaction(rid + "_rev", prod, reac, cats, inh))
    return out


def parse_gene_rule(rule: str) -> List[frozenset]:
    """COBRA gene rule -> catalyst alternatives in disjunctive normal form.
    ``'b1 or (b2 and b3)'`` -> ``[{b1}, {b2, b3}]``."""
    rule = (rule or "").strip()
    if not rule:
        return []
    tokens = re.findall(r"\(|\)|\band\b|\bor\b|[^\s()]+", rule, flags=re.I)
    pos = 0

    def parse_or():
        nonlocal pos
        alts = parse_and()
        while pos < len(tokens) and tokens[pos].lower() == "or":
            pos += 1
            alts = alts + parse_and()
        return alts

    def parse_and():
        nonlocal pos
        alts = parse_atom()
        while pos < len(tokens) and tokens[pos].lower() == "and":
            pos += 1
            rhs = parse_atom()
            alts = [a | b for a in alts for b in rhs]
        return alts

    def parse_atom():
        nonlocal pos
        t = tokens[pos]
        pos += 1
        if t == "(":
            a = parse_or()
            pos += 1  # ')'
            return a
        return [frozenset([t])]

    alts = parse_or()
    return list(dict.fromkeys(alts))


def _gpa_to_alternatives(el, ln, attr, label) -> List[frozenset]:
    t = ln(el.tag)
    if t == "geneProductRef":
        g = attr(el, "geneProduct")
        return [frozenset([label.get(g, g)])]
    kids = [_gpa_to_alternatives(c, ln, attr, label) for c in el]
    if t == "or":
        return list(dict.fromkeys(a for k in kids for a in k))
    if t == "and":
        acc = [frozenset()]
        for k in kids:
            acc = [a | b for a in acc for b in k]
        return acc
    return list(dict.fromkeys(a for k in kids for a in k))


# --------------------------------------------------------------------------------------------------
# core algorithms
# --------------------------------------------------------------------------------------------------
def _csr_from_lists(rows, n_rows, n_cols):
    from scipy.sparse import csr_matrix
    indptr = np.zeros(n_rows + 1, dtype=np.int64)
    lens = np.array([len(r) for r in rows], dtype=np.int64) if n_rows else np.zeros(0, np.int64)
    indptr[1:] = np.cumsum(lens)
    idx = np.concatenate([np.asarray(r, dtype=np.int64) for r in rows]) if n_rows and indptr[-1] else np.zeros(0, np.int64)
    return csr_matrix((np.ones(idx.size, dtype=np.int32), idx, indptr), shape=(n_rows, n_cols))


def _closure_vec(net: Network, active: np.ndarray, food_idx=None):
    """Vectorised closure: repeated sparse passes (one per reaction 'layer').  When few reactions are
    active the reactant/product matrices are first restricted to them, so the cost scales with the
    active subnetwork rather than the whole network."""
    inW = np.zeros(len(net.molecules), dtype=bool)
    inW[net._food_idx if food_idx is None else food_idx] = True
    fired = np.zeros(len(net.reactions), dtype=bool)
    idx = np.flatnonzero(active)
    if idx.size == 0:
        return inW, fired
    if idx.size <= 20000 and idx.size < 0.6 * active.size:
        return _closure_queue_sub(net, idx, inW, fired)
    if idx.size < 0.6 * active.size:
        A, BT, nreac = net._A[idx], net._B[idx].T.tocsr(), net._nreac[idx]
    else:
        A, BT, nreac, idx = net._A, net._BT, net._nreac, None
    sub_active = np.ones(A.shape[0], dtype=bool) if idx is not None else active
    sub_fired = np.zeros(A.shape[0], dtype=bool)
    while True:
        cnt = A @ inW.astype(np.int32)
        newfire = sub_active & ~sub_fired & (cnt == nreac)
        if not newfire.any():
            break
        sub_fired |= newfire
        inW |= (BT @ newfire.astype(np.int32)) > 0
    if idx is None:
        fired = sub_fired
    else:
        fired[idx] = sub_fired
    return inW, fired


def _closure_queue_sub(net: Network, idx: np.ndarray, inW: np.ndarray, fired: np.ndarray):
    """Counting/queue closure on the subnetwork ``idx`` (cost ~ its size, not the network's)."""
    As = net._A[idx]
    csc = As.tocsc()
    cptr, crow = csc.indptr.tolist(), csc.indices.tolist()
    Bs = net._B[idx]
    bptr, bcol = Bs.indptr.tolist(), Bs.indices.tolist()
    need = net._nreac[idx].tolist()
    W = inW.copy()
    q = deque(np.flatnonzero(W).tolist())
    sub_fired = [False] * len(need)

    def fire(r):
        sub_fired[r] = True
        for p in bcol[bptr[r]:bptr[r + 1]]:
            if not W[p]:
                W[p] = True
                q.append(p)

    for r, nd in enumerate(need):
        if nd == 0:
            fire(r)
    while q:
        m = q.popleft()
        for r in crow[cptr[m]:cptr[m + 1]]:
            need[r] -= 1
            if need[r] == 0:
                fire(r)
    fired[idx[np.array(sub_fired, dtype=bool)]] = True
    return W, fired


def _closure_idx(net: Network, active: np.ndarray, food_idx=None):
    """Return (inW bool array over molecules, fired bool array over reactions)."""
    nm = len(net.molecules)
    inW = np.zeros(nm, dtype=bool)
    need = np.where(active, net._nreac, -1).astype(np.int64)
    fired = np.zeros(len(net.reactions), dtype=bool)
    q = deque()
    fi = net._food_idx if food_idx is None else food_idx
    inW[fi] = True
    q.extend(fi.tolist())
    for j in np.flatnonzero(active & (net._nreac == 0)):
        fired[j] = True
        for p in net._prod[j]:
            if not inW[p]:
                inW[p] = True
                q.append(int(p))
    consumers, prod = net._consumers, net._prod
    while q:
        m = q.popleft()
        for j in consumers[m]:
            if need[j] > 0:
                need[j] -= 1
                if need[j] == 0:
                    fired[j] = True
                    for p in prod[j]:
                        if not inW[p]:
                            inW[p] = True
                            q.append(int(p))
    return inW, fired


def _catalysed(net: Network, active: np.ndarray, inW: np.ndarray, spontaneous: bool) -> np.ndarray:
    ok = np.zeros(len(net.reactions), dtype=bool)
    if net._alt_rxn.size:
        altok = (net._alt @ inW.astype(np.int32)) == net._alt_size
        ok[net._alt_rxn[altok]] = True
    if spontaneous:
        ok |= ~net._has_cat
    return ok & active


def closure(net: Network, reactions=None, food: Optional[Iterable[str]] = None) -> set:
    """Closure of the food set under the given reactions (ids or mask; default all), ignoring catalysis."""
    active = reactions if isinstance(reactions, np.ndarray) else net.mask(reactions)
    fi = None if food is None else np.array(sorted(net.mol_index[m] for m in food if m in net.mol_index), dtype=np.int64)
    inW, _ = _closure_vec(net, active, fi)
    return {net.molecules[i] for i in np.flatnonzero(inW)}


def _max_raf_mask(net: Network, active: np.ndarray, spontaneous: bool, trace=None):
    active = active.copy()
    rnd = 0
    while True:
        rnd += 1
        inW, fired = _closure_vec(net, active)
        cat = _catalysed(net, active & fired, inW, spontaneous)
        keep = active & fired & cat
        if trace is not None:
            for j in np.flatnonzero(active & ~keep):
                trace[j] = (rnd, "reactant not producible" if not fired[j] else "no catalyst producible")
        if keep.sum() == active.sum():
            return keep, inW
        active = keep


@dataclass
class RAFResult:
    network: Network
    mask: np.ndarray
    closure_mask: np.ndarray
    removed: dict
    spontaneous: bool
    seconds: float

    @property
    def reactions(self) -> List[str]:
        return self.network.ids(self.mask)

    @property
    def closure(self) -> set:
        return {self.network.molecules[i] for i in np.flatnonzero(self.closure_mask)}

    def __len__(self):
        return int(self.mask.sum())

    def __bool__(self):
        return bool(self.mask.any())

    def __contains__(self, rid):
        j = self.network.rxn_index.get(rid)
        return j is not None and bool(self.mask[j])

    def __repr__(self):
        return f"RAFResult({len(self)} of {len(self.network)} reactions, closure {int(self.closure_mask.sum())} molecules)"


def max_raf(net: Network, reactions=None, spontaneous: bool = False) -> RAFResult:
    """Hordijk–Steel maxRAF.  ``reactions`` restricts the search to a subset (ids or mask).
    The result's ``removed`` maps reaction id -> (round, reason) for reactions pruned."""
    t0 = time.perf_counter()
    active = reactions if isinstance(reactions, np.ndarray) else net.mask(reactions)
    trace: dict = {}
    keep, inW = _max_raf_mask(net, active, spontaneous, trace)
    removed = {net.reactions[j].id: v for j, v in trace.items()}
    return RAFResult(net, keep, inW, removed, spontaneous, time.perf_counter() - t0)


def is_raf(net: Network, reactions, spontaneous: bool = False) -> bool:
    """True iff the given reaction subset is itself a RAF (nonempty and equal to its own maxRAF)."""
    m = reactions if isinstance(reactions, np.ndarray) else net.mask(reactions)
    if not m.any():
        return False
    keep, _ = _max_raf_mask(net, m, spontaneous)
    return bool((keep == m).all())


def max_caf(net: Network, reactions=None, spontaneous: bool = False) -> RAFResult:
    """Maximal CAF (constructively autocatalytic F-generated set, Mossel & Steel 2005): reactions are
    added only when their reactants *and* a catalyst are already present.  A CAF can start from food
    alone; every CAF is a RAF but not conversely (the von Kiedrowski pair is a RAF and not a CAF)."""
    t0 = time.perf_counter()
    active = reactions if isinstance(reactions, np.ndarray) else net.mask(reactions)
    inW = np.zeros(len(net.molecules), dtype=bool)
    inW[net._food_idx] = True
    used = np.zeros(len(net.reactions), dtype=bool)
    cand = np.flatnonzero(active)
    changed = True
    while changed:
        changed = False
        for j in cand:
            if used[j] or not all(inW[m] for m in net._reac[j]):
                continue
            alts = net._cat[j]
            ok = spontaneous if not alts else any(all(inW[m] for m in a) for a in alts)
            if ok:
                used[j] = True
                changed = True
                inW[net._prod[j]] = True
    return RAFResult(net, used, inW, {}, spontaneous, time.perf_counter() - t0)


def irr_raf(net: Network, raf=None, seed=None, spontaneous: Optional[bool] = None,
            deadline: Optional[float] = None) -> List[str]:
    """One irreducible RAF inside ``raf`` (a RAFResult, ids or mask; default the maxRAF).
    Hordijk, Steel & Kauffman (2012): try removing reactions in random order; keep a removal whenever
    the maxRAF of what is left is nonempty (here in blocks of halving size, ending with single
    reactions, which is much faster on large maxRAFs and gives the same guarantee).  The result is a
    RAF none of whose proper subsets is a RAF; different seeds give different irrRAFs."""
    if isinstance(raf, RAFResult):
        spontaneous = raf.spontaneous if spontaneous is None else spontaneous
        cur = raf.mask.copy()
    else:
        spontaneous = bool(spontaneous)
        cur = max_raf(net, raf, spontaneous).mask
    if not cur.any():
        return []
    rng = random.Random(seed)
    order = list(np.flatnonzero(cur))
    rng.shuffle(order)
    # Coarse-to-fine removal: try dropping whole blocks first (most of a large maxRAF goes at once),
    # halving the block size down to single reactions.  The final single-reaction pass makes the
    # result irreducible: if maxRAF(S minus r) is empty then so is maxRAF(S' minus r) for every
    # S' within S, so a reaction that could not be removed never becomes removable later.
    block = max(1, len(order) // 2)
    while True:
        alive = [j for j in order if cur[j]]
        for b0 in range(0, len(alive), block):
            chunk = [j for j in alive[b0:b0 + block] if cur[j]]
            if not chunk:
                continue
            if deadline is not None and time.perf_counter() > deadline:
                raise TimeoutError("irr_raf exceeded its deadline")
            trial = cur.copy()
            trial[chunk] = False
            if not trial.any():
                continue
            keep, _ = _max_raf_mask(net, trial, spontaneous)
            if keep.any():
                cur = keep
        if block == 1:
            break
        block = max(1, block // 2)
    return net.ids(cur)


def sample_irr_rafs(net: Network, raf=None, n: int = 10, seed: int = 0, spontaneous: Optional[bool] = None,
                    time_budget: float = 30.0) -> List[List[str]]:
    """Sample up to ``n`` distinct irreducible RAFs (deduplicated), stopping at ``time_budget`` s.
    Cost per sample is roughly (irrRAF size) maxRAF calls on small subnetworks: ~0.1 s for
    the 40-reaction E. coli irrRAF, ~7 s for a 600-reaction irrRAF of a 33k-reaction binary-polymer
    instance, ~75 s for an 1800-reaction irrRAF at 164k reactions."""
    if not isinstance(raf, RAFResult):
        raf = max_raf(net, raf, bool(spontaneous))
    found, seen, t0 = [], set(), time.perf_counter()
    for k in range(n):
        if time.perf_counter() - t0 > time_budget:
            break
        try:
            irr = irr_raf(net, raf, seed=seed + k, spontaneous=spontaneous, deadline=t0 + time_budget)
        except TimeoutError:
            break
        key = frozenset(irr)
        if irr and key not in seen:
            seen.add(key)
            found.append(sorted(irr))
    return sorted(found, key=len)


def essential_reactions(net: Network, raf=None, spontaneous: Optional[bool] = None, time_budget: float = 60.0) -> List[str]:
    """Reactions in every RAF: those whose removal from the maxRAF leaves no RAF at all.
    (Exact: RAFs are closed under union, so r is in every RAF iff maxRAF(R* minus r) is empty.)"""
    if not isinstance(raf, RAFResult):
        raf = max_raf(net, raf, bool(spontaneous))
    spont = raf.spontaneous if spontaneous is None else spontaneous
    out, t0 = [], time.perf_counter()
    for j in np.flatnonzero(raf.mask):
        if time.perf_counter() - t0 > time_budget:
            raise TimeoutError("essential_reactions exceeded time budget")
        trial = raf.mask.copy()
        trial[j] = False
        keep, _ = _max_raf_mask(net, trial, spont)
        if not keep.any():
            out.append(net.reactions[j].id)
    return out


def report(net: Network, spontaneous: bool = False, n_irr: int = 5, seed: int = 0, time_budget: float = 30.0,
           essential: bool = True) -> dict:
    """Full analysis as a JSON-ready dict plus a human-readable ``text`` field."""
    t0 = time.perf_counter()
    raf = max_raf(net, spontaneous=spontaneous)
    caf = max_caf(net, spontaneous=spontaneous)
    cl_all = closure(net)
    irrs = sample_irr_rafs(net, raf, n=n_irr, seed=seed, time_budget=time_budget) if raf else []
    ess = None
    if raf and essential and len(raf) <= 3000:
        try:
            ess = essential_reactions(net, raf, time_budget=time_budget)
        except TimeoutError:
            ess = None
    reasons = {}
    for rid, (rnd, why) in raf.removed.items():
        reasons[why] = reasons.get(why, 0) + 1
    inhibited = []
    if raf:
        clm = raf.closure
        for j in np.flatnonzero(raf.mask):
            r = net.reactions[j]
            if r.inhibitors & clm:
                inhibited.append(r.id)
    rounds = max((v[0] for v in raf.removed.values()), default=0)
    out = {
        "network": net.name, "n_reactions": len(net), "n_molecules": len(net.molecules), "n_food": len(net.food),
        "n_uncatalysed": sum(1 for r in net.reactions if not r.catalysts), "spontaneous_allowed": spontaneous,
        "closure_size_all_reactions": len(cl_all),
        "maxraf_size": len(raf), "maxraf": raf.reactions, "maxraf_closure_size": int(raf.closure_mask.sum()),
        "pruned_by_reason": reasons, "prune_rounds": rounds,
        "maxcaf_size": len(caf), "maxcaf": caf.reactions,
        "irr_rafs_sampled": irrs, "irr_raf_sizes": [len(x) for x in irrs],
        "essential_reactions": ess, "inhibited_in_maxraf": inhibited,
        "seconds": round(time.perf_counter() - t0, 3),
    }
    lines = [f"RAF analysis of {net.name}: {len(net)} reactions, {len(net.molecules)} molecules, {len(net.food)} food"
             + (f", {out['n_uncatalysed']} uncatalysed ({'allowed' if spontaneous else 'excluded'})" if out['n_uncatalysed'] else ""),
             f"  closure of food under all reactions: {len(cl_all)} molecules",
             (f"  maxRAF: {len(raf)} reactions producing a closure of {out['maxraf_closure_size']} molecules"
              if raf else "  maxRAF: EMPTY - no RAF exists"),
             f"  pruned {sum(reasons.values())} reactions in {rounds} rounds: "
             + (", ".join(f"{v} {k}" for k, v in reasons.items()) or "none"),
             f"  maxCAF (can start from food alone): {len(caf)} reactions"]
    if irrs:
        lines.append(f"  irreducible RAFs sampled: {len(irrs)} distinct, sizes {out['irr_raf_sizes']}")
        lines.append(f"  smallest: {', '.join(irrs[0][:20])}{' ...' if len(irrs[0]) > 20 else ''}")
    if ess is not None and raf:
        lines.append(f"  in every RAF (essential): {len(ess)}" + (f": {', '.join(ess[:20])}" if ess else ""))
    if inhibited:
        lines.append(f"  WARNING: {len(inhibited)} maxRAF reactions have a producible inhibitor (inhibition not modelled)")
    lines.append(f"  ({out['seconds']} s)")
    out["text"] = "\n".join(lines)
    return out


def with_enzyme_synthesis(net: Network, precursors: Dict[str, float], machine: str = "ribosome",
                          machine_cost: Optional[Dict[str, float]] = None, self_catalysed: bool = True) -> Network:
    """Close a metabolic network's catalysis loop: every catalyst that no reaction produces (enzymes /
    gene products) gets a lumped synthesis reaction ``SYN_<cat>: precursors -> cat [machine]``, and the
    machine gets ``SYN_<machine>: machine_cost -> machine [machine]`` (self-catalysed, like a ribosome
    making ribosomal proteins).  This is the Sousa et al. (2015)-style question "is metabolism plus its
    own catalysts a RAF?" with a deliberately coarse protein-synthesis lump; the stoichiometry of the
    lump is a modelling choice, not data."""
    produced = {m for r in net.reactions for m in r.products}
    cats = sorted({m for r in net.reactions for a in r.catalysts for m in a} - produced - {machine})
    extra = [Reaction(f"SYN_{c}", dict(precursors), {c: 1.0}, [frozenset([machine])]) for c in cats]
    extra.append(Reaction(f"SYN_{machine}", dict(machine_cost or precursors), {machine: 1.0},
                          [frozenset([machine])] if self_catalysed else []))
    return Network(list(net.reactions) + extra, net.food, net.name + "+synthesis")


# --------------------------------------------------------------------------------------------------
# binary polymer model (Kauffman; Hordijk & Steel 2004)
# --------------------------------------------------------------------------------------------------
def binary_polymer_model(n: int = 8, f: float = 1.0, t: int = 2, seed=None, cleavage: bool = True,
                         food_catalysts: bool = True) -> Network:
    """Random instance of Kauffman's binary polymer model as used by Hordijk & Steel (2004).

    Molecules are bit strings of length 1..n (|X| = 2^(n+1) - 2); food is every string of length <= t.
    Reactions are all ligation/cleavage pairs x + y <-> xy with |xy| <= n; there are
    |R| = (n - 2) 2^(n+1) + 4 such pairs, each counted as ONE bidirectional reaction (the convention of
    Hordijk & Steel; a catalyst of a pair catalyses both directions).  Each (molecule, pair) catalysis
    event occurs independently with probability p = f / |R|, so ``f`` is the expected number of
    reactions catalysed per molecule (the "level of catalysis").  With ``cleavage=False`` only the
    ligation direction exists.  Internally each pair becomes reactions ``L<i>`` and ``C<i>``."""
    rng = np.random.default_rng(seed)
    mols = [format(v, f"0{L}b") for L in range(1, n + 1) for v in range(2 ** L)]
    pairs = []
    for L in range(2, n + 1):
        for v in range(2 ** L):
            s = format(v, f"0{L}b")
            for k in range(1, L):
                pairs.append((s[:k], s[k:], s))
    nr = len(pairs)
    p = f / nr
    cat_mols = mols if food_catalysts else [m for m in mols if len(m) > t]
    counts = rng.binomial(nr, min(p, 1.0), size=len(cat_mols))
    cats: List[List[str]] = [[] for _ in range(nr)]
    for m, c in zip(cat_mols, counts):
        if c:
            for j in rng.choice(nr, size=c, replace=False):
                cats[j].append(m)
    rxns = []
    for i, (x, y, xy) in enumerate(pairs):
        reac = {x: 1.0, y: 1.0} if x != y else {x: 2.0}
        alts = [frozenset([c]) for c in cats[i]]
        rxns.append(Reaction(f"L{i}", reac, {xy: 1.0}, alts))
        if cleavage:
            rxns.append(Reaction(f"C{i}", {xy: 1.0}, dict(reac), list(alts)))
    food = [m for m in mols if len(m) <= t]
    return Network(rxns, food, f"binary_polymer_n{n}_f{f:g}")


_BPM_CACHE: dict = {}


def _bpm_template(n: int, t: int) -> Network:
    """Uncatalysed binary-polymer network (cached): reactions L<i>/C<i> for every ligation pair."""
    key = (n, t)
    if key not in _BPM_CACHE:
        _BPM_CACHE.clear()
        _BPM_CACHE[key] = binary_polymer_model(n, 0.0, t, seed=0)
    return _BPM_CACHE[key]


def _bpm_fast_instance(n: int, f: float, t: int, rng) -> Network:
    """Same random catalysis distribution as ``binary_polymer_model`` (each (molecule, pair) event with
    probability f/|R|; a pair's catalyst acts on both directions) but reusing the cached index, so a
    sample costs only the catalyst draw.  Returns a shallow copy whose catalyst table is replaced;
    ``reactions[*].catalysts`` of the copy are NOT updated (use it only for max_raf / max_caf)."""
    import copy
    base = _bpm_template(n, t)
    npairs = len(base) // 2
    nm = len(base.molecules)
    k = rng.binomial(nm * npairs, min(f / npairs, 1.0))
    mols = rng.integers(0, nm, size=k)
    pairs = rng.integers(0, npairs, size=k)
    from scipy.sparse import csr_matrix
    inst = copy.copy(base)
    inst._alt_rxn = np.concatenate([2 * pairs, 2 * pairs + 1])
    mm = np.concatenate([mols, mols])
    inst._alt = csr_matrix((np.ones(mm.size, np.int32), mm, np.arange(mm.size + 1)), shape=(mm.size, nm))
    inst._alt_size = np.ones(mm.size, dtype=np.int64)
    inst._has_cat = np.zeros(len(base), dtype=bool)
    inst._has_cat[inst._alt_rxn] = True
    inst._cat = None   # python-level table not built (max_raf only)
    return inst


def raf_probability(fs: Sequence[float], n: int = 7, samples: int = 30, t: int = 2, seed: int = 0) -> np.ndarray:
    """Fraction of random binary-polymer instances (Hordijk & Steel convention, see
    ``binary_polymer_model``) that contain a RAF, for each catalysis level f."""
    out = []
    for i, f in enumerate(fs):
        rng = np.random.default_rng(seed + 1000 * i)
        hits = 0
        for _ in range(samples):
            keep, _ = _max_raf_mask(_bpm_fast_instance(n, f, t, rng), np.ones(len(_bpm_template(n, t)), bool), False)
            hits += bool(keep.any())
        out.append(hits / samples)
    return np.array(out)

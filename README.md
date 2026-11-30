# originskit

`originskit` is a Python toolkit for the computable models in the SFI *Origins of Life* course (Complexity Explorer, Parts A and B). It is a companion to `chaoskit`, and it reuses `chaoskit` for Lorenz and Lyapunov work.

The models are meant for real inputs, not only textbook demos:

- **RAF analysis** reads SBML, COBRA JSON, CSV or plain-text reaction networks, scales to more than 10⁵ reactions, and samples irreducible autocatalytic cores.
- **Quasispecies** solve on any fitness landscape, either over the full sequence space or reduced to Hamming classes.
- **Energetics** take real temperatures, concentrations, pH and ionic strength.

```
pip install -r requirements.txt        # numpy, scipy, matplotlib (+ pytest)
python -m pytest -q                    # 57 tests, ~20 s
python -m originskit demo              # 4 PNGs -> /workspace/work/ool/demo/ (~100 s; --quick ~25 s)
python -m originskit raf network.xml --food A,B --json report.json
```

Install as a package with `pip install -e .`, or put the repository root on `PYTHONPATH`. `chaoskit` is optional. If it is not installed, `patterns.import_chaoskit()` picks up a sibling checkout (`../chaoskit` or `/workspace/chaoskit`), and otherwise falls back to built-in Lorenz and RK4.

## Modules

| Module | What it covers | Main functions |
|---|---|---|
| `raf` | **Autocatalytic sets** (lecture 46, Hordijk–Steel) | `Network.load / from_sbml / from_cobra_json / from_csv / from_text`, `max_raf`, `max_caf`, `is_raf`, `irr_raf`, `sample_irr_rafs`, `essential_reactions`, `report`, `with_enzyme_synthesis`, `binary_polymer_model`, `raf_probability` |
| `quasispecies` | **Eigen quasispecies and error thresholds** (lectures 16–18) | `Landscape` (vector / callable / dict / Hamming-class / single-peak / rugged), `steady_state` (full space matrix-free, or exact class lumping), `error_threshold` (numerical, any landscape), `simulate_replicator_mutator`; closed forms `single_peak_*`, `two_type_*`, `chain_dominant`, `eigen_Lmax` |
| `replicator` | **Selection dynamics** (lectures 50, 57, 66–68) | `replicator_step` (= `bayes_update`), `entropy_trajectory`, `replicator_ode`, `rps_matrix`, `fisher_rate`, `price_equation`, `moran_fixation`, `kimura_fixation`, `moran_simulate_fixation`, `coalescent_pmf`, `keep_gene`, `genome_after_supply` |
| `patterns` | **Pattern formation and oscillators** (lectures 12, 29–30, 47, 63) | `gray_scott` (batched, periodic), `gs_sweep`, `classify_pattern`, `gs_uniform_states`, `gs_turing`, `gs_dispersion`; Brusselator (`brusselator_simulate`, `brusselator_hopf_b`, `limit_cycle_stats`); `formose_simulate`; `lorenz`, `lorenz_fixed_points`, `lorenz_hopf_rho`, `lyapunov_max` (chaoskit RK4) |
| `energetics` | **Thermodynamics, kinetics and bioenergetics** (lectures 33–39, 55, 70–71, 75, 77) | `gibbs`, `equilibrium_constant`, `vant_hoff_K`, `reaction_quotient`, `delta_g`, `ln_activity_coefficient`, `ph_adjusted_dG0`, `transformed_dG0`, `eyring_rate`, `arrhenius`, `dG_from_potential`, `nernst`, `proton_motive_force` / `_free_energy`, `atp_hydrolysis_dG`, `min_protons_per_atp`, `discrimination`, `proofreading`, `landauer_min_energy_J`, `ribosome_landauer_ratio`, `water_gas_shift_dG`, `methanogenesis_dG`, `kleiber`, `damuth_density`, `diffusion_uptake`, `mte_temperature_factor` |
| `astro` | **Astrobiology numbers** (lectures 21, 60–61, 74–75) | `decay_age`, `daughter_ratio`, `ar_ar_age`, `hz_edges`, `t_eq`, `t_effective`, `gough_luminosity`, `transit_depth`, `reflected_contrast`, `transmission_signal`, `bulk_density` |
| `seqtools` | **Sequences and computation** (lectures 13, 45, 54, 56, 69) | `jc69_distance`, `selex_rounds`, `translate`, `eca_counts` (rule 150), `life_step`, `genetic_algorithm` |

**Energetics units.**
- Energies are in kJ/mol (functions ending in `_J` return J per event).
- Entropies are in J/(mol·K), temperatures in K and potentials in V.
- Solutes are in mol/L (activity relative to 1 M) and gases in bar (keys ending `(g)`).
- Activity coefficients use extended Debye–Hückel with Alberty's α(T) and B = 1.6, valid up to I ≈ 0.25 M.

## RAF analysis on real networks

```python
from originskit.raf import Network, max_raf, max_caf, report, with_enzyme_synthesis
net = Network.load("model.xml")                  # SBML L2/L3: modifiers and/or fbc gene associations = catalysts
net = Network.load("model.json")                 # COBRA / BiGG JSON (gene_reaction_rule)
net = Network.from_text("""food: A, B
r1: A + A -> AA [BB]
r2: 2 B -> BB [AA, A & C]      # alternatives, '&' = joint catalysis
r3: X <-> Y [E] {I}            # reversible; {inhibitors} are reported
""")
print(report(net.with_food({"A", "B"}))["text"])
```

**Input formats.**
- **Plain text:** a `food:` line, then one reaction per line as `id: reactants -> products [catalysts] {inhibitors}`. Stoichiometric coefficients are allowed.
- **CSV/TSV:** columns `id, reactants, products, catalysts[, inhibitors, reversible]`. A row with id `food` lists the food set.
- **SBML:** read with ElementTree, no libsbml needed.
  - Species with `boundaryCondition="true"` become food. `--compartment-food e` adds a whole compartment.
  - Reversible reactions, or ones with a negative fbc lower bound, are split into forward and `_rev` directions.
  - Exchange pseudo-reactions are skipped.
  - `catalysts=auto|modifiers|genes|both` chooses the catalyst source.
- **COBRA JSON:** reactions come from `metabolites` stoichiometry and catalysts from `gene_reaction_rule`.

**What the report contains:**
- the maxRAF and its closure
- pruning reasons and the number of rounds
- the maxCAF (what can start from food alone)
- a sample of irreducible RAFs
- the reactions present in every RAF
- maxRAF reactions whose inhibitor can be produced

**CLI:** `python -m originskit raf NETWORK`. Options:
- `--food A,B` or `--food-file`
- `--genes-as-food` (treat enzymes as given)
- `--spontaneous` (let uncatalysed transport steps count)
- `--irr N` (number of irreducible RAFs to sample)
- `--list` (print every maxRAF reaction)
- `--json OUT`

The exit code is 1 when no RAF exists.

**Speed.** Closure is vectorised with sparse passes on large active sets and uses a queue on small subnetworks.

| Network | maxRAF time |
|---|---|
| E. coli core | <1 ms |
| Binary-polymer model, 32,776 reactions (n = 10) | ~0.03 s |
| Binary-polymer model, 163,848 reactions (n = 12) | ~0.3 s |

Sampling irreducible RAFs costs about one maxRAF call per reaction of the irrRAF. That comes to ~0.1 s for E. coli, ~7 s for a 600-reaction irrRAF and ~75 s for an 1,800-reaction one. `time_budget` caps it.

### Real-data result: E. coli core metabolism

The test data is BiGG `e_coli_core` (Orth, Fleming & Palsson 2010), with annotations stripped. It sits at `tests/data/e_coli_core.json`, with an SBML L3/fbc conversion at `tests/data/e_coli_core.xml`. After splitting reversible reactions there are 115 reactions, 72 metabolites and 137 genes, and the JSON and SBML parsers give identical networks (tested).

**With enzymes treated as available**, using a glucose + NH₄⁺ + Pi + O₂ + H₂O + H⁺ + CO₂ medium:
- The closure reaches only **13 of 72 metabolites**. The PTS glucose importer needs PEP, and nothing makes ATP or NAD from scratch.
- Adding six cofactors (ATP, ADP, NAD, NADP, CoA, ubiquinone) is still not enough.
- Adding one **PEP seed** as well opens **68 of 72 metabolites**, and the biomass reaction joins a 111-reaction maxRAF. This echoes Sousa et al. (2015): metabolism needs a small cofactor/seed set.

**With enzymes made inside the network.** `with_enzyme_synthesis` adds a lumped `precursors -> enzyme [ribosome]` reaction for each gene product, plus a ribosome that catalyses its own synthesis. Results:
- The network becomes a **249-reaction RAF that is not a CAF**: maxCAF = ∅, because nothing starts without a ribosome.
- Irreducible RAFs are **~42 reactions**: glycolysis, PPC, the oxidative TCA arm to 2-oxoglutarate, glutamate/glutamine synthesis and the pentose-phosphate steps to R5P, plus the enzymes for those.
- **Reactions in every RAF:** PPC, CS, ACONTa/b, ICDHyr, GLUDy, GLNS, NH4t, and synthesis of the ribosome, gltA, icd, gdhA and ppc.

The synthesis lump is a modelling choice, not data.

## Validation (key values; every expected value was recomputed independently)

| Model | Course / notes value | Computed | Test tolerance |
|---|---|---|---|
| Single-peak x0* (f0=10, L=100, μ=0.01) | 0.295591 | 0.2955915 | 1e-6 |
| Error threshold, exact / ln f0/L | 0.022763 / 0.023026 | 0.0227628 / 0.0230259 | 1e-6 |
| Error threshold, numerical (no back-mutation, master criterion) | 0.022763 | 0.0227627 | 0.1 % |
| Error threshold, numerical (with back-mutation, L=100 / 300 / 1000) | → 0.022763 | 0.022353 / within 1 % / 0.002296 vs 0.002300 | 2 % / 1 % |
| Two-type W·M dominant λ (μ = .01/.08/.2) | 1.089 / 1.012 / 0.95 | 1.089 / 1.012 / 0.95 | 1e-9 |
| Two-type eigvec / μc | (0.9360, 0.0640); 0.136364 | 0.93603; 0.1363636 | 1e-4 / 1e-6 |
| Back-mutation μ/100 at μ=0.1364 | 0.9633 (no crossing) | 0.96329 | 1e-4 |
| L=10 chain, ν=0.01, s=0.3: λ, p0 | 1.17485, 0.645 | 1.174850, 0.6450 | 1e-5 / 6e-4 |
| Chain s = 0.2 / 0.08 / 0.8 | λ 1.0868 p0 .479 / λ 1.00046 mode 5 (.240) / p0 .863 | same | 1e-3 |
| Replicator = Bayes | (.8,.2) → (.941,.059) | 0.941176, 0.058824 | 1e-6 |
| Entropy decline N=4, f=(2,1,1,1), t=3 | 8/11 | 0.727273 | exact |
| RPS invariant x1x2x3 from (.5,.3,.2) | 0.03 | 0.03 ± 5e-13 | 1e-8 |
| Price equation | 2/3; 7/6 | 0.6667; 1.1667 (direct check agrees) | exact |
| Moran fixation r=1.1, N=100 / neutral | 0.0909 / 0.01 | 0.090916 / 0.01 | 1e-4 |
| Gray–Scott uniform state F=.04, k=.06 | (0.5, 0.2) double root | (0.5, 0.2), saddle-node k = √F/2 − F | 1e-12 |
| Gray–Scott regimes | coral / spots / holes / outside | stripes / spots / holes / trivial | exact labels |
| Brusselator a=1 | stable b=1.5, cycle b=3, Hopf b=2 | → (1,1.5); cycle period 7.16; period 2π at onset | |
| Formose X(10/13/15/20/30) | 0.0211 / 0.235 / 0.434 / 0.4995 / 0.5 | 0.02110 / 0.23472 / 0.43367 / 0.49949 / 0.5 | 6e-4 |
| Lorenz C±, ρ_H, λ1 | (±8.485, ±8.485, 27), 24.737, 0.906 | same; λ1 = 0.916 (Benettin, chaoskit RK4) | 5 % |
| ΔG = ΔH − TΔS, K, T* | −4.04 kJ, 5.11, 500 K | −4.040, 5.107, 500 | 0.005 |
| Eyring 100 kJ/mol | 1.88e-5 s⁻¹, τ ≈ 14.8 h | 1.8794e-5, 14.78 h | 0.2 % |
| −nFΔE: n=2, 0.414 V / methanogenesis n=8, 0.181 V | −79.9 / −139.7 | −79.89 / −139.71 | 0.05 |
| Δμ from ΔpH 4 (298 K) | 22.8 kJ/mol | 22.83 | 0.05 |
| ATP ΔG (5/1/1 mM, 310 K); H⁺/ATP at 180 mV | −52.5; ≥ 2.88 | −52.46; 2.879 | 0.05 / 0.01 |
| WGS, CO = CO₂, p_H₂ = 3.1e-4 bar | −40.1 kJ/mol | −40.09 | 0.05 |
| Discrimination 2.5 kcal/mol (298 / 310 K) | 68 / 57.8 | 68.00 / 57.76 | 0.05 |
| Proofreading squared (298 / 310 K) | 4626 / 3337 | **4624.1 / 3336.0** | 1 |
| Landauer k_BT ln 20 (300 K); ribosome ratio | 1.24e-20 J; "~20×" (≈27) | 1.2408e-20; 25.9 | 0.1 % |
| JC69 p = 0.3 | 0.3831 | 0.38312 | 1e-4 |
| ²⁰⁶Pb/²³⁸U at 3.9 Ga; ⁴⁰K half-life | 0.8312; 1.25 Gyr | 0.83123; 1.2505 | 1e-4 |
| Habitable zone L = 0.25 L☉ | 0.495–0.835 AU | 0.4950–0.8350 | 5e-4 |
| T_eq Earth; faint Sun 0.7 S | 254.6 K; 232.9 K | 254.59; 232.86 | 0.05 |
| Transit depth Earth/Sun | 8.39e-5 | 8.386e-5 | 0.1 % |
| Kleiber 16× mass; 10⁴× mass | 8×; 1000× | 8; 1000 | exact |
| Diffusion uptake (D=1e-9, 1 mM, 1 µm) | 1.257e-14 mol/s | 1.2566e-14 | 0.1 % |
| SELEX f3, f4; rounds to 50 % | 0.0123, 0.862; 4 | 0.012346, 0.86207; 4 | 1e-4 |
| Rule 150 live counts t=0..5 | 1, 3, 3, 5, 3, 9 | 1, 3, 3, 5, 3, 9 | exact |
| von Kiedrowski pair | RAF | RAF, not a CAF | exact |
| RAF probability vs catalysis (binary polymer) | sharp rise at 1–2 per molecule | 50 % point f ≈ 1.25–1.35 for n = 8, 10, 12 | stochastic, loose |

## Discrepancies

1. **Kinetic proofreading squared.** The notes give 4626 (298 K) and 3337 (310 K). The exact values are 68.0006² = **4624.1** and 57.758² = **3336.0**, so the notes' numbers carry a rounding error. Tests pin the exact values.
2. **Ribosome versus Landauer ratio.** The notes say "≈27× with 4 ATP-eq at 20 kT", and the lecture says "~20×".
   - With |ΔG_ATP| = 50 kJ/mol at 310.15 K, each bond is 19.4 k_BT, so the ratio is 4 × 19.4 / ln 20 = **25.9**.
   - With exactly 80 k_BT it is 26.7.
   - The test pins 25.9 and checks it lies inside the course's 20–27 range.
3. **μ = 0.08 eigenvalue.** It was spoken as "1.01". The exact value is 1.012 (the notes already flag this). Tests use 1.012.
4. **Numerical versus two-class error threshold.** With back-mutation, the localisation transition at L = 100 sits at μ = 0.02235, which is 1.8 % below the two-class 0.022763.
   - This is a finite-size effect, not an error: L = 300 is within 1 % and L = 1000 gives 0.002296 against 0.002300.
   - The test asserts this convergence rather than equality.
5. **RAF threshold depends on the counting convention.** The course's "1–2 reactions per molecule" holds under Hordijk & Steel's convention: |R| = (n−2)2ⁿ⁺¹+4 ligation/cleavage pairs, each one bidirectional reaction, and a catalyst catalyses both directions. That is the default in `binary_polymer_model`.
   - My first version counted ligation and cleavage as separate, independently catalysed reactions. That pushed the 50 % point to f ≈ 2.5–2.7 and drifted with n.
   - With the standard convention, the 50 % point is f ≈ 1.25–1.35 for n = 8–12, and the transition sharpens with n.
6. **Speaker roundings** (informational, not test changes):
   - "~60" discrimination is 55.2 with the speaker's constants (4000 J/kcal, R = 8.31, T = 300). The exact value is 68.0 at 298 K.
   - "~3600" is 60².

## Limits (honest)

**RAF**
- Stoichiometry and kinetics are ignored. A RAF means the network *can* self-sustain, not that it will at realistic concentrations or under dilution.
- Inhibition is reported, not solved. Finding the maximal uninhibited RAF is NP-hard.
- Irreducible RAFs are sampled, not enumerated. Their number can be exponential.
- `essential_reactions` is exact, but it needs |maxRAF| calls. `report` skips it above 3,000 reactions or when it exceeds its time budget.
- The SBML reader ignores `listOfRules`, events and kinetic laws. It treats every modifier as a catalyst unless you pass `modifier_sbo="catalyst"`.

**Quasispecies**
- Hamming-class reduction is exact only when fitness depends on distance from a single master.
- The full-space solver enumerates kᴸ states (practical to ~2²²). A callable landscape on a larger space must be expressible by class.
- The "error threshold" for a smooth landscape (e.g. multiplicative) is a crossover, not a phase transition. Inspect `error_threshold(...)["localization"]`.

**Gray–Scott**
- The integrator is explicit Euler on Pearson's grid (dt = 1, h = 2.5/256). It refuses unstable step sizes.
- `classify_pattern` is a heuristic, documented in its docstring:
  - It works by thresholding plus component shape, giving the labels spots / holes / stripes / single / uniform / trivial.
  - It flags still-changing fields with `*` ("moving"). That covers replicating spots, moving fronts and chaos alike.
  - It does not reproduce Pearson's full α–μ taxonomy.
  - Small windows (64–96 cells) can miss large-scale regimes. Pearson's α/β waves at F ≈ 0.014 decay to trivial in 64² windows.
- Sweeps run in float32 for speed.

**Energetics**
- ΔH and ΔS are taken as constant with T.
- Debye–Hückel stops being reliable above I ≈ 0.25 M.
- `water_gas_shift_dG` uses ΔG° at 298.15 K with no temperature correction.

**Astro**
- Habitable-zone scaling keeps the Sun's S_eff thresholds and ignores spectral type.

**Not implemented:** the ribosome-capacity cell-size model (lecture 14 gives no parameters), the crust growth ODE, Landau/Ising illustrations, Felsenstein pruning, the cross-feeding chemostat, and uninhibited-RAF search.

## Demo

`python -m originskit demo [--out DIR] [--quick]` writes:
- `error_catastrophe.png`: master frequency against μ, showing the closed form, the exact class model with back-mutation, and the threshold.
- `gray_scott.png`: Pearson's coral (F = 0.0545, k = 0.062) and spots (F = 0.0367, k = 0.0649) on a 256² grid after 25,000 steps, each with its automatic label.
- `raf_probability.png`: RAF probability against catalysis level for n = 6, 8, 10, 12, with 30 instances per point.
- `gray_scott_regimes.png`: the classified (F, k) regime map with the saddle-node curve.

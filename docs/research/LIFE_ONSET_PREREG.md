# Study OL: is the origin of life a one-nat onset? — pre-registration

Written and committed **before any model in this study was run** (2026-12-14, 3:30 PM ET). No code for this study existed when the rules below were fixed. Results go in [LIFE_ONSET.md](LIFE_ONSET.md); nothing in this file is edited after the run. Any later change is added as a dated amendment at the end, marked as written before or after which result.

## Question

When does chemistry become biology? The emergence theory (*When is something emergent?*, DOI 10.5281/zenodo.24982327) calls a level emergent when its macro carries at least one nat of collective information over its shuffled parts, C = KL(P^φ ‖ P_⊥^φ) ≥ 1 nat, and places a phase onset where twin states at ±ε are told apart by one nat. This study applies both tests, unchanged, to the two standard routes from chemistry to life: **collectively autocatalytic sets** (Kauffman; Hordijk–Steel RAF sets) and **template replication with an error threshold** (Eigen's quasispecies). It also measures the **time count** N_T = e^{I(t; φ_t)} of each system (number of instants the macro tells apart).

## Model A: binary polymer chemistry with random catalysis (Kauffman / Hordijk–Steel)

- Molecules: all binary strings of length 1..n. Food set F: all strings of length ≤ 2 (6 molecules), always present.
- Reactions: for every molecule z of length ≥ 2 and every split z = xy, one ligation x + y → z and one cleavage z → x + y (two reactions).
- Catalysis: every molecule catalyses every reaction independently with probability p = f/|R|; f = expected number of reactions catalysed per molecule (the catalysis level).
- RAF: the maximal RAF by the Hordijk–Steel reduction algorithm (closure of F under the current reactions; drop reactions with a reactant outside the closure or no catalyst inside it; repeat).
- **Dynamics (fixed now).** Discrete-time stochastic presence chemistry. State x_i ∈ {0,1} per non-food molecule. At each step a reaction whose reactants are all present fires with probability a = 0.5 if at least one of its catalysts is present, and with probability s = 0.002 otherwise (spontaneous). Every product of a fired reaction is present at the next step. A present molecule that is not produced in a step is lost with probability δ = 0.2 (outflow and decay). Start: food only. Burn-in 500 steps, then 4,000 steps recorded.
- **Macro and parts.** Parts = the non-food molecules (present/absent). Macro φ = number of non-food molecules present.
- **C (collective information).** Plug-in KL of the recorded law of φ against the exact law of φ under independent parts with the recorded marginals (Poisson-binomial = the infinite-shuffle null), minus the null floor (the same estimator on 10 surrogates in which each molecule's series is circularly shifted by an independent random lag; floor = their mean).
- **Grid (fixed now).** n ∈ {6, 7, 8}; f ∈ {0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0}; 12 random networks per (n, f) (seeded 0..11). If the run time exceeds 90 minutes on 4 cores, the number of networks is cut (never the grid) and this is recorded as an amendment.
- **Time count.** From the food-only start, 200 independent runs of the same network for τ = 100 steps; N_T = e^{I(t; φ_t)} with t uniform over {1..τ} (plug-in, minus the floor from the same estimator with t labels permuted across runs).

### Predictions (pass/fail)

- **A1 (known check).** The catalysis level at which half of the networks contain a non-empty RAF, f_RAF(n), lies in [1, 2] for n = 8, 9, 10 (Hordijk & Steel report f ≈ 1.2 at n = 10). This checks the code, not the theory. Computed from 100 networks per (n, f) on a finer f grid (0.5 to 3 in steps of 0.1).
- **A2 (life is emergent).** Over the dynamic grid at n = 8, networks whose maximal RAF is non-empty have C ≥ 1 nat in a majority, and networks without a RAF have C < 1 nat in a majority.
- **A3 (onset = RAF onset).** For each n, the catalysis level f_C(n) at which the median C over networks first reaches 1 nat (linear interpolation in f) lies within a factor 1.5 of f_RAF(n) (A1 method, same n). Pass if it holds for all three n.
- **A4 (onset size).** At the largest f of the dynamic grid where some networks have no RAF, the fraction of networks with C ≥ 1 nat does not fall as n grows from 6 to 8 (bigger chemistries are at least as likely to become emergent). Pass if fraction(n=8) ≥ fraction(n=6).
- **A5 (living chemistry counts more instants).** Matched at the same (n, f), networks with a RAF have a larger N_T than networks without one, in a majority of the (n, f) cells that contain both kinds (median per kind per cell).

## Model B: template replication with an error threshold (Eigen quasispecies)

- Binary sequences of length L; single-peak fitness: master 0…0 has fitness σ, every other sequence 1; per-site copy error u, independent. Infinite population, discrete generations: x' ∝ Q W x. Because of the symmetry, the stationary law of the Hamming distance d to the master is exact on the (L+1) error classes.
- **Parts and macro.** Parts = the L sites of a randomly drawn individual (0 = master letter). Macro φ = d. By symmetry every site has the same marginal p̄ = E[d]/L, so the shuffle law is exactly Binomial(L, p̄) and C(L, u, σ) = KL(P(d) ‖ Bin(L, p̄)) is exact (no sampling).
- Control: ε = 1 − uL/ln σ (ε > 0 = ordered, replication keeps the master; ε < 0 = past the error threshold u_c ≈ ln σ / L).
- Grid: σ ∈ {2, 10, 100}; L ∈ {16, 32, 64, 128, 256, 512, 1024, 2048}; ε from −0.5 to 0.9.

### Predictions (pass/fail)

- **B1 (life is emergent, chemistry is not).** For each σ at L = 1024: C < 0.01 nat for every ε ≤ −0.1, and max over ε > 0 of C ≥ 1 nat.
- **B2 (first-order onset).** The error threshold is a jump in d/L (from ~0 to 1/2), so the onset theorem's first-order clause predicts the twin one-nat size L*(ε) (smallest L with KL(P_{+ε} ‖ P_{−ε}) ≥ 1 nat, twin rates u_± = (ln σ/L)(1 ∓ ε)) scales as ε^{−1}, not ε^{−2}. Pass if the fitted exponent of L* against ε over ε ∈ [0.02, 0.3] lies in [0.8, 1.2] for every σ.
- **B3 (time count).** From an all-master start, the time count of a single individual's d over T = 200 generations, N_T = e^{I(t; d_t)} with t uniform, is smaller below the threshold (ε = +0.5) than past it (ε = −0.5), for every σ at L = 256. (A replicator that keeps its sequence tells fewer instants apart than one that melts.)

## Link to the DEAD model (exploratory, no pass/fail)

The RAF is decentralised: no molecule controls it. For networks with a RAF at n = 8, compare (i) knockout robustness (fraction of single non-food molecules whose permanent removal leaves a non-empty RAF) with (ii) the same RAF made centralised by moving all its catalysis onto one hub molecule, and report C for both.

## Overall verdict

The origin-of-life claim "chemistry becomes biology at one nat" is **supported** if A2, A3 and B1 pass; **partly supported** if exactly one or two of them pass; **not supported** if none passes. A1 is a code check (if it fails, model A results are reported but flagged). A4, A5, B2, B3 are reported with their own pass/fail.

Labels in the results: Pre-registered (pass/fail), Exploratory, Known (prior literature), Unexpected.

Prior work to credit: Kauffman 1971/1986 (autocatalytic sets); Hordijk & Steel 2004 and later (RAF sets, f ≈ 1–2); Mossel & Steel 2005; Eigen 1971, Eigen & Schuster 1979 (quasispecies, hypercycles, error threshold); Jain & Krishna 1998 (ACS emergence); Adami 2015 (information-theoretic origin of life, entropy deficit); England 2013 (dissipation-driven adaptation); Marshall et al. 2021 and Sharma et al. 2023 (assembly theory).

## Amendment E (2026-12-14, 3:40 PM ET): written after the first full run, before any of the runs below

The first run (all numbers kept in the results) gave: A1 fail (f_RAF 2.1–2.6), A2 fail (no network reached 1 nat at n = 8), A3 no crossing, A4 pass only as a tie at zero, A5 pass (15/16 cells, but every N_T within 2 % of 1), B1 pass, B2 fail (exponents 0.39, 0.63, 0.74), B3 pass. The verdict of the pre-registered rules stands as written: **partly supported**. Three things in that run point to extra runs; they are exploratory and cannot change the verdict above.

1. **E1 catalysis convention (code check).** A1 counted each ligation and each cleavage as its own reaction with its own catalysts. Hordijk & Steel count one reversible reaction per split, catalysed in both directions by the same molecules. Repeat A1 with that convention (|R| = number of splits, f = p|R|). Expected: f_RAF ∈ [1, 2] for n = 8, 9, 10.
2. **E2 slower outflow.** In the pre-registered chemistry the RAF networks at n = 7 and 8 never ignite (mean < 1 molecule present at f = 4, although their maximal RAF holds hundreds of reactions). Repeat the whole dynamic grid with δ = 0.05 and with δ = 0.02 (all else fixed, same seeds) and evaluate A2–A5 with the same rules.
3. **E3 asymptotic B2.** At ε ≥ 0.1 the twin onset L* sits at 8–18 sites, where u < 1/3 bounds the search and L is too small for a scaling law. Refit the exponent over ε ∈ {0.003, 0.005, 0.007, 0.01, 0.015, 0.02, 0.03}; same band [0.8, 1.2].
4. **E4 grade at the threshold.** Report C at ε = 0 against L for each σ (extensive, i.e. growing like L, or bounded).

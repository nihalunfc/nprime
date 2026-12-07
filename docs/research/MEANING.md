# Phase 7M: meanings for mathematics with no known use

`nprime meaning --out DIR` (modules `nprime/meaning.py` + `nprime/meaning_figs.py`,
about 6 minutes on 4 cores; `--quick` about 20 s) writes `M_meaning.json` and figures
`m01`–`m09`. Numbers in this note: `docs/results/P7M_meaning.json`. All 11 built-in
checks pass (j(q) coefficients, p(100), mock theta f, freeness of the rotations,
quadratic reciprocity, composition law of the octonions, the first eight irregular
primes, Goodstein(3), tau(1..7) and Deligne's bound).

nihal's request (2026-12-07): take as many "unknown" or no-known-use mathematical
results as possible and give them meaning through emergence, networks, emergent
phenomena, time and entropy. Failed tests count as results. Geometric objects
(polytopes, tilings, packings, exotic manifolds) are studied in a sibling thread.

## Method

Each structure gets one concrete, falsifiable reading in one of the project's lenses:

* **Emergence onset**: at what size does a limit law (thermodynamics, a
  distribution) start to hold within eps? The same "onset" question as
  `/n-prime/emergence/` (N\* ~ eps^-(2beta+gamma)).
* **Networks**: build a graph or averaging operator from the structure and measure
  its spectral gap against the Ramanujan bound and against a random network of the
  same size and degree.
* **Entropy and time**: what entropy does the structure produce, and what clock does
  that entropy keep? Same lens as the entropic-time model (S = k n ln x).

Every result is compared with a null model (random rotations, random sign matrices,
independent samples, random regular graphs, free bosons). Labels: **Proven** (a
theorem), **Established** (known in the literature, re-measured here), **Empirical**
(measured here, no proof), **Speculative** (an interpretation), **Negative** (the
reading failed or gives nothing testable).

## Results

| # | Structure (why "useless") | Reading tested | Result | Label |
|---|---|---|---|---|
| E1 | Monster module / j(q) (moonshine), partitions, Ramanujan's mock theta f | Level n\* where the Cardy (black-hole) entropy explains the state count to 5 % | Monster: **n\* = 18**. 24 free bosons with the same central charge c = 24: n\* = 11,239. Partitions: 8,030. Mock theta f behaves as c_eff = 1/4 with n\* = 7,058. The difference is the power-law prefactor n^-3/4 (Monster) vs n^-27/4 (bosons), fitted b = 0.7500 and 6.7456 (theory 3/4, 27/4). Every holomorphic c = 24 theory (Leech, E8^3, all 71 of Schellekens' list) has the same counts as j for n ≥ 1, so the early onset belongs to modular invariance with one polar term, not to the Monster alone; the free-boson series is the oscillator count without zero modes, which is not modular invariant | Proven asymptotics; onset levels Empirical (exact to n = 2000, extrapolated beyond) |
| E2 | Banach–Tarski rotations (two rotations by arccos 1/3 about x and z; free group, used only for the paradox) | Averaging operator on spherical harmonics: is it an optimal (Ramanujan) mixer? | Largest non-trivial |eigenvalue| over degrees 1–40: **0.8652 ≤ sqrt(3)/2 = 0.8660** (also below the bound up to degree 58 in a separate run). Four pairs of random rotations break the bound at 6, 9, 19 and 19 of the 40 degrees. Eigenvalues follow the Kesten–McKay law of the 4-regular tree. Words up to length 9 (39,365) are all distinct. Entropy rate of the walk 0.549 nats/step (exact, (1/2) ln 3) | Empirical (Ramanujan property of this pair not proven here) |
| E3 | Primes as knots (Mazur–Morishita: the Legendre symbol is a linking number) | The "linking matrix" M[p,q] = (q/p) over the first n primes ≡ 1 (mod 4) (symmetric) or ≡ 3 (mod 4) (antisymmetric): is the link random? | Bulk = Wigner semicircle (KS 0.008 at n = 4000); triangle balance 1e-5; half the pairs linked. **Spectral edge sits 4 % below a random sign matrix**: 1.920 vs 1.996 sqrt(n) (≡ 1 mod 4) and 1.909 vs 1.991 (≡ 3 mod 4); the gap closes only slowly with n (1.923 at n = 8000). Control E11: the Jacobi matrix on square-free m ≡ 1 (mod 4) has an even larger deficit (1.877 at n = 8000, after scaling for its zeros), so the effect belongs to quadratic symbols, not to primes | Empirical; **flagged as unexpected** |
| E10 | Follow-up to E2: other rotation sets | Is the E2 result about arithmetic? | LPS p = 5 (all six generators, proven Ramanujan): max 0.741 ≤ 0.745, 0 breaks (control passes). Pythagorean pair arccos(3/5), also from quaternions (2+i, 2+k of norm 5): **breaks the bound at 5 of 40 degrees**. The Banach–Tarski angle moved by 0.001 rad: 0 breaks to degree 40; by 0.01 rad: 3 breaks. So arithmetic origin alone does not make a pair Ramanujan; the Banach–Tarski pair is an unexplained good case | Empirical |
| E12 | Follow-up to E2: where does the pair come from? | The Banach–Tarski rotations are the quaternions sqrt2 + i and sqrt2 + k over Z[sqrt2], of norm 3. All quaternions of norm 3 give 40 rotations (10 classes modulo units): the Hecke operator T_3 of a definite quaternion algebra over Q(sqrt2), a 10-regular tree action | Averaged over all 40, max |eigenvalue| 0.5822 ≤ 0.6 = 2 sqrt9/10 for every degree 1–40: Ramanujan, as expected from Jacquet–Langlands plus the Ramanujan conjecture for Hilbert modular forms (Blasius 2006). So the pair is 2 of the 10 generators of a Ramanujan operator. The theorem covers the full operator only; that the 2-generator walk also stays under its own bound is still unexplained (the Pythagorean sub-walk does not) | Full operator Proven (by theorem) and measured; the pair Empirical |
| E4 | p-adic numbers (only "use" in physics is speculative p-adic strings) | Entropy of p-adic (Vladimirov) diffusion: what clock does it keep? | S(t) grows as **(1/alpha) ln t for every p** (p = 2, 3, 5, 7; alpha = 1: slopes 0.985–0.989; alpha = 2: 0.500–0.508). Ordinary 1-D diffusion gives 1/2. So p-adic diffusion is a logarithmic entropic clock with spectral dimension 2/alpha, the aging clock of glasses and protein landscapes | Established (spectral dimension); the entropic-clock reading is Speculative |
| E5 | Octonions (non-associative; no proven use) | How fast does the bracketing order erase the product of n unit octonions? | Coherence over all Catalan bracketings drops about 20 % per extra factor (0.78 at n = 3, 0.16 at n = 11) but stays far above independent bracketings (0.008 at n = 11). Quaternions stay at 1. Bracketing is a partial memory of the order of operations, not a randomiser | Empirical; physical meaning Negative |
| E6 | Sporadic groups M11, M12 and A8 as networks | Random Cayley graphs (2 generators, 4-regular) vs random 4-regular graphs and the Ramanujan bound 2 sqrt(3) = 3.464 | Group graphs: second eigenvalue **3.41–3.75; 10 of 12 break the bound**. Random regular graphs of the same size: 3.459–3.465. Sporadic groups make expanders, but worse ones than chance | Empirical (consistent with known non-Ramanujan Cayley graphs) |
| E7 | Irregular primes (the primes inside exotic-sphere counts) | Is the irregularity index a maximum-entropy (Poisson 1/2) process? | Primes 5–6000: irregular share 0.3944 (Siegel 1 − e^-1/2 = 0.3935); index entropy 1.334 bits vs Poisson 1.336 | Established (Siegel heuristic; checked to 2^31 by others) |
| E8 | Large cardinals / independence (Goodstein's theorem needs epsilon_0) | Is there a physical clock behind it? | Goodstein(4) ends after about 10^(1.2e8) steps; the theorem cannot be proved in Peano arithmetic. No physical reading survives: the only "time" is the step count | Proven; meaning Negative |
| E9 | Ramanujan's tau (Sato–Tate angles) | Onset of the Sato–Tate law; rate vs independent samples | 6,057 primes to 60,000. Discrepancy 5 % from p ≈ 2,297. **Decay N^-0.548 vs N^-0.503 for independent samples**: tau's angles settle faster than chance. A rate N^-1/2+o(1) is equivalent to GRH for all symmetric-power L-functions (Akiyama–Tanigawa) | Sato–Tate Proven (2011); rate Empirical |

Structures with no computable test in this pass (Negative, stated honestly):
exotic R^4 and the smooth 4-D Poincaré conjecture, Calabi–Yau manifolds, Kervaire
invariant one manifolds. Geometric objects go to the sibling geometry thread.

## The pattern across the experiments

1. **Arithmetic structures are often "better than random", but not always.** The
   Banach–Tarski pair, the Legendre (and Jacobi) matrices and the tau angles sit on
   the *ordered* side of their random null model: no breach of the Ramanujan bound,
   a spectral edge inside the random edge, discrepancy decaying faster than
   N^-1/2. Random rotations and random Cayley graphs of sporadic groups sit on the
   *disordered* side. The Pythagorean pair (E10) is an arithmetic counterexample, so
   this is a tendency in four of five cases, not a rule.
2. **Modular invariance makes thermodynamics appear early.** The Monster module obeys
   the black-hole entropy formula from level 18, 600 times earlier than the 24 free
   bosons' oscillator count with the same central charge. Every holomorphic c = 24
   theory shares this (same counts for n ≥ 1); the Monster is the one with no
   weight-one states. This is the finite-size face of Hartman–Keller–Stoica (2014).
3. **Hierarchy gives logarithmic time.** The p-adic numbers turn into a clock whose
   entropy ticks with ln t: the same reading of time as the entropic-time model,
   but on a log scale.

## Literature

* Cardy, Nucl. Phys. B 270 (1986); Hardy & Ramanujan (1918); Witten, "Three-dimensional
  gravity revisited", arXiv:0706.3359; Hartman, Keller & Stoica, JHEP 09 (2014) 118,
  arXiv:1405.5137; Frenkel, Lepowsky & Meurman (1988); Dragonette (1952) and Andrews
  (1966) for mock theta asymptotics.
* Hausdorff (1914), Świerczkowski (1958) for free rotations; Lubotzky, Phillips &
  Sarnak, "Hecke operators and distributing points on the sphere" I–II, CPAM 1986–87;
  Gamburd, Jakobson & Sarnak, "Spectra of elements in the group ring of SU(2)", JEMS 1
  (1999); Bourgain & Gamburd, Invent. Math. 171 (2008); Parzanchevski & Sarnak,
  "Super-Golden-Gates for PU(2)", Adv. Math. (2018); Kesten (1959).
* Morishita, *Knots and Primes* (2012); Heath-Brown, Acta Arith. 72 (1995) (large sieve
  for quadratic characters); Füredi & Komlós, Combinatorica 1 (1981).
* Vladimirov, Volovich & Zelenov, *p-adic Analysis and Mathematical Physics* (1994);
  Kochubei (2001); Avetisov, Bikulov & Kozyrev, J. Phys. A 32 (1999); Ogielski & Stein,
  PRL 55 (1985).
* Baez, "The octonions", Bull. AMS 39 (2002).
* Lubotzky, *Discrete Groups, Expanding Graphs and Invariant Measures* (1994); Lafferty &
  Rockmore, Exp. Math. 1 (1992); Breuillard, Green, Guralnick & Tao, JEMS 17 (2015);
  Friedman, Mem. AMS 195 (2008).
* Siegel (1964); Buhler & Harvey, Math. Comp. 80 (2011); Hart, Harvey & Ong, Math. Comp.
  86 (2017); Kervaire & Milnor, Ann. Math. 77 (1963).
* Goodstein (1944); Kirby & Paris, Bull. LMS 14 (1982).
* Barnet-Lamb, Geraghty, Harris & Taylor, PRIMS 47 (2011); Akiyama & Tanigawa,
  Ramanujan J. 3 (1999); Rouse & Thorner, Trans. AMS 369 (2017).

No prior paper was found that measures the Cardy onset level of the Monster module
against free bosons, the Ramanujan bound for the Banach–Tarski pair on harmonics
up to degree 58, or the spectral edge of the Legendre matrix over primes. These are
candidate-new measurements, not new theorems.

## Next

* E2/E12: the pair sits inside a Ramanujan Hecke operator (E12); find why the 2-generator
  sub-walk inherits the bound when the Pythagorean one does not; push to degree 100.
* E3/E11: follow the edge deficit to n = 20,000 and test whether it closes like n^-2/3
  (random-matrix edge) or stays; explain why quadratic-symbol matrices are rigid.
* E9: tau to p = 10^6 (needs a faster tau; Ramanujan–Lehmer recursion modulo primes).

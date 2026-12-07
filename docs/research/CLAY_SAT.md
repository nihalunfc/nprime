# Clay problems, part P vs NP: what random 3-SAT and factoring-as-SAT measure

**N Prime side study, 7 December 2026.** Code: [`nprime/clay_sat.py`](../../nprime/clay_sat.py), `run(out, quick=False)`.
Full run about 7 minutes on **one** core (412 s measured); `quick=True` about 12 s. Every run is seeded
(seed 20261207) and solver work is counted in **conflicts** of MiniSat 2.2 (via python-sat), which is
deterministic for a fixed formula, so the numbers below reproduce exactly. Wall-clock seconds appear in
one panel only (s07, right) and are labelled. All quoted numbers: `clay_sat.json`; raw curves:
`clay_sat_raw.json` (figures can be rebuilt with `clay_sat.rerender(out)`).

**What this is not.** Nothing here solves P vs NP or makes progress on it. P vs NP asks whether
*every* problem whose answers can be checked fast can also be solved fast, for *every* input and
*every* algorithm. We measure one solver on random inputs of at most a few hundred variables. Such
measurements cannot prove a lower bound: a cleverer algorithm could make every curve below flat.
Status of P vs NP: **Open** (Cook 1971, Levin 1973; a Clay Millennium problem since 2000).

Labels: **Proven** (published theorem), **Exact** (computed here with no error), **Empirical**
(measured on a seeded sample), **Reproduction** (our measurement of a known published result),
**Open**, **New observation** (ours, as far as we know, and small).

## 1. The puzzle: random 3-SAT

A 3-SAT formula has n on/off switches (variables) and m rules (clauses); each rule names three
switches and forbids one of their 8 on/off patterns. Checking a proposed setting is fast; finding one
is NP-complete (Cook 1971). We draw each rule uniformly at random (three distinct variables, random
signs) and vary the **clause density α = m/n**.

### 1a. The satisfiability switch (s01, s02) — Reproduction

| n | formulas per α | 50% point α₅₀(n) | 10%→90% width |
|---|---|---|---|
| 25 | 400 | 4.586 ± 0.020 | 1.305 |
| 50 | 400 | 4.396 ± 0.013 | 0.820 |
| 100 | 300 | 4.314 ± 0.007 | 0.502 |
| 200 | 200 | 4.279 ± 0.004 | 0.328 |

(31 values α = 3.0, 3.1, …, 6.0; logistic fit per size; errors are fit standard errors.)

- The share of solvable formulas falls from about 1 to about 0 around α ≈ 4.3, and the fall gets
  sharper as n grows. **Proven**: a sharp threshold exists (Friedgut 1999, possibly n-dependent);
  for k-SAT with large k its location is known exactly (Ding–Sly–Sun 2015). For k = 3 the value
  α_c ≈ 4.26675 is a non-rigorous cavity-method prediction (Mézard–Parisi–Zecchina 2002;
  Mertens–Mézard–Zecchina 2006); proven bounds are 3.52 ≤ α_c ≤ 4.4898 (Kaporis–Kirousis–Lalas 2006,
  Hajiaghayi–Sorkin 2003; Díaz et al. 2009).
- The 50% point **drifts down from above**. A rough fit α₅₀(n) = α_∞ + b n^(−λ) (4 points, 3
  parameters) gives α_∞ ≈ 4.25, λ ≈ 1.23: consistent with 4.267 to within what four sizes can say.
- **Finite-size scaling** (s02). Centring each size on its own 50% point and rescaling by n^(1/ν),
  all four curves fall on one logistic curve with **ν = 1.57 ± 0.06** (χ²/dof = 2.4). From the widths
  alone (s08) width ∝ n^(−0.669 ± 0.013), i.e. **ν = 1.49 ± 0.03**. Both reproduce
  Kirkpatrick–Selman (1994, ν ≈ 1.5). A single fixed centre fits worse (α_c = 4.36, ν = 1.65,
  χ²/dof = 9.3) because of the drift. Caveat: Wilson (2002) proved the true window exponent satisfies
  ν ≥ 2, so ν ≈ 1.5 at n ≤ 200 is a pre-asymptotic, effective value. We reproduce the known small-n
  number; we do not measure the asymptotic one.

### 1b. Easy–hard–easy (s03, s04) — Reproduction, Empirical

- Median work peaks near the switch: at α = 4.7, 4.6, 4.4, 4.4 for n = 25, 50, 100, 200
  (peak 20,474 median conflicts at n = 200). The peak sits a little above α_c at small n, as first
  reported by Mitchell–Selman–Levesque (1992) and Cheeseman–Kanefsky–Taylor (1991).
- Growth with n (60 formulas per point, n = 25…200):

| α | fit of median conflicts | per 25 more variables |
|---|---|---|
| 3.0 | decisions ∝ n^0.85 (R² = 0.994); conflicts ≤ 10 | polynomial |
| 3.5 | decisions ∝ n^1.10 | polynomial-looking |
| **4.26** | conflicts ∝ e^(0.043 n) (R² = 0.991): doubles every 16 variables | ×2.9 |
| 5.0 | e^(0.032 n) | ×2.2 |
| 6.0 | e^(0.026 n) | ×1.9 |

  "Easy" on the right of the peak means *less exponential*, not polynomial: proving a random formula
  unsatisfiable needs exponentially long resolution proofs at every fixed α (**Proven**,
  Chvátal–Szemerédi 1988; Beame–Karp–Pitassi–Saks 2002 give the rate), and CDCL solvers are
  resolution-based. Below the threshold, polynomial-time algorithms provably succeed up to some
  density (**Proven** for simple heuristics up to about α ≈ 3.52; Kaporis–Kirousis–Lalas 2006).

## 2. How many solutions are left? (s05, s06) — Exact counts, Empirical sample

Solutions were counted **exactly** by checking all 2ⁿ assignments (bit-parallel, 64 at a time) for
n = 12, 16, 20, 24 (200, 200, 100, 60 formulas per α; α = 0.5…6.0 in steps of 0.25).

- **Annealed bound (Proven, first moment).** Each rule kills 1/8 of assignments, so the *average*
  number of solutions is exactly 2ⁿ(7/8)^m, i.e. (1/n) ln E[#SOL] = ln 2 + α ln(7/8). This hits 0 at
  α = 5.19, which is a proven upper bound on α_c (Markov's inequality). Our sample means agree with
  2ⁿ(7/8)^m to within 1.3–8% for α ≤ 2 (sampling error).
- **Typical entropy** s = (1/n) E[ln #SOL | solvable] lies below the bound (Jensen), and the gap
  grows with α: at n = 24 it is 0.012 at α = 3 and **0.038 at α = 4** (per variable). The average is
  carried by rare formulas with many solutions. (Past α_c, keeping only solvable formulas biases
  the typical value up; s05 shows only densities where at least half are solvable.)
- At α ≈ 4.25, solvable formulas still have s ≈ 0.11 (about 15 solutions at n = 24): solutions do not
  dwindle to one before they vanish. In the n → ∞ cavity picture the entropy at α_c is also positive:
  the solution space has shattered into clusters whose *number* vanishes at α_c while each cluster
  still has positive entropy (Mézard–Parisi–Zecchina 2002; Krzakała et al. 2007). Our small-n data
  are consistent with this; they cannot test it.
- **Per formula** (s06; n = 24, α = 4.2, 400 formulas, cost averaged over 5 random relabelings of the
  variables): fewer solutions ⇒ more work. Spearman ρ(ln #SOL, ln cost) = **−0.66** among the 289
  solvable formulas (p ≈ 3·10⁻³⁸). Unsatisfiable formulas cost most (median 17.8 vs 6.2 conflicts).
  **Empirical**, and at tiny n where every formula is easy in absolute terms; expected qualitatively,
  not a new result.

## 3. Primes and factoring as SAT (s07) — Empirical

Link to [RESIST.md](RESIST.md) §8 ("easy to test, hard to split"). We write "N = p × q with
p, q ≥ 2" as a circuit: an array multiplier (AND gates for partial products, ripple-carry full
adders), turned into CNF by the Tseitin transformation, with p having ⌈L/2⌉ bits and q having L − 1
bits for an L-bit N, and the clauses "p ≠ 1", "q ≠ 1". The encoding is **complete**: if N is
composite its smallest factor fits in ⌈L/2⌉ bits, so **for a prime N the formula is unsatisfiable**
and the solver's "UNSAT" is a proof of primality. At L = 34 bits the CNF has 1,667 variables and
9,008 clauses. Every SAT answer was checked by multiplying the factors back.

Five numbers of each kind per bit length, L = 8, 10, …, 34; fit on L ≥ 14:

| numbers | median conflicts grow like | ×2 every |
|---|---|---|
| primes (solver must prove UNSAT) | e^(0.339 L) (R² = 0.998) | **2.0 bits** |
| balanced semiprimes p·q | e^(0.247 L) (R² = 0.979) | **2.8 bits** |
| 3 × prime | **0 conflicts at every size** | (decisions grow ≈ polynomially) |

- At 34 bits, proving a prime prime this way took a median **10.2 s** (164,000 conflicts), 8.8× the
  conflicts for a semiprime of the same size, while the Miller–Rabin test with the first 12 prime
  bases (a proof of primality below 3.18·10²³, Sorenson–Webster 2017) took **40 µs**. Primality is in
  P (**Proven**, Agrawal–Kayal–Saxena 2004, preprint 2002). The circuit encoding throws that structure
  away: the solver only sees gates. *Same question, very different cost; encoding matters.*
- **"3 × prime" is free for an unflattering reason.** MiniSat's default guess sets each variable to
  0, so it tries the smallest p first; with p = 3 fixed, unit propagation computes q bit by bit. This
  is a solver habit, not insight, and would vanish under a different default polarity.
- Semiprimes being *easier* than primes here is expected: a SAT instance can stop at the first
  solution, an UNSAT one must rule everything out. Known: SAT-based factoring is far slower than
  number-field-sieve methods, and is used as a hard benchmark family (e.g. the SAT competitions).
- **Status of factoring:** in NP ∩ co-NP, not known to be NP-complete and not believed to be; not
  known to be outside P (Open). Exponential SAT cost here says nothing about factoring's true
  complexity.

## 4. An emergence scale for the switch (s08) — Empirical, extrapolation

The project's emergence study ([EMERGENCE.md](EMERGENCE.md)) measures N\*(ε) ∝ ε^(−ν̄): how big a system
must be before a transition is visible within distance ε. The SAT switch obeys the same kind of
rule: width ≈ 11.2 × n^(−0.669) (R² = 0.9993, n = 25…200). Extrapolating (assumes the exponent holds,
which Wilson's ν ≥ 2 says it eventually will not, so these are lower estimates of the true need if
the width later shrinks more slowly):

- width below 0.1 at **n ≈ 1,150** variables; below 0.05 at **n ≈ 3,250**.

In emergence language: to see the satisfiability threshold sharp to ±0.05 you need a few thousand
variables, and halving ε costs 2^ν ≈ 2.8× more variables.

## 5. What this does and does not say about P vs NP

- **Does:** reproduces, on one core in minutes, the standard picture: a sharp threshold near 4.27,
  finite-size exponent ν ≈ 1.5 at small n, a hardness peak at the threshold with exponential growth
  (doubling every 16 variables for MiniSat), exponential growth also for UNSAT proofs, and an entropy
  gap between typical and average solution counts.
- **Does:** shows concretely that *encoding* decides cost: primality is polynomial, but as a circuit
  SAT problem it costs exponentially many conflicts (doubling every 2 bits).
- **Does not:** say anything about worst-case complexity, about other algorithms, or about P ≠ NP.
  Random 3-SAT near threshold is believed hard on average (Feige's hypothesis 2002 is a related
  conjecture about refuting random formulas), but average-case hardness of random 3-SAT is itself
  unproven, and even proven average-case hardness would not settle P vs NP.
- **Known barriers** to proving P ≠ NP (**Proven** meta-theorems): relativization (Baker–Gill–Solovay
  1975), natural proofs (Razborov–Rudich 1997), algebrization (Aaronson–Wigderson 2009). Experiments
  like these are outside all three, because they prove nothing.

## Figures

| | |
|---|---|
| s01 | share of satisfiable formulas vs α, n = 25…200 |
| s02 | finite-size-scaling collapse (left), drift of the 50% point (right) |
| s03 | easy–hard–easy: median conflicts vs α |
| s04 | growth of work with n: exponential at/above threshold, polynomial below |
| s05 | exact entropy of solutions vs the annealed bound; the gap |
| s06 | per formula at α = 4.2: ln #SOL vs solver work |
| s07 | factoring as SAT: primes vs semiprimes vs 3×prime; SAT vs Miller–Rabin time |
| s08 | transition width vs n and the extrapolated emergence scale |

## References

- S. A. Cook (1971), The complexity of theorem-proving procedures. L. Levin (1973), Universal search problems.
- P. Cheeseman, B. Kanefsky, W. M. Taylor (1991), Where the really hard problems are.
- D. Mitchell, B. Selman, H. Levesque (1992), Hard and easy distributions of SAT problems.
- S. Kirkpatrick, B. Selman (1994), Critical behavior in the satisfiability of random Boolean expressions, *Science* 264.
- V. Chvátal, E. Szemerédi (1988), Many hard examples for resolution, *J. ACM* 35.
- P. Beame, R. Karp, T. Pitassi, M. Saks (2002), The efficiency of resolution and Davis–Putnam procedures, *SIAM J. Comput.* 31.
- E. Friedgut (1999), Sharp thresholds of graph properties, and the k-SAT problem, *J. AMS* 12.
- D. B. Wilson (2002), On the critical exponents of random k-SAT, *Random Struct. Algorithms* 21.
- M. Mézard, G. Parisi, R. Zecchina (2002), Analytic and algorithmic solution of random satisfiability problems, *Science* 297.
- S. Mertens, M. Mézard, R. Zecchina (2006), Threshold values of random K-SAT from the cavity method, *Random Struct. Algorithms* 28.
- F. Krzakała, A. Montanari, F. Ricci-Tersenghi, G. Semerjian, L. Zdeborová (2007), Gibbs states and the set of solutions of random constraint satisfaction problems, *PNAS* 104.
- A. Kaporis, L. Kirousis, E. Lalas (2006), The probabilistic analysis of a greedy satisfiability algorithm, *Random Struct. Algorithms* 28.
- M. Hajiaghayi, G. Sorkin (2003), The satisfiability threshold of random 3-SAT is at least 3.52 (IBM report); J. Díaz, L. Kirousis, D. Mitsche, X. Pérez-Giménez (2009), On the satisfiability threshold of formulas with three literals per clause, *Theor. Comput. Sci.* 410 (upper bound 4.4898).
- J. Ding, A. Sly, N. Sun (2015), Proof of the satisfiability conjecture for large k, *STOC* / *Annals of Math.* 196 (2022).
- U. Feige (2002), Relations between average case complexity and approximation complexity, *STOC*.
- M. Agrawal, N. Kayal, N. Saxena (2004), PRIMES is in P, *Annals of Math.* 160.
- J. Sorenson, J. Webster (2017), Strong pseudoprimes to twelve prime bases, *Math. Comp.* 86.
- G. S. Tseitin (1968), On the complexity of derivation in propositional calculus.
- N. Eén, N. Sörensson (2003), An extensible SAT-solver (MiniSat); A. Ignatiev, A. Morgado, J. Marques-Silva (2018), PySAT.
- T. Baker, J. Gill, R. Solovay (1975); A. Razborov, S. Rudich (1997); S. Aaronson, A. Wigderson (2009): the relativization, natural-proofs and algebrization barriers.

Figures for this part: [`docs/figures/clay_sat/`](../figures/clay_sat/). Numbers: [`docs/results/clay_sat.json`](../results/clay_sat.json).

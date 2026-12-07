# Phase 7: Ramanujan's open ends, and mathematics without a known use

`nprime ramanujan --out DIR` (module `nprime/ramanujan.py`, about 30 s) writes
`catalogue.json`, `results.md` and figures `r01`–`r08`. All 56 numerical checks
pass. The catalogue is data in the module (`RAMANUJAN`, `STRUCTURES`, `LAG`,
`UNEXPECTED`), so the site page and PDF are generated from one source.

nihal's request (2026-12-07): comb through Ramanujan's work that was left
unproven, incomplete or unexplained, and through mathematical structures
(manifolds and similar) that exist with no known use. Leave nothing out, be
honest about status, and look for anything with physical or prime meaning.
A later note: also keep anything new and unexpected that has nothing to do
with primes, and think about emergence (new behaviour that appears only at
large numbers).

The sibling phase "Derive primes from natural occurrences" covers Ramanujan
graphs as stable networks and the zeta-zero / nuclear-level link. They are
listed here (R29) but not repeated.

## Labels

Status: **proven**, **proven-cond** (only if RH/GRH holds), **open**,
**false** (wrong as Ramanujan wrote it), **vague** (too loose to be true or
false). A separate field says whether anyone knows *why* the result holds.
Physics links carry the project's labels: LAW (tested by experiment), THEORY
(accepted framework, no test at this point), MODEL (solvable toy), SPECULATIVE.

## Headline results

1. **Very little of Ramanujan is still unproven.** Of 33 items, 6 are open, 2
   hang on RH/GRH, 2 are wrong as stated, 1 is too vague to judge. Berndt
   (notebooks, 5 vols, 1985–98) and Andrews & Berndt (lost notebook, 5 vols,
   2005–18) proved nearly every entry. The open items are mostly *questions
   his work raised*, not his claims.
2. **The open items that touch primes**: Lehmer's tau(p) != 0 (R08, checked to
   8.2e23), infinitely many primes with tau(p) = 0 mod p (R10, only six known),
   RH for L(Delta, s) (R32), Robin's inequality = RH (R18, from the half of his
   1915 paper cut for paper shortage), Brocard–Ramanujan n!+1 = m^2 (R21),
   x^2+y^2+10z^2 without GRH (R20).
3. **Where he was wrong, it was about primes.** His 1913 claims that his
   formula gives pi(x) with tiny error (R17) fail: R(x) - pi(x) reaches
   +327,052 at 1e16 and changes sign. His power-of-7 partition congruence
   (R02) fails at p(243). He had no access to the zeta zeros, which control
   exactly these errors.
4. **"Nobody knew why" is now mostly explained.** Partition congruences: the
   crank (1988) splits partitions into equal piles; Dyson's rank does it for 5
   and 7 but fails for 11 (we count 344, 344, 340, ... at n = 28). Mock theta
   functions: unexplained for 82 years until Zwegers (2002). Tau congruences:
   Galois representations (1973). Still unexplained: Lehmer, parity of p(n),
   and the "why" behind Mathieu moonshine.
5. **His results with real uses**: Ramanujan sums in signal processing (period
   detection, DNA repeats), Ramanujan–Nagell deciding which perfect codes
   exist, 1/pi series behind every pi record, the ellipse formula in
   engineering (error 4e-10 at b/a = 0.5), mock theta in black-hole state
   counting (THEORY only).

## Part B: structures with no known use

| ID | Structure | Use | Physics | Prime link |
|---|---|---|---|---|
| B01 | Exotic spheres | none | anomalies (THEORY) | **proven**: bP counts contain Bernoulli numerators; 691 in dimension 23 |
| B02 | Exotic R^4 | none | exotic smoothness as gravity source (SPECULATIVE) | none known |
| B03 | Smooth 4-D Poincaré | none | none | none; OPEN |
| B04 | Kervaire invariant one | none | none | none (dims 2^k-2; 126 settled Dec 2024) |
| B05 | Homotopy groups of spheres | none direct | anomalies (THEORY) | **proven**: image of J = denominators of B_2k/4k |
| B06 | Monster, moonshine | none | 3-D gravity (SPECULATIVE) | **proven**: its 15 primes = supersingular primes |
| B07 | Mathieu/umbral moonshine | none | K3 strings (THEORY); no model has M24 symmetry | via mock theta |
| B08 | E8, Leech | **real**: codes; E8 seen in CoNb2O6 (LAW) | E8 spin chain | **proven**: Leech counts use tau and 691 |
| B09 | Calabi–Yau | maths only | strings (THEORY) | modular point counts mod p |
| B10 | p-adics, adeles | **real**: computer algebra | p-adic strings (THEORY) | built from primes |
| B11 | Banach–Tarski | none | none (non-measurable) | none |
| B12 | Large cardinals | none | none | none |
| B13 | Primes as knots | none | knots are used | ANALOGY |
| B14 | Quaternions/octonions | **real** (quaternions) | octonion SM (SPECULATIVE) | none |

Honest answer to "could any have physical or prime use": the prime links that
are *proven* all run through one door, Bernoulli numbers and modular forms
(B01, B05, B06, B08). The physical uses that are *measured* are E8 (CoNb2O6)
and the coding/packing uses of lattices. Exotic R^4 is the one structure that
is special to our dimension of spacetime, and nobody knows whether physics
uses it. Figure r08 shows how long "useless" maths has waited for a use:
46 to 1,809 years.

## Unexpected finds (flagged as nihal asked)

- **U1, one Bernoulli number, three worlds** (prime-related). B12 = -691/2730
  gives Ramanujan's tau congruence mod 691, the 1,448,424,448 exotic
  23-spheres in bP_24, and the Leech lattice counts
  (65520/691)(sigma_11(m) - tau(m)). The 65520 is itself the image of J in
  stem 23. All proven; known to specialists; striking side by side.
- **U2, emergence with a measurable onset** (not about primes). A random
  partition of n, shrunk by sqrt(n), takes the shape
  e^(-pi x/sqrt6) + e^(-pi y/sqrt6) = 1 (Vershik 1996). Measured over
  10 to 10^7: relative area to the limit 0.80, 0.41, 0.22, 0.13, 0.076, 0.041,
  0.022; it falls as n^-0.24 (fit; theory n^-1/4). Within 10% by n ~ 10^5,
  within 5% by n ~ 10^6. So the onset of an emergent law here has a formula:
  to make it k times sharper you need k^4 times more parts. This gives a
  concrete handle on nihal's question "at what scale does a phenomenon
  appear": it depends on the tolerance, through a power law you can measure.
- **U3, a statistic blind to one prime**: Dyson's rank works for 5 and 7 and
  fails for 11; the crank works for all three.

## Numbers from the run

- Partition congruences hold for all n <= 10^6 (mod 5, 7, 11, 25, 49, 121); no
  simple congruence for 13..31 (Ahlgren–Boylan). Rademacher's series gives
  p(1000) exactly. p(n) odd for 49.96% of n <= 10^6.
- tau to 20,000: Deligne bound, Lehmer, mod 691/7/25/27/23 and parity all hold;
  non-ordinary primes 2, 3, 5, 7, 2411; Sato–Tate KS p = 0.68 on 2,262 primes.
- Ramanujan's inequality fails at 1,684,504 of the primes below 2e8 (last
  195,204,431); Lucy pi(x) confirms it still fails at 38,358,837,677 and holds
  at 38,358,837,683 (pi = 1,644,673,232; pi(x/e) = 632,207,037).
- Robin: the 26 exceptions with 3 <= n <= 5040, none from 5041 to 10^7.
- x^2+y^2+10z^2: exactly the 18 odd exceptions up to 10^7.
- Brocard: only 4, 5, 7 up to 10^5. Ramanujan–Nagell: 3, 4, 5, 7, 15.
- MacMahon expression (Craig–van Ittersum–Ono 2024) vanishes exactly at the
  primes up to 400.
- Landau–Ramanujan: Ramanujan's integral is 0.66% off at 10^8, Landau's main
  term 3.5%.
- Heegner: n^2+n+41 prime for n = 0..39; e^(pi sqrt163) is 7.5e-13 from an
  integer.

## Not done yet (next)

- A page-by-page audit of the entries Berndt and Andrews–Berndt mark as
  unproven or wrong (the volumes are not open access).
- Emergence study on other systems (Sato–Tate histograms, prime gaps) with
  the same onset measure.

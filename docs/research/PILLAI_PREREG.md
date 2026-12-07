# Study P8: Pillai's conjecture with data — pre-registration

Written and committed **before any count was run** (2026-12-07, 3:43 PM ET). Results go in [PILLAI.md](PILLAI.md); nothing in this file is edited after the run.

Subject: S. S. Pillai (1901–1950). Pillai's conjecture: for every c ≥ 1, a^x − b^y = c has finitely many solutions in integers a, b ≥ 2, x, y ≥ 2; equivalently, gaps between consecutive perfect powers tend to infinity. Quantitative form (Lang, Waldschmidt's survey arXiv:0908.4031, Conj. 3.1): |a^x − b^y| ≥ κ(ε) max(a^x, b^y)^{1−1/x−1/y−ε}. Also Pillai's formula for Waring's g(k).

## Literature checked

- Elkies, *Rational points near curves and small nonzero |x³ − y²| via lattice reduction* (arXiv:math/0005139): heuristic "(δ + o(1)) log X cases of 0 < |x³ − y²| < δ√x with x < X"; complete search x < 3·10¹⁸.
- Aanderaa, Kristensen, Ruud (Math. Comp. 2018; arXiv:1401.4345): Hall-ratio records, no general-exponent heuristic.
- Waldschmidt, *Perfect powers: Pillai's works and their developments* (arXiv:0908.4031): conjectures and data; no probabilistic count for general exponents.
- Bennett–Siksek (arXiv:2110.05553): prime power gaps, x² ± q^α = yⁿ.

None of these states the counting law H2 below for general exponent pairs. It is the natural extension of Elkies' (3,2) heuristic; we test it, we do not claim the heuristic is new.

## Model (fixed now)

For distinct primes p, q and a perfect power A = a^p, the q-th powers near A are spaced q·A^{1−1/q}. Treat A's position between them as uniform. Write e = 1 − 1/p − 1/q and u = |a^p − b^q| / max(a^p, b^q)^e (the Pillai-normalised gap). Then the expected number of pairs with 0 < u ≤ U and max ≤ X is

  **N_{p,q}(X; U) ≈ (2U / (pq)) · ln X + O(1).**

(For (p, q) = (3, 2) this is Elkies' δ log x, since ln X = 3 ln x.) Any pair of distinct perfect powers is a^p vs b^q with p, q prime, and p = q gives gaps ≥ about p·X^{1−1/p}, so this covers every small gap.

## Tests

Search: every pair of primes p < q ≤ 67; iterate the larger-exponent side, compare with the floor and ceiling neighbours on the other side, exact integer arithmetic (Python big ints). Bounds: (2,3) to 10²¹, other pairs to 10⁴⁰ or a 10⁷-term budget, whichever is smaller. Events counted for max ≥ X₀ = 10⁶ only.

- **H1 (census, descriptive).** All c ≤ 10⁴ written as a difference of two perfect powers ≤ 10²¹ (a, b ≥ 2). List the c with none; largest solution per c. Model estimate of solutions missed beyond 10²¹ for c ≤ C: about 2C/√(10⁷) (from the (2,3) pairs). No pass/fail.
- **H2 (counting law, main test).** For each pair with expected count ≥ 20 at U = 16: observed/expected in [0.85, 1.15] and two-sided Poisson p > 0.01. Pooled over all pairs: observed/expected in [0.95, 1.05]. Within events, u is uniform on [0, U] (KS p > 0.01). Pass if all three hold.
- **H3 (Pillai gap growth).** m_k = smallest gap between consecutive perfect powers in [2^k, 2^{k+1}). Prediction: slope of ln m_k on ln 2^k over 30 ≤ k < 70 in [0.14, 0.19] (model: 1/6); and m_k / (2^k)^{1/6}, taken over (2,3) pairs, follows an exponential law with rate (ln 2)/3 (KS p > 0.01).
- **H4 (Pillai's Waring formula, reproduction).** g(k) = 2^k + ⌊(3/2)^k⌋ − 2 holds when 2^k{(3/2)^k} + ⌊(3/2)^k⌋ ≤ 2^k. Check every k ≤ 10⁴ exactly. Known verified far beyond (Kubina–Wunderlich 1990); this is a reproduction, not new.

Labels used in the results: Proven, Known, Reproduced, Numerical (model test), Candidate-new, Unexpected.

## Amendment A1 (before the run, 3:44 PM ET)

The model needs the chance of a hit per base, 2U/(p·a), to be small. With U = 16 and tiny bases (a = 2, 3, …) it is above 1, so H2 events are counted only for iterated bases a ≥ 32 (and max ≥ 10⁶), and the expected count is the exact sum Σ 2U/(p·a) over those bases instead of the ln X form. Pairs left with no range drop out. No count had been run when this was added.

## Amendment A2 (after H1–H4 ran, before H5 was computed, 3:48 PM ET)

The H1 census showed that every c with no solution is ≡ 2 (mod 4) (Reble's remark on OEIS A074981: odd c and multiples of 4 are differences of squares). New test H5, written before it was run:

- **Claim (to be proved in PILLAI.md, elementary):** the pairs of perfect powers, not both squares, with difference ≤ C number O(C^{5/6}); so the c ≡ 2 (mod 4) that are differences of perfect powers have density 0, and the numbers that are *not* differences of perfect powers have natural density exactly 1/4.
- **H5 (occupancy law).** Census of every c ≤ 10⁶, c ≡ 2 (mod 4), values ≤ 10²¹. In 15 log-spaced bins of c over [10³, 10⁶], with λ = (pairs with difference in the bin) / (number of c ≡ 2 mod 4 in the bin), the share of those c that have at least one solution equals 1 − e^{−λ} (independent placement). Pass if |observed − predicted| ≤ 0.03 in every bin. If it fails, check whether residue classes (mod 3, 5, 7, 8) carry different λ.

## Amendment A3 (after H5 ran, before the hold-out was computed, 3:52 PM ET)

H5 failed as written: the observed share of c ≡ 2 (mod 4) with a solution sits below 1 − e^{−λ} (worst bin 0.0302 > 0.03; 5.5σ in the top bin). Diagnosis on [10⁵, 10⁶]: the counts are over-dispersed (variance/mean 1.116) and the rate depends on c mod 9, 13, 25, 49 the way the local densities of y² = x³ + c say (mod 9: 5/3 for c ≡ 0, ±1 and 2/3 otherwise). A post hoc model gives the (2,3) pairs the local factor f(c) = ∏_{m ∈ {27, 25, 49, 13}} #{(x,y) mod m : y² − x³ ≡ c}/m (other pairs uniform) and fits every bin within 1.2σ; a wider product (adding 19, 31, 37, 43, 121, 169) over-corrects.

**Hold-out test H5′ (fixed now, nothing changed after):** extend the census to c ≤ 4·10⁶ (values ≤ 10²¹) and, in 4 log-spaced bins over [10⁶, 4·10⁶], compare the observed share with the local model above, moduli exactly {27, 25, 49, 13}. Pass if every bin is within 3 standard errors and the variance/mean of the multiplicity on [10⁶, 4·10⁶] is within 0.02 of the model's value.

## Amendment A4 (after H5′ passed, before this run, 3:52 PM ET)

Second hold-out H5″, same rule and same moduli {27, 25, 49, 13}: census of c ≤ 10⁸ (values ≤ 10²¹), 6 log-spaced bins over [4·10⁶, 10⁸]; pass if every bin is within 3 standard errors of the local model and variance/mean on [10⁷, 10⁸] is within 0.02 of the model.

_Times above were corrected on 2026-12-07 to match the commit times of each amendment (git log); the text of the tests was not changed._

## Amendment A5 (after H5″, before this run)

H5″ failed as written: the observed share drifts below the fixed-moduli model as c grows (z = −0.5 at 4·10⁶ to −3.8 at 10⁸). A scan over cutoffs (local factor from every prime p ≤ P, moduli 27, 25, 49, 121, 169 for p ≤ 13 and p above) shows the best P rising with c: about 13 below 10⁷ and about 19 near 10⁸, while P = 3 or P = 151 miss by up to 19σ. Post hoc rule that fits every bin so far: **use the primes p ≤ c^{1/6}** (P = midpoint of the bin to the power 1/6).

**Hold-out H5‴ (fixed now):** census of c ≤ 4·10⁸ (values ≤ 10²¹), 4 log-spaced bins over [10⁸, 4·10⁸], data never computed before. Prediction with the rule above (P = 21.5 to 26.6, so primes ≤ 23 in every bin). Pass if every bin is within 3 standard errors. Reported alongside: the fixed P = 13 and P = 31 models, which should miss in opposite directions.

## Amendment A6 (after v1.0 was published, before this count)

H5‴ passed, but a fixed cutoff P = 31 also stayed within 3σ on [10⁸, 4·10⁸]. **H6 (window at 10¹⁰):** every c ≡ 2 (mod 4) in [10¹⁰, 10¹⁰ + 4·10⁸], differences of perfect powers ≤ 10²¹, 2 bins. The rule "primes ≤ c^{1/6}" (c^{1/6} ≈ 46.4, so primes ≤ 43) passes if both bins are within 3σ. Reported alongside: fixed P = 13, 19, 31, 61, 97, 151 and independent placement. If the rule fails and one fixed P fits, the cutoff is not c^{1/6}.

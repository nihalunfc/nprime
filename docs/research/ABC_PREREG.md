# Study ABC1: the abc conjecture by three routes — pre-registration

Written and committed **before any count or model value was computed** (2026-12-07, 6:12 PM ET). Results go in [ABC.md](ABC.md); this file is not edited after the run except by dated amendments at the end.

## The conjecture and its status (stated neutrally)

For coprime positive integers a + b = c let rad(abc) be the product of the distinct primes dividing abc, and the *quality* q = ln c / ln rad(abc). The abc conjecture (Masser 1985, Oesterlé 1988): for every ε > 0 only finitely many triples have q > 1 + ε. An *abc hit* is a triple with rad(abc) < c (q > 1).

Status. S. Mochizuki's inter-universal Teichmüller (IUT) papers (posted 2012, published in *Publ. RIMS* 57, 2021) claim a proof. P. Scholze and J. Stix (2018, "Why abc is still a conjecture") point to a gap at Corollary 3.12 of IUT III; Mochizuki disputes the objection. K. Joshi has posted further preprints on the dispute (arXiv 2024–2025). As of this writing the claimed proof is not accepted by the wider number-theory community and the conjecture is treated here as **open**. Unconditional results are exponential: c < exp(K · rad^{1/3} (ln rad)^3) (Stewart–Yu 2001), with a recent improvement in some ranges by H. Pasten (*Invent. Math.* 2024). Nothing in this study proves or disproves abc; everything is evidence.

## Literature and data used

- OEIS A216370: number of abc hits with c < 10^n for n = 1..18 (ABC@Home / Reken mee met ABC, de Smit et al.). Used as the reference count, never modified.
- Robert, Stewart, Tenenbaum, *A refinement of the abc conjecture* (Bull. LMS 2014): Conjecture A, c < k·exp(4√(3 ln k / ln ln k)(1 + …)) with k = rad(abc).
- Martin–Miao, *abc triples* (arXiv:1409.2974), and the Pillai study P8 in this repository (docs/research/PILLAI.md).
- Elkies (arXiv:math/0005139) for Hall's conjecture.

## Method 1: exhaustive search (fixed now)

Sieve rad(n) for n ≤ X = 10^9. For each c, put L = c / rad(c). A hit needs rad(a)·rad(b) < L, so the member of {a, b} with the smaller radical has radical < √L. Walk only the integers with radical < √L (sorted by radical), set the partner to c − x, check gcd and the radical inequality exactly in integers. Every hit is found exactly once.

## Method 2: a local (prime-by-prime) model (fixed now)

Write D = ln(abc / rad(abc)), so that a + b = c is a hit iff D > ln(ab), and q > λ iff D > ln(ab) + (1 − 1/λ) ln c. For a random coprime pair, at most one of a, b, c is divisible by each prime p, and the chance that one of them is divisible by p^j is 3p^{1−j}/(p+1). Treat the primes as independent: D = Σ_p (V_p − 1)^+ ln p with P(V_p ≥ j) = 3p^{1−j}/(p+1). Compute the law of D exactly on a grid (primes ≤ 10^5 exactly, larger primes by their density), then the expected number of triples with c ≤ X as the integral over coprime pairs (density φ(a)/a for a ≤ 1000, 6/π² beyond). **No parameter is fitted to the abc data.**

## Method 3: perfect powers (Hall / Pillai)

Every x with 0 < |x³ − y²| = k < √x gives an abc hit (k, y², x³) (after removing common factors), with q ≥ 3 / (3 − ln r / ln x), r = √x / |k|. Conversely abc with exponent 1 + ε implies |x³ − y²| ≫ x^{1/2 − ε} (Hall's conjecture, weak form). The Pillai study measured the growth of the smallest gap between perfect powers; this route reads that data from the abc side.

## Tests

- **H1 (reproduction).** The exhaustive search gives exactly the OEIS A216370 counts for every c < 10^n, n = 1..9; the best qualities found include 2 + 3^10·109 = 23^5 (q = 1.6299, Reyssat) and 11² + 3²·5^6·7³ = 2^21·23 (q = 1.6260, de Weger). Pass = exact match.
- **H2 (model count, main test).** Model prediction / reference count lies in [2/3, 3/2] for every decade 10^4 ≤ X ≤ 10^18, and the ratio drifts by less than a factor 1.5 between 10^6 and 10^18.
- **H3 (growth law, hold-out).** Fit three forms to the reference counts on 10^4..10^12 and predict 10^13..10^18: (i) A·X^β, (ii) A·exp(κ√(ln X / ln ln X)), (iii) A·exp(κ√ln X). Prediction: the best hold-out form is (ii) or (iii), and the power law's worst hold-out log error is at least twice the best form's.
- **H4 (quality tail).** For λ = 1.1, 1.2, 1.3, 1.4: the number of triples with q > λ and c ≤ 10^9 from Method 1 is within a factor 2 of the model. The model's predicted total over all c is finite for every λ > 1 (checked numerically as convergence of the predicted count from 10^9 to 10^100).
- **H5 (perfect-power route, descriptive + a bound).** Search x ≤ 10^9 for |x³ − y²| ≤ √x with gcd(x, y) = 1. Every such case is an abc hit with q at or above the bound above (a proof check, must hold exactly). Descriptive: the largest Hall-triple quality per decade of x is reported; abc predicts it tends to 1.
- **H6 (Robert–Stewart–Tenenbaum, descriptive).** For every hit with c ≤ 10^9, ρ = ln(c/k) / (4√(3 ln k / ln ln k)). Report the maximum and where it occurs.

Labels: Proven, Known, Reproduced, Numerical (model test), Candidate-new, Unexpected. A failed test is reported as failed.

## Amendment A1 (6:14 PM ET, after the first model run, before the size-aware model was run)

First outputs: Method 1 reproduced OEIS A216370 exactly for c < 10^n, n ≤ 7 (H1 on track). The Method 2 model as fixed above **over-predicts the hit count by a factor 10–17 at every decade 10^2..10^9, so H2 as registered fails**; this stays in the results as a failed test. A check on 4 million random coprime pairs with c ≤ 10^6 shows the model law of D is right in the bulk (P(D > t) within 1% for t ≤ 4) and too heavy in the tail (×1.5 at t = 12). Diagnosis, written before any new count: the model lets one number carry a powerful part larger than itself (e.g. 2^40 dividing a number near 10^6), and abc hits live exactly in that tail.

Added test **H2′ (size-aware model)**: give each of a, b, c its own prime powers (share p^{1−v}/(p+1) of P(p^v divides one of them)), track each number's powerful part m(n) = Π_{v_p ≥ 2} p^{v_p}, and require m(n) ≤ n (condition the law on it). Everything else unchanged; no parameter fitted. Same bands as H2: ratio in [2/3, 3/2] for 10^4..10^18 and drift < ×1.5 from 10^6 to 10^18. H4 is evaluated with the size-aware model.

## Amendment A2 (6:28 PM ET, after the size-aware run, before the exclusive model was run)

**H2′ fails too.** The size-aware model is converged in its grid (h = 0.05 and 0.025 agree to 1%) and gives model/reference 0.55 at 10^6, 1.33 at 10^9, 2.6 at 10^12, 4.4 at 10^15, 6.9 at 10^18: drift ×12.7, outside both bands. Split by the size of a (c ≤ 10^8) the model is too low for a < 10^3 and too high for a ≥ 10^5.

Diagnosis written before any new count: giving each number its own prime powers lets two of a, b, c both carry high powers of the same small prime (both divisible by 2^k, say), which a coprime triple never allows. The spurious mass grows with the number of ways to split a large power of 2 or 3 between two numbers, so it grows with X. Registered fix, **H2″ (exclusive model)**: for p = 2 and p = 3 the owner of v_p ≥ 2 is one of a, b, c or none (probabilities 1/(p(p+1)) each, the rest none), enumerated exactly with the per-number size limits; primes ≥ 5 stay as in H2′ (their shared mass is below 1/p^4). Same bands as H2. If H2″ fails, the result is reported as "independence over-predicts large hits" with the measured drift, not tuned further.

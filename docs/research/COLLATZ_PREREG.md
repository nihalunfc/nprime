# Collatz as an emergent system: pre-registered tests

Written 7 December 2026, 3:46 PM ET, before any of the runs below. Committed before results.
This study does not attempt a proof of the Collatz conjecture.

Map used throughout: the shortcut map T(n) = n/2 for even n, (3n+1)/2 for odd n.
For odd n, (3n+1)/2 = ceil(3n/2), so T is the member theta = 3/2 of the one-parameter family

    T_theta(n) = n/2        if n is even
               = ceil(theta*n) if n is odd.

theta = 5/2 gives the 5x+1 map, theta = 7/2 the 7x+1 map. Non-integer theta are taken as p/4096
with p odd, so all arithmetic is exact integer arithmetic.

Random-walk model (heuristic, after Lagarias and Weiss 1992): log T_theta^k(n) is a walk with
steps +log(theta) or -log(2), each with probability 1/2. Drift mu(theta) = (1/2) log(theta/2),
step variance s2(theta) = (1/4) log(2 theta)^2. Critical point theta_c = 2.

| Test | Prediction (fixed now) | Pass if |
|---|---|---|
| C1 mean total stopping time of 3x+1 for n up to 1e9 | mean sigma(n) / ln n -> 2/ln(4/3) = 6.952 | within 2% on the top decade |
| C2 spread of sigma(n) | variance / ln n -> s2/|mu|^3 = 101.4 (first-passage) | within 15% on the top decade |
| C3 parity entropy of 3x+1 orbits | block entropy rate H_k/k >= 0.99 bit for k <= 12 | holds |
| F1 stopping time across theta in (1,2) | mean steps to fall below start ~ c / |mu(theta)| ; total ~ ln n / |mu| | slope within 5% for theta <= 1.9 |
| F2 trivial cycles near theta_c | odd n is on the 2-cycle n -> 2n -> n iff n < 1/(2-theta) (exact, elementary) | count matches exactly |
| F3 escape above theta_c | P(orbit from n ever falls to the small region) ~ n^(-r), r solving (1/2) theta^-r + (1/2) 2^r = 1 (Lundberg root) | fitted r within 15% of the root, for theta in (2, 3.5) incl. 5x+1 |
| F4 cycles below theta_c | exploratory: count of distinct cycles with minimum <= N, against theta and N | report only; no claim made |
| G1 inverse tree as a network | visit count S(m) of node m by orbits from n <= N scales as N/m (branching walk Malthusian root alpha = 1) | slope of S vs m within 3% of -1 |
| G2 shape of W = S(m) m / N | exploratory: distribution by m mod 3 | report only |

Labels used on results: Proven (with reference), Verified (computed exactly to the stated range),
Model (agrees with the random-walk heuristic), Empirical (a fit, no theory), Failed.

## Addendum A (7 December 2026, 3:58 PM ET), after the 10-second smoke test, before the full runs

The smoke test (N = 1e6) showed the inverse-tree slope at -0.75 and a heavy spread of W. Two
predictions derived from branching random walk theory, and two more tests, fixed before the full run:

| Test | Prediction | Pass if |
|---|---|---|
| G3 tail of W (highways) | backward tree = branching random walk with children at +ln 2 (always) and +ln(2/3) (prob 1/3). Martingale-limit tail P(W > w) ~ w^-kappa, kappa = the second root of 2^-k + (1/3)(3/2)^k = 1, which is exactly kappa = 2 | fitted tail exponent within 15% of 2 |
| G1' | the -1 slope holds for the bin-averaged S(m), not for single nodes (heavy tail) | bin-mean slope within 5% of -1 |
| C4 how much the low bits know | share of the variance of sigma(n) explained by n mod 2^k (Terras: the first k parities are a function of n mod 2^k): R^2(k) ~ k |mu| / ln n, linear in k with slope ~0.0072 at n ~ 5e8 | slope within 20% |
| C3' bulk entropy | parity entropy measured only while the orbit is above 2^20 is >= 0.995 bit/step for k <= 12; any deficit on whole orbits comes from the final funnel | holds |
| A1 3x+b cycles | exploratory: number of cycles of n -> n/2, (3n+b)/2 reached from n < 1e6, b coprime to 6, b < 1000 | report only |

## Addendum B (7 December 2026, 4:05 PM ET), after the full runs, before the resonance run

The full run (F4) showed cycle-rich multipliers: 66 non-trivial cycles at theta = 1.41284, 18 at
1.2585, 11 at 1.1882 and 1.4060, 8 at 1.5813, against 0 to 3 at most other theta. These sit just
below 2^(1/2), 2^(1/3), 2^(1/4), 2^(1/2), 2^(2/3). Elementary argument (written now): a cycle of
T_theta with a odd steps and L halvings needs theta^a < 2^L (each ceiling only adds), and its
smallest odd member m satisfies m < 1 / (2^(L/a) - theta). For a = L = 1 this is the F2 law.

| Test | Prediction | Pass if |
|---|---|---|
| R0 bound | every cycle found in every run obeys theta^a < 2^L and m < 1/(2^(L/a) - theta) | no exception |
| R1 resonance | for theta = 2^(L/a) - delta, (a, L) in {(2,1), (3,1), (4,1), (3,2), (5,2)}, delta in {0.0005 .. 0.016}: the number of (a, L)-cycles times delta is roughly constant (count ~ C/delta) | log-log slope of count vs delta within 20% of -1 for at least 4 of 5 pairs |
| R2 | just above 2^(L/a) (theta = 2^(L/a) + delta) there are no (a, L)-cycles | none found |

## Addendum C (7 December 2026, 6:02 PM ET), more tests of the loop law, before the run

nihal asked for more tests. The list of resonances is fixed here, before any of them is measured.
Pairs (a, L) coprime with 1 <= L < a <= 7 (all 2^(L/a) in (1, 2); 17 pairs, 12 of them never measured),
plus four resonances above the threshold theta_c = 2, where most orbits escape:
(a, L) = (3, 4) [2^(4/3) = 2.520], (2, 3) [2.828], (3, 5) [3.175], (1, 2) [4].
For each pair, theta = 2^(L/a) - delta and 2^(L/a) + delta with delta in {1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2}
(theta = p/2^20). Every start n < 10^6 is followed; since Theorem 1 puts the smallest odd member of every
(a, L)-loop below 1/delta, the counts are complete (all such loops) whenever 1/delta < 10^6.

| Test | Prediction | Pass if |
|---|---|---|
| R3 slope | log-log slope of the (a, L)-loop count against delta is -1, fitted on points with count >= 5 | within 15% for at least 80% of the pairs with >= 3 such points |
| R4 above theta_c | the same 1/delta law holds for the four resonances above 2 | slope within 15% for at least 3 of 4 |
| R5 one-sided | no (a, L)-loop just above any 2^(L/a) | none (proven; checks the code) |
| R6 constant | exploratory: how C(a, L) = count x delta depends on a and L | report only |

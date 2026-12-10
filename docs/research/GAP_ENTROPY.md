# Study T1c: the entropy deficit of prime gaps

Follow-up to study T1, experiment E12 ([TIME_ENTROPY.md](TIME_ENTROPY.md)). Paper: [docs/paper/gap-entropy](../paper/gap-entropy/) (PDF `main.pdf`). Code: `nprime/gapentropy.py` (`nprime gapentropy`), figures `nprime/paper_gapentropy.py`. Results: `docs/results/T1c_gap_entropy.json` (every gap histogram, A(g), time-stamped predictions).

## Prior work

J. C. Kerr, *The entropy deficit of prime gaps*, Zenodo, 5 Dec 2026, [doi:10.5281/zenodo.24866488](https://doi.org/10.5281/zenodo.24866488), published the same limit two days before our T1 note: κ = ln(2C₂) + Σ_{p≥3} ln((p−1)/(p−2))/(p−1) = 0.762747 nats, with a geometric reference law over all positive integers and data from 10⁶ to 10¹⁶. Our D is κ − ln 2 exactly (proved in the paper, Theorem 1). Kerr deserves the credit for the quantity. What follows is what this study adds.

## Results

| | Status |
|---|---|
| D = Σ_{p≥3} E[f_p ln f_p] = 0.069600211921971544411784792564… nats = 0.100411880584649255687150314131… bits; t_p ~ 1/(2p³); the prime 3 gives 85% | Proven (Theorem 1) |
| The Gallagher–Hardy–Littlewood model s(g)e^{−g/L} has deficit → D as L → ∞ | Proven (Theorem 2) |
| Primes: deficit → D under an explicit hypothesis on the gap law | Conditional (Theorem 3), Conjecture 1 |
| Rate: D − Δ₁(L) ≈ (0.537 ln L − 2.03)/L; still 13% short at 10³⁰, more than 1% short until x ≈ 10¹⁴⁰⁰ | Numerical |
| Three-point function A(g) = Σ_{0<m<g} 𝔖(0,m,g)/𝔖(0,g) = g − ln g + O(1) | Numerical |
| Three-point model (no fitted parameter) fits all 10 new windows: χ² = 17.9 vs 2322 for the first-order model | Numerical, predictions stored before counting |
| In Kerr's normalisation the deficit crosses κ between 10²³ and 10²⁴ and keeps falling (0.76163 at 10³⁰); the model predicts a minimum near 10⁶² | Numerical (unexpected) |

## Windows [10^k, 10^k + 10⁹)

| k | gaps | deficit (bits) | s.e. | three-point model | first-order model |
|---|---|---|---|---|---|
| 18 | 24,127,084 | 0.08511 | 0.00010 | 0.08479 | 0.08266 |
| 19 | 22,854,257 | 0.08521 | 0.00011 | 0.08514 | 0.08316 |
| 20 | 21,710,425 | 0.08549 | 0.00011 | 0.08546 | 0.08363 |
| 21 | 20,684,248 | 0.08577 | 0.00011 | 0.08577 | 0.08405 |
| 22 | 19,737,626 | 0.08611 | 0.00011 | 0.08607 | 0.08446 |
| 23 | 18,879,204 | 0.08655 | 0.00012 | 0.08635 | 0.08484 |
| 24 | 18,099,720 | 0.08664 | 0.00012 | 0.08661 | 0.08519 |
| 26 | 16,705,095 | 0.08693 | 0.00012 | 0.08711 | 0.08584 |
| 28 | 15,514,690 | 0.08754 | 0.00013 | 0.08757 | 0.08641 |
| 30 | 14,473,889 | 0.08820 | 0.00013 | 0.08798 | 0.08694 |

Method: odd integers sieved by primes < 2²⁰, survivors tested with strong BPSW (gmpy2): exact below 2⁶⁴, no known counterexample above. Cross-checked against the exact sieve at 10¹² and 10¹⁸. Converted to Kerr's normalisation, our 10⁶ and 10¹⁶ windows give his published 0.7888 and 0.7656 nats.

## Next

Prove the rate and its ln L coefficient (½?); add the second cumulant to the three-point model; joint (Markov) deficit of consecutive gaps.

## v1.1 (10 Dec 2026): the rate of approach, proved

`nprime gaprate` (nprime/gaprate.py; results docs/results/T1c_gap_rate.json). With t = 2/L and ℓ = ln(L/2):

- Z_L = 1 − (ln(2πL) − 2)/(2L) + O(L^{-3/2+ε}) (gap-weighted Montgomery–Soundararajan average).
- D − Δ₁(L) = [ℓ ln ℓ + c₁ℓ + ln(4π) ln ℓ + c₀ + c₋₁/ℓ + c₋₂/ℓ² + …]/(2L), with
  c₁ = γ − 2 − ln 2 − D = −2.185532, c₀ = 2 + R₁ + (γ − 1 − ln 2 − D) ln 4π = 0.575396,
  R₁ = γ + ln 2 + Σ_{p≥3} ln p [u + (1−u) ln(1−u)], u = 1/(p−1), = 1.5760058382; c₋₁ = 2.8636, c₋₂ = −4.1590.
- Proof: Dirichlet series of s is C₂ζ(z)ζ(1+z)G(z) (residue −1/4 at 0, G'/G(0) = ln 2); that of s ln s is the same times
  R(z) = ln(1/z) − ln 2 + R₁z + …; Selberg–Delange contour + Hankel integrals.
- Exact model (sieve of s to g = 8·10⁷) agrees: six-term ratio 1.0002 at L = 10⁶. The v1.0 fit slope 0.537 is reproduced
  and is an average of a local slope that grows like ½ ln ln L (0.50 at 10³, 0.78 at 10⁶). Leading term: ln L ln ln L/(2L).
- Primes: under Hypothesis H′ (relative corrections O((1+|ln(g/L)|+g/L)/L), which the three-point model satisfies) the
  same expansion holds up to the constant c₀.

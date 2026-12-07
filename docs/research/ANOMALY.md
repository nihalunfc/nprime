# Study A1: a pre-registered search for deviations from Hardy–Littlewood

Registered design: [ANOMALY_PREREG.md](ANOMALY_PREREG.md) (committed before any data; Amendment 1 before any registered window was opened).
Paper: [docs/paper/anomaly](../paper/anomaly/). Results: `docs/results/A1_anomaly_search.json` (registered model), `A1x_higher_order.json` (post hoc higher-order model), `A1_tables.json` (summaries).

## Data
16 windows of 10^10 integers: discovery [10^k, 10^k + 10^10) and held-out [3·10^k, 3·10^k + 10^10), k = 11..18. 4,834,016,652 primes, every one sieved exactly (`nprime/anomaly.py`, ~35 s per window on 4 cores). 100 blocks of 10^8 per window give the noise estimate. Nothing is stored; `nprime anomaly --out DIR` regenerates it.

## Registered result (316 testable statistics, BH q = 0.01, held-out replication)
| family | tests | discoveries | replicated | rms window z |
|---|---|---|---|---|
| prime pairs (0,h), h ≤ 100 | 50 | 0 | 0 | 0.93 |
| triples and quadruples | 6 | 0 | 0 | 0.93 |
| consecutive gaps 2..80 (first-order model) | 40 | 40 | 40 | 196 |
| residue transitions mod 3,4,5,7,8,10,12 (first-order) | 108 | 107 | 107 | 50 |
| pairs of consecutive gaps ≤ 24 (first-order) | 112 | 93 | 89 | 5.6 |

The Hardy–Littlewood k-tuple conjecture passes every test (twins at 10^18: 7,687,050 observed, 7,686,064 predicted). The first-order consecutive-prime model, exp(−A(g)/L) for an empty gap, fails almost everywhere.

## Post hoc: the factorial-cumulant expansion
log P(no prime inside a gap) = Σ_k (−1)^k κ_[k] / k!, with every factorial moment F_k = k!/L^k Σ_{|X|=k} S({0,g} ∪ X)/S(0,g) a finite sum of singular series (no free parameter). `nprime/anomaly_explore.py` computes orders 1–4 (conditioned on residues where needed).

| family | replicated (first order) | replicated (higher order) | rms z (first) | rms z (higher) |
|---|---|---|---|---|
| gaps (order 4) | 40 | 16 | 196 | 1.8 |
| residues (order 4) | 107 | 0 | 50 | 1.0 |
| gap pairs (order 4) | 89 | 0 | 5.6 | 0.98 |

Gap shape χ²/40 at 10^18: 11,247 (order 1), 123 (2), 4.9 (3), 2.5 (4). The remaining gap residual is a uniform 0.01–0.13% offset at small gaps (probably normalisation, since the series is cut one order earlier above g = 130).

## Largest gaps (post hoc, `nprime/anomaly_maxgaps.py`, `docs/results/A1_maxgaps.json`)
Largest gap per window vs the median predicted maximum of n draws: Cramér and the first-order model are ~80 too high on average (KS uniformity of exceedance p ≈ 1e-11); the second-order law (g ≤ 1000) is 14 too high (KS p = 0.018). Maximal-gap shortfall vs Cramér is a second-order Hardy–Littlewood effect here.

## Conclusion
Negative: no statistic in the registered family departs from Hardy–Littlewood at these heights once its consequences are computed to sufficient order. The method (inclusion–exclusion over Hardy–Littlewood tuples) is classical (Brent 1974; Odlyzko–Rubinstein–Wolf 1999; Lemke Oliver–Soundararajan 2016; Goldston–Ledoan 2012). New here: the pre-registered, multiplicity-controlled design with held-out replication, data to 3·10^18, and the observation that four orders of the exponentiated series fit the full gap shape and the last-digit biases at the noise level.

## Notes
- Out of scope: long-range gap correlations, Chebyshev races, zeta zeros (high-zero tables unreachable from the build environment).
- A coding error in the gap-pair correlation ratio (an extra factor L²; the registered formula is correct) was found from an implausible |Z| ≈ 8,000 after the first run and fixed; the results above use the registered formula.

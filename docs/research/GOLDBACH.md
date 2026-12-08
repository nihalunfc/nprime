# Study GB1: structure in Goldbach partition counts

Nihal Vellaramkallingal Sulaiman, 7 December 2026. Part of N Prime phase 7
(famous open problems, studied with data). **Nothing here proves or
disproves Goldbach's conjecture.** Every 2n checked has partitions, as
expected (the conjecture is verified to 4·10^18 by Oliveira e Silva, Herzog
and Pardi, 2014).

Pre-registration: [GOLDBACH_PREREG.md](GOLDBACH_PREREG.md), committed
(20:46 UTC) before any test was run. All numbers:
[`docs/results/GB1_goldbach.json`](../results/GB1_goldbach.json). Figures:
[`docs/figures/goldbach/`](../figures/goldbach/).

## Data

| What | Size | How | Check |
|---|---|---|---|
| G(2n) for every 2n ≤ 4·10^8 | 2·10^8 values | one FFT of the odd-prime indicator, rounded (max FFT error 2·10^-9) | 3,038 values vs direct count: 0 mismatches; G(100)=6, G(1000)=28, G(10^6)=5402 |
| Exact windows of 8,388,608 consecutive 2n at 10^9 and 10^10 | 1.7·10^7 values | blocked FFT (`goldbach_window`), 61 and 598 blocks; 10^10 took 20 min on 4 cores | the same code reproduces the table exactly (unit test) |
| Minimal prime p_min(2n) for every 2n ≤ 4·10^8 | 2·10^8 values | Numba scan | all 32 records match OEIS A025018/A025019 |
| Sieved random model ("sieved Cramér"): odd n coprime to 3…z, kept with probability ∏ l/(l−1) · 2/ln n | to 2·10^8 | one draw + exact expectation, both by FFT | |

Prediction everywhere: HL(2n) = C2 · S(2n) · ∫₂^{2n−2} dt / (ln t · ln(2n−t)),
S(2n) = ∏_{p | n, p > 2} (p−1)/(p−2) (Hardy–Littlewood 1923, integral form).

## Results against the pre-registered tests

| Test | Outcome | Label |
|---|---|---|
| T1 mean ratio G/HL → 1 | **PASS.** Decade means 0.98727, 0.99622, 0.99887, 0.99965, 0.99985 (10^4…4·10^8); 0.999936 at 10^9, 0.999989 at 10^10 | Known (replication) |
| T2 fluctuations are sub-Poissonian (F < 0.95) | **PASS for the primes:** F = 0.20 (10^5) rising slowly to 0.34 (10^10). **Null calibration FAILED as registered:** the random model gives F ≈ 0.45–0.89, not ≈ 1 (reason below). Primes still sit at about half the model's value at every height. | New measurement (not found in the literature searched) |
| T2b (added after T2, so exploratory) partial counts p ≤ y | F falls linearly in u = ln y / ln 2n: **F ≈ 0.855 − 0.569 u** (rms 0.021), same slope at 10^7, 10^8, 10^9 (slope·ln X = −0.58, −0.54, −0.58). Random model: flat, 0.65–0.89. | New empirical law (exploratory, not pre-registered) |
| T3 neighbour correlation ρ(h) ∝ S₂(2h) − 1 | **PASS.** Pearson r = 0.94–0.97 in all 14 windows above 3·10^5 (0.963 at 10^9, 0.969 at 10^10), intercept ≈ 0 as predicted. Amplitude β varies 0.03–0.16 between windows and is not understood. Sharper test (lags with a prime factor > 13) underpowered: not decided. | Derived from the HL k-tuple heuristic; first numerical test we found |
| T4 minimal prime | (a) **PASS**, all 32 records ≤ 4·10^8 match OEIS. (b) An independence model with local factors for primes ≤ 97 matches the tail of p_min at 2n ≈ 10^8 to within 1–9% down to 10^-4 and the mean to 0.4% (32.72 vs 32.59). | Negative result: no structure beyond local independence |
| T5 partition-position entropy | Deficit is at noise level. KL(data‖HL density) / multinomial noise ≈ 0.6 at every height 10^5…4·10^8: positions are also sub-Poissonian, less strongly than totals. | Negative for "extra structure", consistent with T2 |

### Why the random model does not give F = 1

In one draw of a random model, G(2n) − E(2n) has a part linear in the
model's own fluctuations, Σ_p w(2n−p)(a_p − w_p). It changes slowly with n and
the trend fit in each window removes most of it, so the across-n Fano factor of
one draw is below the ensemble value (≈ (1 − w)², w ≈ 0.16–0.3). Deeper sieving
(primes ≤ 3, 7, 13, 31, 97) moves it only from 0.69 to 0.58 at 10^8. The real
primes (0.31 there) are far below every model tried, and the partial-count
curve shows why: the cancellation grows with the length of the sum, which the
models do not do.

## A Hardy–Littlewood derivation (added 6 PM ET, partial)

`nprime/goldbach_theory.py` computes, with no fitted parameter, what the
Hardy–Littlewood local densities predict for the same estimator: actual
primes p ≤ y fixed, 2n random over residues, q = 2n − p prime with HL local
densities, pairs (q, q') with the two-point densities, averaged over 2n mod
every odd prime (formula in the module docstring and paper §3.4; local factors
checked by exact enumeration mod 15015).

Result over all 41 measured (y, X) points: F_HL < 1 and falls linearly in
ln y, so sub-Poissonian counts and the shape of the u-law follow from HL local
structure. But (1 − F_HL)/(1 − F_measured) = 0.488 ± 0.020 (range 0.43–0.53),
no systematic trend. F_HL alone misses by rms 0.27; 1 − 2(1 − F_HL) fits to rms
0.025. **The missing factor 2 was found on 8 December: see the next section.**
Script: `goldbach_scripts/theory_run.py`; numbers under `HL_theory` in the JSON;
figure `gb07_theory.png`.

## The factor of two, resolved (v1.2, 8 December 2026)

**The missing factor of two is the Hardy–Littlewood local factor of the prime 2.**
q = 2n − p is always odd, and an odd number near x is prime with probability
2/ln x, not 1/ln x. The v1.1 calculation included the local factors of every
odd prime but used 1/ln q. Every term of (P − 2AB + A²)/A is homogeneous of
degree one in that density, so the drop 1 − F_HL came out exactly half size at
every (X, y), which is the 0.488 ± 0.020 ratio. With the factor restored
(`predicted_fano(..., parity=True)`, now the default):

| Height X | χ²/n | rms | mean (1−F_HL)/(1−F) | slope in u, data / HL |
|---|---|---|---|---|
| 10^8 | 5.8 | 0.026 | 1.04 | −0.44 / −0.574 |
| 10^10 | 0.24 | 0.004 | 1.00 | −0.574 / −0.574 |
| 10^12 | 0.29 | 0.004 | 0.99 | −0.596 / −0.574 |
| 10^14 | 1.6 | 0.018 | 1.05 | −0.42 / −0.574 |

Exact partial counts G_y, windows of 2^23 consecutive 2n, ten y from 10^3 to
10^6, one global scale (no trend removal), errors from 16 chunks
(`goldbach_scripts/parity_run.py`). 10^12 and 10^14 are out of sample. Without
the parity factor the ratio on the same 40 points is 0.51. At 10^8 the window
is 17% of the height, so the global scale misses the drift of ln 2n.

* **Independent derivation.** `predicted_fano_sieved` redoes the algebra for
  the z-sieved local model, prime by prime; with all odd primes it equals the
  corrected formula to < 10^-3, and for z = 13 and 1000 it matches Monte Carlo
  draws of that model through the same estimator (`sieve_check.py`, unit test).
* **The u-law is derived.** The HL slope in u = ln y / ln 2n is 0.574 at every
  height, against the empirical κ = 0.569 of v1.0. No closed form yet.
* **Alternatives ruled out.** Ordered pairs: G_y counts each p ≤ y once, and
  doubling the pair sum instead gives F = 6 to 4000. Montgomery–Soundararajan
  pair sum: it is the mechanism of the shape and was already in v1.1.
  Second-order HL terms: 1/ln q varies by < 10^-3 across the sums; no residual
  left at 10^10 and 10^12.
* **Residue memory.** The factor is e^{r_2}, r_2 = ln(2/1) = ln 2, the q = 2
  member of the residue-memory family r_q = ln(q/(q−1)) of the flagship paper
  Q1 (whose budget sums odd q). The odd members were already in v1.1; only
  q = 2 was missing.
* **Estimator.** The v1.0–v1.1 trend fit in blocks of 1.3·10^5 values of n
  removes the slowly varying part of G_y when y is longer than a block, so F
  is biased low there (10^12, y = 10^6: 0.620 with one block, 0.584 with 16,
  0.565 with 64; HL 0.626; `block_bias.py`). This is the residual large-y gap
  of the v1.1 table and part of why random models stayed below 1.

Conclusion: the sub-Poissonian Goldbach counts are a consequence of the
Hardy–Littlewood conjecture (one- and two-point local densities), not of
structure beyond it. Numbers under `HL_parity_v12` in the JSON; figure
`gb08_parity.png`. Paper v1.2.

## What this means

* The comet's spread is not counting noise. After dividing out the
  Hardy–Littlewood prediction, G(2n) varies about 3 times less (in variance)
  than independent pairs would. This is the Goldbach analogue of
  Montgomery–Soundararajan's result that primes in short intervals vary less
  than Cramér's model says, but with a different slope (0.57 instead of 1 in
  their normalisation).
* What is left over is organised: the residuals of 2n and 2n + 2h are
  correlated exactly where the twin-type singular series of the shift 2h is
  above average.
* The smallest Goldbach prime shows nothing beyond local independence. That
  is a useful negative result: the structure lives in the bulk of the sum,
  not at its start.

## Limitations

* Heights only to 10^10 (exact). F still drifts upward (0.30 → 0.34 from
  10^8 to 10^10); fits of the form a + b/ln x leave the limit open (a ≈ 0.47).
* The u-law is exploratory (registered after T2 was seen) and fitted on three
  heights only.
* The Hardy–Littlewood derivation gives half of the measured drop; no theory yet derives the full 0.57 or 0.855.

## Reproduce

Scripts in [`goldbach_scripts/`](goldbach_scripts/) (run from a scratch
directory; nothing is written to the repo). Order: `run_table.py 4e8`,
`analyse.py` (HL table), `rand.py`, `win.py`, `analyse3.py`, `t4.py`, `t5.py`,
`fy.py 1e7`, `fy.py 1e8`, `fy.py 1e9 2.5e8`, `fy_rand.py 1e8`, `final.py`, then
`python -m nprime.goldbach_figs GB1_goldbach.json OUTDIR G_4e8.npy HL_4e8.npy`.
Peak memory ~10 GB; the whole study takes about 40 minutes on 4 cores.

## Literature checked

Hardy & Littlewood (1923); Oliveira e Silva, Herzog & Pardi (Math. Comp. 2014);
Granville, van de Lune & te Riele (1989) on p_min; Fujii (1991) and Goldston &
Suriajaya (2022) on averages of Goldbach counts; Friedlander & Goldston (1997)
and Goldston, Ziegler Hunts & Ngotiaoco (2017) on singular-series averages;
Montgomery & Soundararajan (2004) on primes in short intervals; Wang Liang et al.
(2006) on comet self-similarity; Gaudin (Zenodo 2026, records 24415948/24416235)
on correlations of the singular-series values; arXiv 2510.21870 and Bahboui
(Preprints 2026) on minimal primes. None of these reports the Fano factor of
G(2n) around HL, the partial-count law, or the residual neighbour correlation.
That is a statement about this search, not a guarantee.

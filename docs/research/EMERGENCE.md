# Emergence: at what group size does a new collective behaviour appear?

N Prime side study, 7 December 2026. Nihal Sulaiman, Principal Investigator.
Code: `nprime emergence --out DIR` (`nprime/emergence.py`, figures in `nprime/emergence_figs.py`).
Full run about 25 minutes on 4 cores; `--quick` about 15 seconds. Every run is seeded.
Numbers: [`docs/results/emergence/results.json`](../results/emergence/results.json); raw curves
[`raw.json`](../results/emergence/raw.json) (rebuild the figures with `nprime emergence --raw raw.json --out DIR`).

## The question

Many things only happen in crowds: a giant connected cluster, fireflies flashing together, a
craze that sweeps a town, a bell curve in the primes. Nobody can say in general *how big* the
crowd must be, or *what starting conditions* switch the behaviour on. This study takes four
systems where the answer can be measured exactly, measures it the same way in each, and looks
for one rule.

| System | What emerges | Control knob | Kind |
|---|---|---|---|
| E1 Percolation (Erdős–Rényi graph) | one giant cluster | average links per node c, threshold 1 | gradual (continuous) |
| E2 Synchronisation (Kuramoto) | oscillators in step | coupling K, threshold K_c = 2√(2π)/π ≈ 1.596 | gradual (continuous) |
| E3 Cascades (Watts threshold model, φ = 0.18) | a craze that reaches most people | average friends z, and the seed group | sudden (discontinuous) |
| E4 Erdős–Kac (number theory) | the bell curve of ω(n), the number of distinct prime factors | size of the numbers x | a statistical law |

![Three panels of 260 dots with 0.6, 1 and 2 random links per dot; the biggest connected group (orange) grows from 8 to 24 to 213 dots](../figures/emergence/e01_clusters.jpg)

![Largest-cluster share against links per dot for N = 100 to 10^7: the curves sharpen into a corner at c = 1](../figures/emergence/e02_percolation.jpg)

## One yardstick: the twin test

![Heat maps of the twin ratio over group size and distance to the threshold, with the onset line N*](../figures/emergence/e04_twin_test.jpg)

A finite group never has a perfectly sharp switch. So we build two groups of the same size N,
one a distance ε *above* the threshold and one the same distance *below*, and ask when the
one above is clearly more ordered: **N\*(ε) = the smallest N at which the order parameter above
is 4× the order parameter below** (2× is also reported in `results.json`; it changes the
constant, not the exponent). Order parameters: share of nodes in the largest cluster (E1),
the Kuramoto order parameter r averaged over time (E2).

## Results

### 1. Gradual emergence follows a power law in the distance to the threshold

| System | measured ν̄ in N\* ≈ C ε^(−ν̄) | prediction 2β + γ | points |
|---|---|---|---|
| Percolation, N = 10² to 10⁷ (ε ≤ 0.1) | **2.91 ± 0.05** (C ≈ 1.7) | 3 | 9 |
| Kuramoto, random frequencies, N = 50 to 12,800 | **2.05 ± 0.05** (C ≈ 8.2) | 2 | 6 |

β says how fast order grows past the threshold in an infinite crowd (order ∝ ε^β) and γ how
strongly an infinite crowd responds near it. Both are textbook mean-field values (percolation
β = γ = 1; Kuramoto β = ½, γ = 1). The rule ν̄ = 2β + γ is the mean-field hyperscaling /
Ginzburg relation, so it is **established**, not new; what this study adds is an operational
test (the twin test) that measures it directly and the same way across systems.

![Log-log plot of N* against epsilon: straight lines with slopes 2.91 (clusters) and 2.05 (fireflies)](../figures/emergence/e05_rule.jpg)

In words: halve the distance to the tipping point and you need 2^ν̄ more members, 8× for
clusters and 4× for random oscillators. At ε = 0.1 a giant cluster needs about 1,900 nodes;
at ε = 0.01 about 1.4 million.

Caveat (stated, not hidden): for random-frequency Kuramoto the literature value at the
critical point itself is ν̄ = 5/2 (Hong, Chaté, Park, Tang 2007), because sample-to-sample
frequency disorder dominates there. Our ε range (0.05 to 0.5) is in the noise-dominated regime
where 2 is expected; we do not resolve the crossover to 5/2.

### 2. Starting conditions I: how differences are handed out changes the exponent itself

Same bell curve of natural frequencies, filled four ways: random draws, evenly spaced quantiles
("planned"), golden-ratio (Weyl) spacing, and spacing from frac(√p) over the first N primes.

| Layout | ν̄ (twin test, 2×) | N\* near ε ≈ 0.045 | unevenness: discrepancy D\*_N shrinks like |
|---|---|---|---|
| random draws | 2.01 ± 0.11 | about 690 (ε = 0.05) | N^−0.49 (theory N^−½) |
| frac(√p), first N primes | 1.74 ± 0.08 | 349 | N^−0.56 |
| golden-ratio spacing | 1.33 ± 0.03 | 71 | N^−0.91 (theory log N / N) |
| evenly spaced | 1.26 ± 0.06 | 42 | 1/(2N), the minimum |

Deterministic layouts were run separately (`kuramoto_det`: N = 6 to 6,400, ε = 0.01 to 0.5).
With the stricter 4× criterion their exponents drift (0.9 to 1.2), so for them the 2× column is
the cleaner number; evenly spaced 1.26 ± 0.06 agrees with the published 5/4.

![Left: N* against epsilon for four layouts. Right: discrepancy of each layout against N](../figures/emergence/e09_layouts.jpg)

Planned and golden-ratio populations reach the ordered side almost immediately (their r above
threshold is at the infinite-crowd value already at N = 50), so the size needed is set only by
how fast the below-threshold twin quiets down. Literature for evenly spaced frequencies:
ν̄ = 5/4 (Hong, Chaté, Tang, Park 2015; Ottino-Löffler and Strogatz 2016).

### 3. Starting conditions II: gradual emergence forgets where it started

Kuramoto, N = 2,000, 21 couplings from 0.6 K_c to 1.6 K_c: starting scattered or starting all
in step gives the same final order to within **0.005**. Gradual (continuous) emergence has no
memory of its initial state; only N and the distance to the threshold matter.

### 4. Sudden emergence needs a push, not a crowd

Watts cascades on random networks, threshold φ = 0.18, N = 10³ to 10⁶:

* With **one** seed person, global cascades happen only inside a window of
  **z ≈ 1.5 to 5.5** friends, with probability up to 0.9, and the window is the same for
  N = 10⁵ and 10⁶. Group size does not help.
* Outside the window a **critical mass** is needed: **0.7%** of people at z = 8,
  **2.2%** at z = 11, **3.2%** at z = 14, the same for every N from 10³ to 10⁶. Larger N only makes
  the switch sharper (at N = 10⁶ it goes from 3% joining to 100% between two seed sizes).

![Cascade window, critical mass for four group sizes, and the Kuramoto memory test](../figures/emergence/e07_cascades.jpg)

So the two kinds of emergence answer the question differently: gradual ones ask "how many?",
sudden ones ask "how big a push?".

### 5. Emergence in the primes: Erdős–Kac

Erdős–Kac (1940, **proven**): ω(n) for n near x becomes normal with mean and variance log log x.
Rényi–Turán (**proven**): the distance to the bell curve shrinks like 1/√(log log x).

Measured on windows of 2,000,000 consecutive integers at 10³, 10⁴, …, 10¹⁸ (every integer
factored exactly by a segmented sieve with primes to 10⁹):

* the largest gap between the real distribution and the bell curve falls only from **0.17 to 0.124**
  over fifteen orders of magnitude;
* at 10¹⁸ the mean of ω is **4.00** and the variance **1.97**, against the theorem's 3.72 and 3.72;
* the refined Sathe–Selberg law (**established**) fits about 2.5× better (gap 0.05).

![Histograms of omega(n) near 10^4, 10^10, 10^18 against the bell curve, and the distance to the bell curve against log log x](../figures/emergence/e08_erdos_kac.jpg)

Extrapolating the proven 1/√(log log x) shape with its constant fitted on our data (a ≈ 0.24),
the gap reaches 5% only near **x ≈ 10^(10^10)** and 1% near **10^(10^250)**. This is an
extrapolation (label: **established rate, fitted constant**). It is the clearest example we
know of a proven emergent law whose emergence scale is beyond any physical count.

## The general rule, as far as the data go

1. **Decide which kind of emergence it is.** If the order grows smoothly from zero past the
   threshold (continuous), it is a size question. If it jumps (discontinuous, bistable), it is a
   push question.
2. **Continuous:** N\* ≈ C · ε^−(2β+γ). β and γ are read off the infinite-crowd behaviour, so the
   onset size can be predicted *before* simulating any finite group. The starting state is
   forgotten.
3. **Discontinuous:** the seed fraction ρ\* sets onset and is independent of N; N only sharpens
   the switch.
4. **Heterogeneity layout counts as an initial condition.** Spreading the members' differences
   evenly (planned or golden-ratio) lowers the exponent and cuts the size needed by about 10× to 16×
   near the threshold; random differences cost the most, and the ranking follows unevenness
   (discrepancy).

## What is new, what is not

| Finding | Status |
|---|---|
| ν̄ = 2β + γ for mean-field transitions | established theory; measured here with one test |
| Kuramoto exponents for random / regular frequencies | established (5/2, 5/4 at criticality; 2 in our range as predicted) |
| Watts window and critical mass | established model; the N-independence of ρ\* is measured here |
| Twin test as a common operational definition of onset size | our method; not claimed as a discovery |
| √prime spacing behaves like random draws, not like a well-spread sequence | empirical (this study); the explanation is a hypothesis |
| Erdős–Kac emergence scale ≈ 10^(10^10) for 5% | our extrapolation of a proven rate |

**Flag for the PI:** nothing here is a new law of nature. The most unexpected result is
that a layout built from the primes, frac(√p), behaves much closer to random draws than to a
well-spread sequence. Its unevenness shrinks like N^−0.56 (random N^−0.49, golden N^−0.91), and it
needs about 5× more members than golden-ratio spacing at the same distance from the threshold. Across
all four layouts, the order by unevenness is exactly the order by group size needed
(ν̄ 2.01 > 1.74 > 1.33 > 1.26).

**Hypothesis H-E1 (speculative):** in crowds of different individuals, the size at which
synchrony emerges is set by the discrepancy (unevenness) of how the differences are spread, not by
their spread alone. Next test: more layouts (Halton, Sobol, frac(n√2), frac(√n), frac(p·φ)) and a
fit of ν̄ against the discrepancy exponent. Where primes enter (labelled): equidistribution of
frac(√p) is a known theorem; its measured discrepancy exponent here is empirical.

## Update: controlled test of H-E1 (7 December 2026)

`nprime he1` fixes the spread by hand (sample sd exactly 1) and varies only the layout, over 13 layouts:
random, block-jittered (b = N^0.75, N^0.5, N^0.25), stratified, evenly spaced, frac(iφ), frac(i√2), van der Corput
base 2 and 3 (1-D Sobol and Halton), frac(√n), frac(√p), frac(pφ). Results ([`docs/results/he1/results.json`](../results/he1/results.json)):

* ν̄ ranges from 1.15 to 1.95 and tracks 1/δ_D (Pearson 0.90 over all 13; 0.98 over the 10 constructed layouts); ν̄ ≈ 1/δ_D holds to within 0.17 on average.
* At ε = 0.126, evenly spaced populations need 5.0× fewer members than random ones; Weyl, van der Corput and stratified need 3.6–4.6× fewer.
* The assumed mechanism (disordered twin decaying as N^−δ_D) is not what the data show. frac(√n) has the random discrepancy exponent but ν̄ = 1.45, so local evenness also counts.
* Prime layouts: frac(√p) gives 1.84 and frac(pφ) gives 1.73, both close to random.

Write-up: the paper in [`docs/paper/emergence/`](../paper/emergence/).

## Related N Prime results

* [EMERGENCE_REAL.md](EMERGENCE_REAL.md): the rule tested on real data (fireflies, neurons, adoption, power grids),
  with a floor correction for systems whose disordered side keeps some order.

* [RAMANUJAN.md](RAMANUJAN.md) U2: the Vershik limit shape of random partitions approaches its limit as
  n^−0.24 (theory n^−1/4), another emergent law with a measurable onset power.
* [TIME_ENTROPY.md](TIME_ENTROPY.md) E10: exact binomial and Ising checks that fluctuations shrink like 1/√N
  and that there is no single universal N; this study's answer is the same in spirit: the onset size is
  universal only once you fix the distance to the threshold, and then it follows 2β + γ.

## References

* Bollobás (1984), Łuczak (1990): the Erdős–Rényi critical window of width n^(−1/3).
* Hong, Chaté, Park, Tang, PRL 99, 184101 (2007): Kuramoto ν̄ = 5/2 for random frequencies.
* Hong, Chaté, Tang, Park, PRE 92, 022122 (2015): ν̄ = 5/4 for regular frequencies.
* Ottino-Löffler, Strogatz, PRE 93, 062220 (2016): Kuramoto with uniformly spaced frequencies.
* Watts, PNAS 99, 5766 (2002): a simple model of global cascades on random networks.
* Erdős, Kac, Amer. J. Math. 62 (1940); Rényi, Turán, Acta Arith. 4 (1958); Sathe (1953), Selberg (1954).

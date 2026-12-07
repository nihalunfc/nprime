# Study T1: time, entropy, structure and observation

**Questions (nihal, 7 Dec 2026).** How is time related to entropy? How is entropy related to the structure or organisation of matter? How does structure relate to position, movement, time and observation? Why does observation affect the quantum world, what are its limits, and how can we know anything below them? At what scale does emergent behaviour appear? Where, honestly, do the primes enter?

**Command.** `nprime arrow --out arrow/` (about 2.5 min on 4 cores; `--quick` stops the prime windows at 10¹⁰). Writes figures `te01`–`te11`, `te02_cat_map.gif` and `results.json`. Copy of the numbers: [`docs/results/T1_time_entropy.json`](../results/T1_time_entropy.json); the prime figures are in [`docs/figures/arrow/`](../figures/arrow/). Web page with every figure explained for a school student: nihalsulaiman.com/n-prime/time-entropy/.

Labels used: **Proven** (theorem, or exact within the model), **Established physics**, **Model**, **Conjecture**, **Speculative**.

## Experiments and results

| | Experiment | Method | Result | Label |
|---|---|---|---|---|
| E1 | Arrow of time in a box | 144 soft discs, bit-reversible integer leapfrog (Levesque–Verlet 1993), coarse entropy on 6×6 cells | Exact velocity reversal at t = 10, 20, 30 returns with **0** integer-unit error. A 1-unit nudge (2.4 × 10⁻⁷ diameters) gives mean misses 0.22, 4.7, 8.1 diameters. Lyapunov exponent 1.695 per time unit: undoing t units needs ≈ 0.74 t extra decimal digits | Established |
| E2 | Recurrence | Arnold cat map on 101 × 101 | Picture back exactly after 25 steps; coarse entropy 0.41 → 0.66 → 0.41 bits/pixel | Proven |
| E3 | Recurrence time vs prime p | period of [[2,1],[1,1]] mod p for 429 primes < 3000 | 0 exceptions to: T ∣ p − 1 if p ≡ ±1 (mod 5), T ∣ p + 1 if p ≡ ±2 (Wall 1960, Dyson–Falk 1992). 199 → 11, 1009 → 63, 1597 → 34, 257 → 258 | Proven |
| E4 | Fluctuation theorems | overdamped bead in a moving harmonic trap, 200,000 runs per drag time | negative-work fraction 7.7%, 9.9%, 15.7%, 26.3%; ⟨e^−W⟩ = 1.04 ± 0.06, 0.98 ± 0.03, 1.001 ± 0.014, 1.006 ± 0.005; Crooks slope 0.999; mean work matches the exact formula | Proven / Established |
| E5 | Order vs entropy | 2D Ising 64 × 64, Metropolis, thermodynamic integration | MC entropy within 0.015 nats/spin of Onsager's exact result; zlib size of a snapshot tracks it from above | Proven |
| E6 | Entropy budget of ordering | cooling T = 5 → 1.2 through k baths (exact Onsager values) | system −0.638 nats/spin; total +0.662, +0.335, +0.062, +0.005 for k = 1, 3, 10, 100 | Established |
| E7 | Observer resolution | same gas, grids 2×2 … 48×48; Sackur–Tetrode for argon | finest observer sees constant entropy (Liouville); argon 154.846 J/(mol·K) vs CODATA 154.846 ± 0.003 | Established |
| E8 | Decoherence, quantum Darwinism | qubit + n partners, pure dephasing (exact) | best coherence revival after t = 10: 1.00, 0.995, 0.67, 0.17, 0.00 for n = 1, 2, 4, 8, 32; 90% of 1 bit from 10 of 50 (faint records) or 2 of 50 (clear) | Established |
| E9 | Limits of measurement | V² + D² ≤ 1; visibility after N hits; weak measurement of ⟨σz⟩ = 0.6 | estimates 0.601, 0.603, 0.585 ± 0.011 (noise 0.1, 1, 5) keeping 0%, 61%, 98% coherence per shot | Established |
| E10 | Emergence with N | exact binomial; Ising L = 4 … 32 | P(≥10% imbalance): 0.75 (N = 10), 0.057 (100), 2.7 × 10⁻¹⁰ (1000), 3.5 × 10⁻¹⁹ (2000); transition sharpens with L | Proven |
| E11 | Primon gas | mpmath ζ(β), Monte Carlo with geometric occupations of all primes < 10⁶ | E·(β − 1) = 0.9885 at β = 1.02 (→ 1); at β = 2 MC energy 0.5717 vs −ζ′/ζ = 0.5700; P(n) for n ≤ 40 within 0.002 | Proven / Model |
| E12 | Entropy of prime gaps | exact window sieve `windows.window`, [10^k, 10^k + min(10^k, 10⁹)), k = 4 … 18 | see below | Conjecture |

## E12 in detail: a gap-information constant

For each window we compute the Shannon entropy *H* of the gap distribution and compare it with two models whose mean gap is fitted to the real one: (C) a geometric distribution on even gaps (Cramér-like, no structure) and (HL) the same weighted by the Hardy–Littlewood singular-series factor ∏_{p | g, p > 2} (p − 1)/(p − 2).

| x | gaps | H actual | H random | H HL | random − actual | random − HL |
|---|---|---|---|---|---|---|
| 10⁶ | 70,434 | 4.0802 | 4.1635 | 4.0929 | 0.0833 | 0.0706 |
| 10⁹ | 47,374,752 | 4.6679 | 4.7508 | 4.6755 | 0.0828 | 0.0755 |
| 10¹² | 36,190,990 | 5.0944 | 5.1775 | 5.0990 | 0.0832 | 0.0785 |
| 10¹⁵ | 28,946,420 | 5.4266 | 5.5106 | 5.4297 | 0.0840 | 0.0809 |
| 10¹⁸ | 24,127,084 | 5.6954 | 5.7805 | 5.6979 | 0.0851 | 0.0827 |

(All 15 rows in the JSON.)

**Limit.** As x → ∞ the exponential envelope flattens and the HL entropy deficit tends to the mean of s log₂ s over even g, where s is the singular-series factor normalised to mean 1. Writing s = ∏_p f_p with f_p = p/(p − 1) if p ∣ g and f_p = p(p − 2)/(p − 1)² otherwise (each with mean 1 over g, independent across p in the limit), the mean of s log s is Σ_p E[f_p log f_p]:

D = Σ_{p ≥ 3} [ (1/(p−1)) log₂(p/(p−1)) + ((p−2)/(p−1)) log₂(p(p−2)/(p−1)²) ] = **0.100411881 bits** (0.069600212 nats)

using all primes < 10⁸ (`hl_gap_information`; the tail is below 10⁻⁹). A brute-force average of s log₂ s over even g ≤ 2 × 10⁷ gives 0.10041, agreeing. Terms decay like 1/(2p³).

**Status (updated 7 Dec 2026).** The same limit was published two days earlier by J. C. Kerr, "The entropy deficit of prime gaps" (Zenodo, 5 Dec 2026, [doi:10.5281/zenodo.24866488](https://doi.org/10.5281/zenodo.24866488)), in the all-integer normalisation: his κ = 0.762747 nats equals D + ln 2 exactly. Credit for the quantity goes to Kerr. The follow-up study T1c ([GAP_ENTROPY.md](GAP_ENTROPY.md), [paper](../paper/gap-entropy/)) proves the limit for the Hardy–Littlewood model, gives a conditional theorem for the primes, explains the slow approach and extends the data to 10³⁰.

**Unexpected.** The measured deficit is flat at 0.0828–0.0833 bits from 10⁶ to 10¹² while the HL prediction rises, then grows to 0.0851 at 10¹⁸ with the HL residual falling from 0.0127 to 0.0024. Consistent with slow (≈ 1/ln x) convergence to D, not a proof.

**Last digits.** 2 − H(next last digit | last digit) falls from 0.119 bits (10⁴) to 0.0076 bits (10¹⁸); same-digit fraction rises from 0.125 to 0.211 (Lemke Oliver–Soundararajan 2016).

## Answers in brief

- **Time ↔ entropy.** Reversible microscopic laws + low-entropy initial state (Past Hypothesis; established that it was low, why is open) + coarse observation + chaos (E1, E10). Recurrence exists (E2) but takes ~2^N steps.
- **Entropy ↔ structure.** Structure = fewer accessible microstates = lower entropy = more compressible (E5); it forms when it lowers F = E − TS and is paid for by entropy exported (E6, Landauer, Schrödinger).
- **Structure ↔ position, movement, time, observation.** Entropy counts phase-space (position × momentum) cells at the observer's resolution, floored by h (E7); chaos moves structure into finer scales over time (E1).
- **Quantum observation.** Any record-making interaction decoheres (E8); no humans needed, which is why it has always happened. Limits: complementarity, uncertainty, standard/Heisenberg limits; knowledge below them comes from ensembles, weak and interaction-free measurement, and Bell-type exclusions (E9). The single-outcome question is interpretation.
- **Emergence.** No universal threshold; sharpness grows smoothly with N, fluctuations ~1/√N (E10).
- **Primes.** Primon gas (model), cat-map recurrence (theorem), gap entropy and D (conjecture-based; D found first by Kerr 2026).

## Sources

See the web page for the full list (Boltzmann 1877 to Cassettari–Mussardo–Trombettoni 2023). Key ones for the code: Levesque & Verlet 1993 (J. Stat. Phys. 72, 519); Wall 1960 (Amer. Math. Monthly 67, 525); Dyson & Falk 1992 (Amer. Math. Monthly 99, 603); Jarzynski 1997; Crooks 1999; Onsager 1944; Sackur 1911, Tetrode 1912, CODATA key values; Zurek 2003 (Rev. Mod. Phys. 75, 715); Julia 1990; Spector 1990 (Commun. Math. Phys. 127, 239); Bost & Connes 1995; Hardy & Littlewood 1923; Lemke Oliver & Soundararajan 2016 (PNAS 113, E4446).

# Phase 6: constants and primes

Phase 6 was added to the proposal in v1.1 (6 Dec 2026). It is a separate research line that runs alongside phases 2–5, so its number marks when it was added, not an order of work.

**Question (nihal, 6 Dec 2026).** The universal constants are universal only under stated conditions. Map how the mathematical and physical constants interact where they meet, try every combination of one or more of them, and see whether the primes take part in any of the connections.

**Command.** `nprime constants --out constants/` (about 15 s; `--quick` for a smaller run). Writes `results.json`, `results.md` and figures `c01`–`c07`. A copy of the outputs is in [`docs/results/P6_constants.md`](../results/P6_constants.md) and [`docs/figures/constants/`](../figures/constants/).

## Three kinds of evidence, never mixed

| Kind | What counts | How it is checked here |
|---|---|---|
| Proven link | a theorem | the theorem's product or sum over primes is computed to 10⁸ and must converge |
| Physical law | a definition or a calculation that holds under stated conditions | computed from CODATA 2022 / PDG 2024 values and compared with measurement |
| Candidate | a formula that happens to match | scored against 20,000 random look-alike numbers, then Holm-corrected over all 123 tests |

## Method of the formula search

- **Targets (21):** 11 measured dimensionless physical constants (α⁻¹, μ = mₚ/mₑ, mμ/mₑ, mτ/mₑ, mₙ/mₚ, gₚ, m_W/m_Z, m_H/m_Z, sin²θ_W, α_s, aₑ), Feigenbaum δ, five prime-defined constants (C₂, Artin A, Landau–Ramanujan K, Meissel–Mertens M, 1/K²), ζ(3), γ, and two positive controls with known closed forms: ζ(2) = π²/6, ζ(4) = π⁴/90.
- **Formulas:** every monomial (p/q)·∏ bᵢ^eᵢ with p, q ≤ 12 and six alphabets: π alone (|e| ≤ 8), π, e (≤ 5), π, e, φ (≤ 4), π, e, φ, γ, √2, √3 (≤ 3, 10.7 million formulas), π, ζ(3), ln 2, γ (≤ 3), and products of the primes 2–13 alone (|e| ≤ 6, 4.8 million). A constant is never tested against an alphabet that contains itself.
- **Score:** best relative error, floored at the measurement uncertainty (a fit closer than we know the value means nothing). The p-value is the share of 20,000 random numbers drawn log-uniformly within ±½ decade of the target that get a fit at least as close (analytic Poisson estimate when fewer than 10 random numbers do). Holm correction across all 123 tests.

## Results

1. **Every proven link through the primes checks out numerically.** At x = 10⁸: Euler product → π²/6 (rel. error 5 × 10⁻¹⁰), → ζ(3) (2 × 10⁻¹³), → Catalan's G (2 × 10⁻¹⁴); ∏(1 − χ₄(p)/p)⁻¹ → π/4 (7 × 10⁻⁶); Mertens ln x·∏(1 − 1/p) → e^−γ (4 × 10⁻⁶); Σ1/p − ln ln x → M (2 × 10⁻⁵); primorial^(1/x) → e (1 × 10⁻⁴, the slowest, as the PNT error term predicts). Squarefree density at 10⁷ = 0.6079291 vs 6/π² = 0.6079271. Lucas's law p | F(p − (5|p)) (the golden ratio's link to primes) holds for all 2,260 primes below 20,000.
2. **The formula search finds only what is already proven.** 5 of 123 tests survive correction, and all five are ζ(2) = π²/6. No physical constant has a formula that beats random numbers. Before correction, 5 tests (α⁻¹, μ twice, aₑ, C₂) had p < 0.05, against about 5.9 expected by chance alone: this is exactly the false-positive rate numerology lives on. ζ(4) = π⁴/90 is missed because 90 > 12: a search can only find what its alphabet can say.
3. **Famous numerology fails the measurement, not only the statistics.** Lenz's μ = 6π⁵ (1951) is off by 1.9 × 10⁻⁵, which is 1.1 million standard deviations of today's measurement; Wyler's α formula (1969) is 4,000σ off; Eddington's 137 is 1.7 million σ off.
4. **Where primes genuinely reach physics: QED.** The electron's anomaly aₑ is a power series in α/π whose coefficients contain π², ln 2 and ζ(3) at two loops, and ζ(3), ζ(5), Li₄(½) at three. ζ(3) is an Euler product over the primes. The series (to five loops plus μ, τ, hadronic and weak terms) reproduces CODATA's aₑ to 0.2σ. Caveat: CODATA 2022's α is itself fitted partly from aₑ, so this is a consistency check, not an independent test.
5. **"Universal" constants change with conditions.** 1/α is 137.036 at low energy and 127.95 at the Z mass (leading-log running here gives 128.4). The three Standard Model couplings run towards each other but at their closest (10^14.4 GeV) are still 3.7 apart in 1/α at one loop, so they do not unify without new physics. Any formula for "137" ignores that the number depends on the energy at which it is measured.
6. **Primes inside the digits are chance, unless the constant has structure.** The share of prime continued-fraction terms of π, γ, ζ(3), ln 2, G and ∛2 matches the Gauss–Kuzmin value 36.6 % (|z| < 2). e (13.6 %, its terms follow 1, 2k, 1), φ (0 %, all 1s) and √2 (100 %, all 2s) deviate for algebraic reasons that have nothing to do with primes. Prime prefixes of the digits (π: 3, 31, 314159, and a 38-digit one) occur at the rate random digits give (about 3 in 500 digits).

## Limits

- Monomials only. Sums such as 4π³ + π² + π are scored separately as named claims; a search over sums would need a larger null run, not a different verdict.
- The random-number null assumes no prior reason to expect a formula. A real theory that predicts a constant (as QED predicts aₑ from α) is evidence of a different kind and is shown as a physical law, not as a search hit.
- Dimensionful constants (c, h, G, k_B) were left out on purpose: their digits depend on the human choice of metre, second and kilogram, so no pattern in them can be physical.

## Interactive map (K6)

`nprime constmap --results constants/results.json --out DIR` writes `map-data.json` (43 constants, 50 links, each link typed as theorem through the primes, theorem, law, condition or numerology, with a student-level explanation and the measured evidence) and copies the browser viewer from `web/constmap/` (`map.js`, `map.css`; no libraries). Live at [nihalsulaiman.com/n-prime/constants-map/](https://nihalsulaiman.com/n-prime/constants-map/). The viewer adds a Conditions panel: one-loop running of α, αs, sin²θ and gravity with energy, blackbody output and photon density with temperature, and Casimir pressure with plate gap. `node web/constmap/test.cjs map-data.json` checks that physics against this module's numbers (CI runs it). New links beyond figure c01: ζ(4) in Stefan–Boltzmann and Debye's T³ law, ζ(3) in blackbody photon density, BCS superconductors and 4-loop QCD running, ζ(3/2) in Bose–Einstein condensation, ζ(2) in the Wiedemann–Franz law and the thermal conductance quantum, Catalan's G in domino tilings, ζ(−3) in the Casimir effect (from the K5 catalogue, `nprime zetaphys`), and Koide's lepton-mass formula (still fits at 0.9σ; shown as numerology because it was found by search and no theory predicts it).

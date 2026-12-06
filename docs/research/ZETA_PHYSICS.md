# Phase 6, K5: where the primes enter physics

**Question (roadmap K5).** Where do numbers that the primes build (zeta values, Euler products, L-functions) appear in the laws of physics, and how strong is each link?

**Command.** `nprime zetaphys --out zetaphys/` (about 5 s). Writes `catalogue.json` (every entry, its checks and prime-product errors), `results.md` and figures `z01`–`z03`. Copies: [`docs/results/P6_K5_zeta_physics.md`](../results/P6_K5_zeta_physics.md), [`docs/figures/zetaphys/`](../figures/zetaphys/). Web page: nihalsulaiman.com/n-prime/zeta-physics/.

## Why primes can appear in physics at all

Euler (1737): for s > 1, ζ(s) = Σ n⁻ˢ = ∏ₚ 1/(1 − p⁻ˢ). Any free gas of bosons gives integrals ∫ xˢ⁻¹/(eˣ − 1) dx = Γ(s) ζ(s), and fermions give the same with ζ(s) replaced by η(s) = (1 − 2¹⁻ˢ) ζ(s): the identical product over primes with only the factor for p = 2 changed. That single fact explains most of the catalogue. The primon gas (Julia 1990, Spector 1990) makes it literal: a Bose gas with one level of energy ln p per prime has partition function exactly ζ(β).

## Labels

| Kind | Meaning |
|---|---|
| theorem | exact mathematics given the stated law |
| law | a physical law, tested by experiment, that contains the value |
| theory | calculated within accepted theory but not separately testable, or untested |
| model | exactly solvable, not a description of nature |
| analogy | structural likeness only |

| Route | How the primes get in |
|---|---|
| euler | ζ(s), s > 1, an Euler product over all primes |
| euler-2 | η(s): same product, factor for p = 2 changed (fermions) |
| L | Dirichlet L-function: primes weighted ±1 by a character (Catalan's G = L(2, χ₄)) |
| continuation | ζ(s ≤ 0): no product converges; reached from the product by the functional equation |
| mertens | Euler's γ, tied to primes by Mertens' third theorem |
| none | control (Wien's peak uses Lambert W, no zeta) |

## Three checks per entry, kept apart

1. **Maths:** the integral or sum the physics produces is computed numerically (mpmath, 30 digits) and must equal its zeta closed form (relative error < 10⁻⁹, or within the rounding of a published coefficient).
2. **Primes:** the physical constant is recomputed with ζ(s) replaced by ∏ over primes ≤ x, x = 10 … 10⁸ (5,761,455 primes, partial sums by `math.fsum`).
3. **Nature:** the measurement or the experiment that tested the law, with source, and where the law breaks.

## Results (v1, 6 Dec 2026)

- 26 entries in 13 fields; 17 of 17 numerical checks pass.
- **Euler product over all primes (s > 1):** Stefan–Boltzmann σ and the radiation constant (ζ(4)), blackbody photon number (ζ(3); 410.73 CMB photons per cm³ at 2.7255 K vs PDG 410.7), mean photon energy 2.701 kT and entropy 3.602 k per photon (ζ(4)/ζ(3)), Debye T³ law (ζ(4)), quantum of thermal conductance π²k²T/3h (ζ(2)), Bose–Einstein T_c (ζ(3/2)) and its heat-capacity peak 1.925 (ζ(5/2)/ζ(3/2)), trapped-gas T_c (ζ(3)), BCS specific-heat jump 12/(7ζ(3)) = 1.426 and Gor'kov's Ginzburg–Landau coefficient (ζ(3)), thermal Casimir (ζ(3)), electron g − 2 at two loops (ζ(3)) and three loops (ζ(3), ζ(5)), QCD β₃ (ζ(3)).
- **Prime 2 changed (fermions):** Wiedemann–Franz L = π²k²/3e² = 2.443 × 10⁻⁸ W Ω K⁻², Sommerfeld γ, and the 7/8 and 3/4 of early-universe counting (η(4)/ζ(4) = 1 − 2⁻³, η(3)/ζ(3) = 1 − 2⁻²); relic neutrinos 112 per cm³ per flavour.
- **L-function:** domino (dimer) entropy G/π = 0.29156 per site; Kasteleyn's formula reproduces 12,988,816 tilings of the 8 × 8 board.
- **Continuation only:** Casimir force (ζ(−3) = 1/120; 1.30 mPa at 1 µm), bosonic string D = 26 (ζ(−1) = −1/12, untested).
- **Mertens:** BCS gap ratio π e^−γ = 1.764.
- **Analogy:** zeta zeros and GUE (H5 on the Results page). No physical system with the zeros as its spectrum is known.
- **How many primes a law needs:** at x = 10⁸, ζ(4) and ζ(3) laws are exact to machine precision, ζ(2) laws to 5 × 10⁻¹⁰, the dimer constant to 3 × 10⁻¹⁴, but Bose–Einstein T_c (ζ(3/2)) only to 7 × 10⁻⁶: the tail of ∏ (1 − p^−3/2)⁻¹ shrinks like x^−1/2/ln x.
- **Where the laws break:** strong-coupling superconductors (lead: ΔC/γT_c ≈ 2.7, not 1.43), trapped condensates (few-percent finite-size and interaction shifts), N_eff = 3.044 not 3 (neutrinos still coupled at e⁺e⁻ annihilation), Lorenz number at intermediate temperature, Casimir for real metals (Lifshitz corrections), Debye above Θ_D/50.

## Honest limits

- The zeta value enters through the mathematics of counting waves (Bose and Fermi statistics), not through any physical role for individual primes. No experiment can "see" a single prime factor in σ; only the full product is physical.
- Agreement of σ with CODATA is exact by construction since the 2019 SI. The physics test is the T⁴ law and Planck's spectrum.
- Measurement comparisons give the published level of agreement; they are not re-analysed here.

## Sources

Planck 1900; Stefan 1879; Boltzmann 1884; Fixsen 2009 (ApJ 707, 916); PDG Review of Particle Physics; Debye 1912; Schwab et al. 2000 (Nature 404, 974); Jezouin et al. 2013 (Science 342, 601); Kittel, Introduction to Solid State Physics, ch. 6; Bennett et al. 2021 (JCAP 04, 073); Einstein 1925; Ensher et al. 1996 (PRL 77, 4984); Gerbier et al. 2004 (PRL 92, 030405); BCS 1957; Gor'kov 1959; Carbotte 1990 (RMP 62, 1027); Tinkham, Introduction to Superconductivity; Casimir 1948; Lamoreaux 1997 (PRL 78, 5); Mohideen & Roy 1998 (PRL 81, 4549); Bressi et al. 2002 (PRL 88, 041804); Sushkov et al. 2011 (Nat. Phys. 7, 230); Petermann 1957; Sommerfield 1957; Laporta & Remiddi 1996 (PLB 379, 283); Fan et al. 2023 (PRL 130, 071801); van Ritbergen, Vermaseren & Larin 1997 (PLB 400, 379); Kasteleyn 1961; Temperley & Fisher 1961; Polchinski, String Theory; Julia 1990; Spector 1990 (CMP 127, 239); Montgomery 1973; Odlyzko 1987; Berry & Keating 1999.

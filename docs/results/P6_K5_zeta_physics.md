# K5: where the primes enter physics

Generated 2026-12-10T10:15:10Z in 6.6 s. 29 entries; 20/20 numerical checks pass (relative error < 1e-9, or within the rounding of a published value). Prime products use all 5,761,455 primes ≤ 10^8.

| Law | Field | Value from | Route | Kind | Check | rel. error | error with primes ≤ 10^8 |
|---|---|---|---|---|---|---|---|
| Stefan–Boltzmann law | Thermal radiation | ζ(4) | euler | law | ∫₀^∞ x³/(eˣ−1) dx vs 6ζ(4) | 0.0e+00 | 0.0e+00 |
| Radiation energy density a T⁴ (photon gas, early universe) | Thermal radiation | ζ(4) | euler | law | – | – | 0.0e+00 |
| Number of photons in blackbody light (the CMB) | Cosmology | ζ(3) | euler | law | ∫₀^∞ x²/(eˣ−1) dx vs 2ζ(3) | 0.0e+00 | 0.0e+00 |
| Average photon energy in blackbody light | Thermal radiation | ζ(4)/ζ(3) | euler | theorem | I₃/I₂ (numerical integrals) vs π⁴/(30ζ(3)) | 2.2e-16 | 2.2e-16 |
| Entropy carried by each photon | Cosmology | ζ(4)/ζ(3) | euler | theorem | – | – | 0.0e+00 |
| Control: Wien's peak of the blackbody spectrum | Thermal radiation | none | none | law | root of x − 3(1−e⁻ˣ) | 0.0e+00 | – |
| Debye T³ law for the heat capacity of crystals | Solids | ζ(4) | euler | law | ∫₀^∞ x⁴eˣ/(eˣ−1)² dx vs 24ζ(4) | 0.0e+00 | 2.2e-16 |
| Quantum of thermal conductance | Nanoscale heat flow | ζ(2) | euler | law | ∫₀^∞ x/(eˣ−1) dx vs ζ(2) | 0.0e+00 | 5.2e-10 |
| Wiedemann–Franz law (Lorenz number) | Metals | η(2) = ζ(2)/2 | euler-2 | law | ∫ x²eˣ/(eˣ+1)² dx over ℝ vs 4η(2) = 2ζ(2) | 0.0e+00 | 5.2e-10 |
| Electronic heat capacity of metals (Sommerfeld γ) | Metals | η(2) | euler-2 | law | – | – | 5.2e-10 |
| Why fermions count 7/8 (energy) and 3/4 (number) in a hot gas | Cosmology | η(4)/ζ(4), η(3)/ζ(3) | euler-2 | theorem | numerical η(4)/ζ(4) | 0.0e+00 | 1.1e-16 |
| Bose–Einstein condensation temperature (gas in a box) | Cold atoms | ζ(3/2) | euler | law | ∫₀^∞ √x/(eˣ−1) dx vs Γ(3/2)ζ(3/2) | 0.0e+00 | 6.6e-06 |
| Heat capacity peak of an ideal Bose gas at T_c | Cold atoms | ζ(5/2)/ζ(3/2) | euler | theorem | – | – | 9.9e-06 |
| Condensation in a harmonic trap (real experiments) | Cold atoms | ζ(3) | euler | law | – | – | 0.0e+00 |
| BCS specific-heat jump at the superconducting transition | Superconductors | ζ(3) | euler | law | Σ_{n≥0} 1/(2n+1)³ vs (7/8)ζ(3) | 0.0e+00 | 0.0e+00 |
| BCS gap ratio | Superconductors | γ (Euler) | mertens | law | – | – | – |
| Ginzburg–Landau coefficient from BCS (Gor'kov) | Superconductors | ζ(3) | euler | law | – | – | 0.0e+00 |
| Casimir force between two metal plates | Quantum vacuum | ζ(−3) = 1/120 | continuation | law | ζ(−3) from the functional equation using ζ(4) | 0.0e+00 | 0.0e+00 |
| Casimir force at high temperature (classical limit) | Quantum vacuum | ζ(3) | euler | law | – | – | 0.0e+00 |
| Electron magnetic moment, 2-loop term | Particle physics | ζ(3) | euler | law | A₂ vs published −0.328478965579… | 1.1e-15 | 0.0e+00 |
| Electron magnetic moment, 3-loop term | Particle physics | ζ(3), ζ(5) | euler | law | A₃ from the Laporta–Remiddi formula vs published 1.181241456… | 1.9e-13 | – |
| Four-loop running of the strong force (QCD β₃) | Particle physics | ζ(3) | euler | theory | β₃(n_f = 0) vs published 29242.964 | 4.7e-09 | 0.0e+00 |
| Domino tilings (dimers) on a square lattice | Lattice models | G = L(2, χ₄) | L | theorem | Kasteleyn formula for an 8×8 board vs 12,988,816 tilings | 0.0e+00 | 3.5e-14 |
| Critical dimension of the bosonic string | String theory | ζ(−1) = −1/12 | continuation | theory | ζ(−1) | 0.0e+00 | – |
| The primon (Riemann) gas | Model systems | ζ(β) | euler | model | Z(2) from primes ≤ 10⁸ vs π²/6 | 5.2e-10 | 5.2e-10 |
| Zeta zeros behave like energy levels of chaotic quantum systems | Quantum chaos | zeros of ζ(s) | euler | analogy | – | – | – |
| Level density of a hot nucleus (Bethe's Fermi-gas formula) | Nuclei | η(2) (twice: ζ(2)) | euler-2 | law | 2 ∫₀^∞ x/(eˣ+1) dx vs ζ(2) | 0.0e+00 | 5.2e-10 |
| Pressure of the quark–gluon plasma (Stefan–Boltzmann limit, 3 light quarks) | Plasma | ζ(4), η(4) | euler-2 | law | ∫₀^∞ x³/(eˣ+1) dx vs (7/8)·6ζ(4) | 2.2e-16 | 0.0e+00 |
| Power radiated by a black hole as photons (Hawking, geometric-optics limit) | Gravity | ζ(4) | euler | theory | (π²/60)·27π/(8π)⁴ vs 27/(245760π) | 2.2e-16 | 0.0e+00 |

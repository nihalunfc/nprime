# Phase 7E: what unusual shapes do physically

Nihal Vellaramkallingal Sulaiman, Independent Researcher (ORCID 0009-0006-6065-5369). First version, 7 December 2026.

**Question.** Mathematics has shapes with striking properties: one tile that covers the plane but never repeats (the 2023 "hat"), the Penrose tiling, the E8 and Leech lattices, regular polytopes in four dimensions, knots, and spheres that are the same shape but not the same smooth object (exotic spheres). For each one we ask: does it do real physical work, and can we show it with our own computation and, where possible, with measured data?

**Run it.** `nprime shapes --out shapes/` (about 13 minutes on 4 cores; `--part tiling|e8|poly`, `--quick` for a smoke test). Code: `nprime/hatgen.py`, `nprime/shapes_tiling.py`, `nprime/shapes_e8.py`, `nprime/shapes_poly.py`. Figures: `docs/figures/shapes/` (t01–t08, e01–e08, k01–k08). All numbers: `docs/results/shapes/shapes_*.json`.

**Labels.** **Proven** = a theorem in the cited literature (we only check it). **Empirical** = measured here on the stated sizes. **Speculative** = an idea, not tested. **Negative** = we looked and the effect is weak or absent.

## Summary

| # | Shape | Physical role tested | Result | Label |
|---|---|---|---|---|
| T1 | Hat monotile | — (generator check) | 54,289 tiles, all congruent, no overlap; hats per mirror-hat 6.8543 vs φ⁴ = 6.8541 | Proven, checked |
| T2–T3 | Hat, Penrose | X-ray diffraction | Sharp Bragg spots: brightest-spot intensity per atom grows as N^1.00 (lattice 1.00, Penrose 1.00, random gas 0.28) | Empirical (Proven: BGMS 2025) |
| T4 | Hat | quasicrystal fingerprint | At most 25% of strong spots fit any single 2D grid (lattice 100%): spot positions need rank 4 | Empirical (Proven rank 4) |
| T5 | Hat, Penrose | hyperuniformity | Large patches (T5b, up to 1.09 million tiles per disc): β = 0.985 [0.979, 0.990] for the hat, 0.941 for Penrose, 1.078 for the lattice, 1.992 for a random gas; variance/R constant at 0.46 for the hat across 25k → 1.09M tiles | Empirical, apparently new for the hat |
| T6 | Penrose | electron zero modes | 9.79–9.83% of states at exactly zero energy away from the edge; theory 81−50τ = 9.83% | Empirical check of Proven |
| T6–T7 | Hat (one orbital per tile) | electron spectrum | No zero modes, extended states (D₂ = 1.82, crystal 1.95, disordered 0.94), level spacings GOE-like ⟨r⟩ = 0.527 | Empirical, Negative for flat bands |
| T8 | Hat | entropy lens | 114, 294, 636, 1,062, 1,546, 2,080 distinct neighbourhoods at radius 1–6: polynomial (≈ d^1.8), zero entropy | Empirical |
| E1 | E8 | particle masses in a magnet | PF vector of E8 → m₂/m₁ = φ; own exact diagonalisation to L = 20: 1.600–1.611; CoNb₂O₆ data fit E8 (RMS 0.046) far better than E7, E6, D_n, A_n (≥ 0.27) | Proven + Empirical |
| E2 | E8 | data compression (LLM weights) | Normalised second moment 0.071681 ± 0.000008 (published 0.0716821); 3.01 dB nominal coding gain, 1.5–2.0 dB measured on a noisy channel | Empirical check of Proven |
| E3 | E8 | self-assembly | 38/40 random starts of 240 repelling points on S⁷ find E8; 2/40 stuck in a trap 2.0×10⁻³ above | Empirical |
| E4 | Leech | 24-D codes | 196,560 minimal vectors from the Golay code, inner products only {0, ±8, ±16, ±32} | Proven, checked |
| K1 | 600-cell | ground state on S³ | Coulomb, Riesz 2/4 reach it 12/12; Gaussian e^{−3r²} 0/12 (trap 1.6×10⁻⁴ above) | Empirical |
| K2 | 24-cell | ground state on S³ | Not universal: (1+t)^k for k = 8–13 and e^{6t} beat it (k = 8: 5065.5 → 5064.95, same as Cohn–Conway–Elkies–Kumar) | Empirical reproduction of Proven |
| K3 | Icosahedron | metallic glass | LJ₁₃: icosahedron −44.3268 beats fcc −40.88, hcp −40.92 (both unstable); in a 256-atom liquid 5-fold bonds rise 0.15 → 0.19–0.25 on cooling but noisily | Empirical; liquid part Negative/weak |
| K4 | Knots | DNA, polymers | P(unknotted) = C e^{−N/N₀}: N₀ = 246 (equilateral; literature 246.5), Gaussian 291; bead radius 0.25 cuts knotting ~45× | Empirical |
| K5 | Exotic spheres | — (prime structure) | bP₄ₖ = power of 2 × Mersenne number × irregular-prime part (691, 3617, 43867, …); 28 and 8128 are perfect numbers | Proven formula, exact computation |
| K6 | Exotic spheres | gravity | Witten 1985, Brans: no measurable prediction found | Speculative |

## T: the hat and Penrose tilings as matter

- **Generator (T1).** `hatgen.py` ports the H/T/P/F metatile substitution of Smith, Myers, Kaplan and Goodman-Strauss (2023) (after Kaplan's open hatviz code). Every patch is checked: all tiles have area 2√3, mirror tiles have the opposite orientation, the union area equals the sum of areas (no overlap), and the ratio of hats to mirror hats converges to φ⁴ (7.33, 6.68, 6.86, 6.850, 6.8543 for levels 1–5).
- **Diffraction (T2–T4).** Points at tile centroids, scaled to unit density, Gaussian-tapered window; |S(k)|² evaluated directly (no binning). The brightest spot grows linearly with the number of atoms (Bragg) for the lattice, the hat and Penrose, but not for a random gas. Baake, Gähler, Mazáč and Sadun (arXiv:2502.03268) proved the hat is pure point diffractive with a rank-4 Fourier module; the measured spot positions agree (no 2D grid fits more than 25% of them). Physical meaning: a material built from hat-shaped molecules would diffract like a quasicrystal with 6-fold symmetry, a symmetry for which no quasicrystal is yet known; its spots would need four indices instead of two. (Speculative as a material; the diffraction is Proven.)
- **Hyperuniformity (T5).** Number variance in random discs (10,000 per radius). Both tilings behave like the lattice (variance grows with the rim, not the area). For the hat this appears to be new; we did not find a published hyperuniformity measurement of the hat (searched 7 Dec 2026). The hat's window in the cut-and-project description has a fractal boundary (dimension 1.368, BGMS), so a small anomaly in the exponent is possible; our β = 0.89 ± ~0.1 cannot decide it.
- **Electrons (T6–T7).** Penrose vertex model: the zero-energy fraction, measured as the local density of zero modes away from the cut edge, is 0.0980, 0.0983, 0.0979 for 1,556 to 6,196 sites, matching the exact 81−50τ = 0.0983 (Day-Roberts, Fernandes, Kamenev, PRB 2020). Counting all states gives 0.100–0.104 because the cut edge adds dangling sites. For the hat we put one orbital on each tile (a molecular crystal of hats) and hop across shared edges: no zero modes, nearly extended eigenstates and GOE-like level statistics. This differs from Schirmann, Franca, Flicker and Grushin (PRL 132, 086402, 2024), who used the tile-vertex model and found many zero modes; the flat-band physics of the hat therefore depends on where the electrons sit, not on the shape alone (Empirical).
- **Entropy (T8).** The number of distinct graph-neighbourhoods saturates with sample size (114 at radius 1 for 2,320 or 25,761 centres), i.e. finite local complexity, and grows polynomially with radius: zero configurational entropy, unlike a random tiling.

## T5b: hyperuniformity on large patches (added 7 Dec 2026, 6 PM ET)

`nprime shapes --part hu` (`nprime/shapes_hu.py`, about 2 minutes). Hat patches of 54k, 372k and 2.55M tiles (levels 5–7); the test disc is the largest disc about the centre with no empty 6×6 cell, so no window touches the patch edge. 20,000 random windows per radius, 18 radii from 2 to R_disc/5, fit for R ≥ 5, 95% bootstrap over windows.

| point set | points in disc | β (95% CI) | mean σ²/R | 
|---|---|---|---|
| hat level 5, centroids | 25,163 | 0.972 [0.956, 0.988] | 0.479 |
| hat level 6, centroids | 158,216 | 1.003 [0.995, 1.012] | 0.460 |
| hat level 7, centroids | 1,090,339 | 0.985 [0.979, 0.990] | 0.458 |
| hat level 7, tile tips | 1,090,575 | 0.949 [0.943, 0.955] | 1.573 |
| Penrose vertices | 1,049,500 | 0.941 [0.935, 0.946] | 0.520 |
| triangular lattice | 1,049,551 | 1.078 [1.072, 1.084] | 0.444 |
| Poisson gas | 1,047,803 | 1.992 [1.986, 1.998] | 115.7 |

Reading. The bootstrap intervals cover window sampling only. The lattice, which is exactly class I, gives 1.078 because σ²/R oscillates; we take ±0.08 as the systematic error of a single β fit, so all ordered sets are consistent with β = 1 and the hat is hyperuniform of class I with surface coefficient σ²/R ≈ 0.46 (centroids), stable to 4% from 25k to 1.09M tiles. The centroid pattern is about as uniform as the triangular lattice (0.444) and more uniform than Penrose vertices (0.520). The coefficient depends on the decoration (tips: 1.57), the class does not. The small-patch value 0.89 in T5 used a disc that reached the irregular patch edge and is superseded. **Spectre:** not tested; we had no generator we could verify in the time available. BGMS prove the spectre is also a model set with pure point diffraction, which suggests class I as well (not checked).

## E: E8 and the Leech lattice

See the module docstring and `shapes_e8.json` for every number. Highlights:
- **E8 in a magnet.** Zamolodchikov (1989): the critical Ising chain in a small longitudinal field has 8 particles with masses given by the Perron–Frobenius vector of the E8 diagram (m₂/m₁ = φ). Our zero-momentum exact diagonalisation (validated against brute force at L = 8 to 10⁻¹⁴) gives m₂/m₁ = 1.600–1.611 at L = 20 where finite-size drift is below 0.3%, and m₁ ∝ h_z^0.530 (theory 8/15 = 0.533). A straight extrapolation to h_z → 0 overshoots (1.632) because the ratio is not monotonic: treat it as crude. Against measured terahertz peaks of CoNb₂O₆ at 4.75 T (Amelin et al., PRB 102, 104431, 2020: 0.16, 0.26, 0.32, 0.40, 0.47, 0.51 THz) E8 fits with RMS 0.046; the next best diagram (D8) has 0.267. Coldea et al. (Science 2010) first observed m₂/m₁ ≈ φ. BaCo₂V₂O₈ (Zhang et al. PRB 101, 220411(R), 2020; Zou et al. PRL 127, 077201, 2021) also shows E8 spectra; their numbers were only in figures and were not used.
- **E8 as a quantizer.** Conway–Sloane decoders, 4 million samples: G(Z⁸) = 0.083332, G(D₄) = 0.076597, G(E₈) = 0.071681, all within 0.5σ of published values. This is the property used by QuIP# (Tseng et al. 2024) to store large language model weights at 2–4 bits.
- **Self-assembly on S⁷.** 38/40 random starts of a Riesz s = 6 energy reach the E8 root configuration exactly (Cohn–Kumar universal optimality, Proven); 2/40 end in a stable trap (unexpected, flagged).
- **Leech.** Built from the extended Golay code (weights 0, 8, 12, 16, 24 with counts 1, 759, 2576, 759, 1): 97,152 + 98,304 + 1,104 = 196,560 minimal vectors, all of norm 32. The Golay code flew on Voyager. Leech in string theory / moonshine: Speculative as physics.

## K: polytopes, knots and exotic spheres

- **600-cell and 24-cell.** 120 repelling points on S³ build the 600-cell by themselves for Coulomb and Riesz energies (Proven universally optimal, Cohn–Kumar 2007); one Gaussian width traps every start in a different minimum 1.57×10⁻⁴ above (unexpected, flagged; the 600-cell is still locally stable there). For 24 points we reproduce Cohn, Conway, Elkies and Kumar (2007): the 24-cell loses for (1+t)^k with k = 8–13, with the same energy 5064.95 they report for k = 8.
- **Icosahedral order (Frank 1952).** The 13-atom icosahedron is the Lennard-Jones minimum (−44.326801) and both crystal pieces relax into it after a 0.02σ kick. The 256-atom liquid shows rising 5-fold bond fraction on cooling but the signal is small and noisy; a binary glass former and longer runs are needed (Negative/weak).
- **Knots.** Knot determinant from a random projection (validated: unknot 1, trefoil 3, figure-eight 5). Equilateral random polygons stay unknotted with probability C e^{−N/N₀}, N₀ = 246 (literature 246.5 for the pure exponential, arXiv:2108.07197). Thickness cuts knotting by ~45× from radius 0 to 0.25, matching the direction of DNA experiments (Rybenkov, Cozzarelli, Vologodskii PNAS 1993: knotting falls as salt is lowered and DNA's effective diameter grows); the tables themselves were not accessible, so the comparison is qualitative.
- **Exotic spheres and primes.** |bP₄ₖ| = a_k 2^{2k−2}(2^{2k−1}−1)·num(B₂ₖ/4k) (Kervaire–Milnor 1963) gives 28, 992, 8128, 261632 for dimensions 7, 11, 15, 19. For k ≤ 20 the odd part is a Mersenne number times exactly the primes of num(B₂ₖ) that do not divide k, and every such prime is irregular (691, 3617, 43867, 283·617, 131·593, 103·2294797, …, and 37 at k = 16). bP₄ₖ is a perfect number (k = 2, 4) or twice one (k = 3, 7) exactly when the Mersenne part is prime and the Bernoulli part is 1. The prime structure is a restatement of known theorems, presented in one table; the physics (gravitational anomalies, exotic smoothness) is Speculative.

## Failed or weak, kept on purpose
- Liquid icosahedral order (K3) is a weak signal at N = 256.
- E8 mass ratio extrapolation to zero field (E1) is not monotonic; only the finite-size-converged values are quoted.
- The hat molecular-orbital model has no flat bands (T6), so "hat electronics" needs the vertex model.
- No exotic-sphere effect in any physical measurement we could find.

## References
Smith, Myers, Kaplan, Goodman-Strauss, *An aperiodic monotile*, Combinatorial Theory 4 (2024), arXiv:2303.10798 · Baake, Gähler, Mazáč, Sadun, *Diffraction of the Hat and Spectre tilings*, arXiv:2502.03268 · Schirmann, Franca, Flicker, Grushin, PRL 132, 086402 (2024), arXiv:2307.11054 · Day-Roberts, Fernandes, Kamenev, Phys. Rev. B (2020), arXiv:2004.12291 · Zamolodchikov, Int. J. Mod. Phys. A 4, 4235 (1989) · Coldea et al., Science 327, 177 (2010) · Amelin et al., PRB 102, 104431 (2020), arXiv:2006.12956 · Zhang et al., PRB 101, 220411(R) (2020) · Zou et al., PRL 127, 077201 (2021) · Conway, Sloane, *Sphere Packings, Lattices and Groups* · Tseng et al., QuIP#, arXiv:2402.04396 · Cohn, Kumar, JAMS 20, 99 (2007) · Cohn, Conway, Elkies, Kumar, Exp. Math. 16 (2007), arXiv:math/0607447 · Cohn et al., Ann. Math. 185 (2017) and 196 (2022) · Frank, Proc. R. Soc. A 215, 43 (1952) · Nelson, PRB 28, 5515 (1983) · arXiv:2108.07197 (random polygon knotting) · Rybenkov, Cozzarelli, Vologodskii, PNAS 90, 5307 (1993) · Kervaire, Milnor, Ann. Math. 77, 504 (1963) · Witten, CMP 100, 197 (1985).

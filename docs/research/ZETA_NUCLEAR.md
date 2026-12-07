# Study Z1: Riemann zeros against real nuclear spectra

**Question.** Montgomery (1973) and Dyson observed that the zeros of the zeta function are spaced like the eigenvalues of large random Hermitian matrices (the Gaussian Unitary Ensemble, GUE). The same random-matrix theory was built to describe heavy nuclei. Does real nuclear data actually look like the zeros, once both are treated the same way?

**Command.** `nprime zetanuclear --out zeta_nuclear/` (about 13 min on 4 cores; `--quick` about 4 min). Downloads public data into `data/nuclear/` (git-ignored), writes `results.json`, `results.md` and figures `zn01`–`zn08`. Copies: [`docs/results/Z1_zeta_nuclear.md`](../results/Z1_zeta_nuclear.md), [`.json`](../results/Z1_zeta_nuclear.json), [`docs/figures/zetanuclear/`](../figures/zetanuclear/). Web page: nihalsulaiman.com/n-prime/zeta-nuclear/.

## Data (public, commit-pinned, not stored in this repository)

| Set | Source | What is used |
|---|---|---|
| Zeros | A. Odlyzko's tables (via the GitHub mirror nightbay/odzeros @ a49d7d5) | zeros 1–100,000; 10,000 zeros each starting at zero #10¹²+1, #10²¹+1, #10²²+1 |
| Nuclei | Evaluated libraries ENDF/B-VIII.1, JENDL-5, JEFF-4.0, File 2 (MF2/MT151), as distributed with TALYS (arjankoning1/talys @ 5a8e4f8) | resolved resonances of neutrons on 66 even-even targets |

**Why even-even targets.** The target has spin 0, so every s-wave (l = 0) resonance has J^π = 1/2⁺. Each nucleus then gives one pure symmetry sequence, which random-matrix theory needs. Sequences with fewer than 60 levels are dropped (they cannot separate GOE from GUE, see Power). The primary library is ENDF/B-VIII.1 when it has ≥ 60 levels, otherwise the longest of the other two. This leaves 31 nuclei, 4,224 levels.

## Method

- **Unfolding.** Zeros: the exact smooth count N̄(T) = (T/2π) ln(T/2πe) + 7/8 + 1/(48πT), evaluated in 40-digit arithmetic around the large offsets of the high tables. Nuclei: a quadratic fit to each staircase N(E); linear and cubic fits are kept as a sensitivity check.
- **Statistics.** Nearest-neighbour spacings P(s) with a fitted level-repulsion index β (Wigner-type surmise, β = 1 GOE, 2 GUE) and Brody parameter; the gap ratio ⟨r⟩ (Oganesyan–Huse), which needs no unfolding; number variance Σ²(L); Dyson–Mehta rigidity Δ₃(L), computed from exact staircase integrals.
- **Calibration.** Every statistic of every nucleus is compared with 300 simulated sequences of the *same length*, drawn from Dumitriu–Edelman β-Hermite matrices (Poisson, GOE, GUE) and passed through the *same unfolding*. The p values therefore include sample size and unfolding bias. The reference pipeline reproduces the large-N theory (⟨r⟩ within 0.001 of Atas et al. 2013; Σ²(5), Δ₃(10) within 1% of Mehta's formulas; unit tests in `tests/test_nuclear.py`).
- **Second test of time-reversal symmetry.** Reduced neutron widths Γₙ⁰ = Γₙ/√E follow a χ² law with ν = 1 (GOE, Porter–Thomas) or ν = 2 (GUE). ν is fitted only above a threshold (0.05, 0.1, 0.2 × mean), because experiments miss weak resonances.
- **Completeness screen.** The true s-wave level density changes by well under 1% across a few keV at the neutron separation energy. A sequence whose mean spacing drifts by more than 25% from its bottom quarter to its top quarter is flagged as incomplete. The screen uses only the mean density, never the fluctuations being tested. 15 of 31 nuclei pass.

## Results (v1, 7 Dec 2026)

**R1. The zeros are GUE at every height tested.** β = 2.02, 1.98, 2.04 and ⟨r⟩ = 0.6000, 0.5972, 0.6019 near zeros #10¹², #10²¹, #10²² (GUE 0.5996 ± 0.0021 for 10,000 levels).

**R2. Low zeros are more rigid than GUE.** For the first 100,000 zeros, β = 2.31 and ⟨r⟩ = 0.6109, and the excess shrinks steadily with height. Σ²(L) and Δ₃(L) stop growing after L of a few to a few dozen spacings (lower for low zeros). Both effects are known: the saturation from the shortest prime orbits (Berry 1985), the excess rigidity as an effective finite matrix size N_eff ∝ ln(T/2π) (Bogomolny, Bohigas, Leboeuf, Monastra 2006). Reproduced here, not new.

**R3. No nucleus looks like the zeros.** GUE is rejected for all 31 nuclei (calibrated p ≤ 0.04; p ≤ 0.007, the smallest value 300 simulations can give, for 29 of 31). GOE is not rejected for 18 of 31. Every nucleus has β between 0 and 1.2, never near 2.

**R4. The tests would have seen GUE if it were there.** Cutting the zeros near #10²² into blocks of 100, 250 and 900 levels and putting them through the nuclear pipeline (quadratic unfolding included) classifies 99%, 100% and 100% of blocks as GUE; GOE simulations are called GUE 7%, 1% and 0% of the time. With perfect data, 100 levels separate GOE from GUE correctly 97% of the time (spacing likelihood ratio or Δ₃; ⟨r⟩ needs about 200).

**R5. Widths say GOE, strongly.** Pooled Porter–Thomas fits give ν = 1.10 (1.00–1.15), 1,793 widths, for the complete-looking nuclei and ν = 1.00 (0.95–1.05), 3,301 widths, for all 31. ν = 2 (GUE) is excluded by a wide margin. Nuclei keep time-reversal symmetry; the zeros do not have it.

**R6. Real nuclear sequences sit between GOE and Poisson, as missing levels predict.** Complete-looking pool (15 nuclei, 2,330 spacings): β = 0.54, ⟨r⟩ = 0.509, Δ₃(10) = 0.299, i.e. 3–11 s.d. from GOE towards Poisson and 16–36 s.d. from GUE. Simulated GOE with 20% of levels missed gives β = 0.55, ⟨r⟩ = 0.514, Δ₃(10) = 0.301: all three match. In the longest sequence (U-238, 895 levels), β falls from 1.33 in the lowest-energy quarter to 0.37 in the highest, the usual signature of weak levels lost as resolution worsens.

**R7 (round 2). Low-lying levels are even further from the zeros.** Low-lying levels of even-even nuclei with Z ≥ 50 from ENSDF (TALYS/RIPL distribution): firm J^π only, up to each scheme's completeness cut-off, grouped by shape with R₄/₂ = E(4⁺₁)/E(2⁺₁). ⟨r⟩ = 0.437 (spherical, 44 nuclei, 1,619 spacings), 0.451 (transitional, 18 nuclei, 284), 0.412 (deformed, 36 nuclei, 1,112), against Poisson 0.386, GOE 0.531, GUE 0.601 (± 0.008–0.019 for the same sequence lengths). Brody 0.00–0.14. Near the ground state, nuclei are mostly regular (collective bands, shell structure; for deformed nuclei, the K quantum number splits each J^π into nearly independent bands), so the spacings are close to Poisson, as earlier compilations found (von Egidy, Behkami & Schmidt 1988; Shriner, Mitchell & von Egidy 1991; Weidenmüller & Mitchell 2009). Chaos (GOE) appears only at high excitation, at the neutron separation energy. GUE appears nowhere.

**Answer to the question.** The Montgomery–Dyson link is to GUE. Nuclei are GOE. Treated with one pipeline and calibrated for sample size, real nuclear spectra and the zeta zeros are clearly different, and the difference is exactly the one theory predicts: the zeros behave like a quantum system *without* time-reversal symmetry, nuclei like one *with* it. Nuclear data therefore support the random-matrix picture behind the zeros, but they are not a physical copy of them. A physical system whose spectrum matches the zeros would need broken time-reversal symmetry (Berry–Keating); no nucleus provides it.

## Unexpected findings (flagged, not about primes)

- **U1. Resolution limits can turn GOE into GUE.** If close pairs closer than 0.3–0.4 mean spacings are not resolved and are fitted as one level, a perfect GOE sequence reaches β = 1.57–1.92 and ⟨r⟩ = 0.588–0.617 (GUE: 2.01, 0.601). Merged pairs also add their widths, which moves ν from 1 towards 2. So the two textbook signatures of broken time-reversal symmetry can both be produced by an instrument that cannot resolve doublets. Missing weak levels push the other way, and the two can cancel. Short-range statistics of real resonance data cannot certify GOE or GUE on their own; long-range Δ₃ moves much less (0.239 → 0.201 vs GUE 0.176). The ingredients are known in nuclear data work; this quantitative map of the trap was not found in the literature checked so far.
- **U2. Pu-240 (ENDF/B-VIII.1) has a too-regular top quarter.** From 4.1 to 5.7 keV, ⟨r⟩ = 0.669 and no spacing below 0.25 D, more regular than GUE, while the mean spacing grows by 34% (levels missing). Together with a very low width parameter for the whole set (ν = 0.45), this looks like an evaluation feature (merged or reconstructed resonances) rather than nuclear physics.
- **U3. Porter–Thomas outliers.** Several sets have ν well below 1: Os-188 (0.30), U-234 (0.55), Gd-154 (0.65), Pt-196 (0.65). A low ν for platinum isotopes was reported from measured data by Koehler et al. (2010). Hf-176 (JEFF-4.0) gives ν ≈ 4, which no physical model predicts and most likely reflects how its widths were assigned in the evaluation.

## Honest limits

- Evaluated libraries are not raw measurements: evaluators may merge, add or re-assign resonances. The classic Nuclear Data Ensemble (Haq, Pandey, Bohigas 1982) used hand-picked complete sequences; this study uses whatever the current libraries contain, with a stated, fluctuation-blind completeness screen.
- The orbital momentum l of a resonance is not always measured; p-wave levels labelled l = 0 would mix two sequences and push statistics towards Poisson, like missing levels.
- The surmise-based β is a summary statistic, not an exact model: missing levels also widen the tail, which lowers β. All decisions use the calibrated p values, not β alone.
- Low-lying levels: only firm J^π are used, which favours well-studied collective states; incomplete schemes also push towards Poisson.

## Sources

Montgomery 1973 (Proc. Symp. Pure Math. 24, 181); Dyson & Mehta 1963 (J. Math. Phys. 4, 701); Porter & Thomas 1956 (Phys. Rev. 104, 483); Brody 1973 (Lett. Nuovo Cim. 7, 482); Haq, Pandey & Bohigas 1982 (PRL 48, 1086); Bohigas, Giannoni & Schmit 1984 (PRL 52, 1); French, Kota, Pandey & Tomsovic 1985 (PRL 54, 2313); Berry 1985 (Proc. R. Soc. A 400, 229); Odlyzko 1987 (Math. Comp. 48, 273) and the tables at www-users.cse.umn.edu/~odlyzko/zeta_tables; Berry & Keating 1999 (SIAM Rev. 41, 236); Dumitriu & Edelman 2002 (J. Math. Phys. 43, 5830); Mehta, Random Matrices (3rd ed., 2004); Bogomolny, Bohigas, Leboeuf & Monastra 2006 (J. Phys. A 39, 10743); Oganesyan & Huse 2007 (PRB 75, 155111); von Egidy, Behkami & Schmidt 1988 (Nucl. Phys. A 481, 189); Shriner, Mitchell & von Egidy 1991 (Z. Phys. A 338, 309); Weidenmüller & Mitchell 2009 (Rev. Mod. Phys. 81, 539); Mitchell, Richter & Weidenmüller 2010 (RMP 82, 2845); Koehler et al. 2010 (PRL 105, 072502); Atas, Bogomolny, Giraud & Roux 2013 (PRL 110, 084101); ENDF/B-VIII.1 (Nobre et al., NDS 2025); JENDL-5 (Iwamoto et al., J. Nucl. Sci. Technol. 60, 1, 2023); JEFF-4.0 (NEA 2025); TALYS (Koning, Hilaire & Goriely, EPJA 59, 131, 2023).

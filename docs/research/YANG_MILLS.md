# Study Y1: the Yang–Mills mass gap on small lattices (SU(2))

Clay Millennium problem push, 7 December 2026. Author: Nihal Vellaramkallingal Sulaiman.
Page: https://nihalsulaiman.com/n-prime/yang-mills/ · Paper: `docs/paper/yang-mills/`.

**Not a proof.** The Clay problem asks for a mathematical construction of 4D quantum Yang–Mills
theory with a mass gap. This study only measures the gap and confinement numerically, checks them
against the literature, maps where analytic approximations fail, and tests two N Prime tools.

## Reproduce

```
nprime yangmills --cache ym_cache --out yangmills          # about 1.5 h on 4 cores
nprime yangmills --quick --cache /tmp/c --out /tmp/o       # 10 s smoke test (CI)
nprime yangmills --analyse-only --cache ym_cache --out yangmills
```

Code: `nprime/yangmills.py` (numba kernels: quaternion SU(2), Kennedy–Pendleton heatbath,
overrelaxation, plaquette, Polyakov loop, APE smearing, Wilson loops, slice operators),
`nprime/yangmills_analysis.py` (jackknife, GEVP, Cornell fits, twin test, mutual information,
figures, paper macros), `nprime/yangmills_runs.py` (run plan). Tests: `tests/test_yangmills.py`
(strong-coupling limit, gauge invariance to 1e-12, two-loop scale ratio).
Raw Monte Carlo files are not committed (regenerate). Numbers: `docs/results/yangmills/results.json`.

## Results (6000 / 5000 / 13000 measurements at β = 2.3 / 2.4 / 2.5)

| β | lattice | ⟨P⟩ | a√σ | Teper 1998 | a m0++ | Teper | a m2++ (E) |
|---|---|---|---|---|---|---|---|
| 2.3 | 10³×12 | 0.602316(63) | 0.3713(60) | 0.3687(22) | 1.195(54) | 1.216(23) | 1.82(27) |
| 2.4 | 12³×16 | 0.630042(32) | 0.2638(29) | 0.2660(21) | 0.985(21) | 0.936(23) | 1.610(93) |
| 2.5 | 16³×16 | 0.6519797(76) | 0.1845(31) | 0.1881(28) | 0.7524(100) | 0.723(23) | 1.085(19) |

- m0++/√σ: 4.078(88) at β = 2.5; linear-in-a²σ extrapolation 4.35(12); control (same fit through Teper's points) 3.91(14); continuum (LTW 2004) 3.78(7). m2++/√σ: 5.88(14), extrapolated 6.08(29) (control 5.83(21); LTW 5.45(11)). [Reproduced]
- Fault map: leading strong coupling a√σ(2.4) = 0.84 (3× too big); two-loop a(2.5)/a(2.4) = 0.777 vs measured 0.699(14) (Teper 0.707); √σ/Λ_L drifts 63 → 52. Unsmeared 0++ gives only an upper bound. [Known]
- Deconfinement twin test at Nt = 2 (L = 4…20): N* ∝ ε^−x, x = 1.777(76) (2×), 1.878(59) (4×); rule 2β+γ = 3ν = 1.890 (3D Ising, hyperscaling). [New test]
- Nt = 4: susceptibility peak β = 2.293 (ref 2.29895), T_c/√σ = 0.673(11) (Teper 0.694(18)).
- Entropy: ln I(1)/I(2) = 2.43, 2.05 vs 2am = 2.39, 1.97. The mutual information carries nothing beyond the correlator. [Negative]

## Flags

- The N Prime onset rule N* ∝ ε^−(2β+γ) (found for percolation and synchronisation) holds at the SU(2)
  deconfinement transition with the 3D Ising exponent. This is guaranteed by finite-size scaling plus
  hyperscaling, so it is a confirmation of the rule's generality, not a new law.
- Systematic: at β = 2.5 the Wilson-loop potential has no clean plateau in T (a√σ 0.197 at T=2 → 0.180 at T=7;
  quoted T=6). APE smearing fixed at 20 steps shrinks in physical units as a → 0. This pushes the a²
  extrapolation of m0++/√σ 2.4σ above the control. Fix first: smearing scaled with 1/a, variational Wilson loops.
- At β = 2.3 the ratio sits about 15% below the continuum, as in Teper's own β = 2.3 point (lattice artefact).

## Next

SU(3) (needs a Cabibbo–Marinari heatbath; about 3× the cost); larger β with 20⁴–24⁴ lattices on a GPU;
the twin test at the first-order SU(3) transition, where the rule predicts x = d (volume scaling);
U(1) in 4D as the contrast case where the gap closes in the Coulomb phase.

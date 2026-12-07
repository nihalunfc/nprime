# Navier–Stokes blow-up probe: when does viscosity stop a model blow-up?

N Prime side study, 7 December 2026. Nihal Vellaramkallingal Sulaiman.
Paper draft: `docs/paper/navier-stokes/` (v1.0). Page: <https://nihalsulaiman.com/n-prime/navier-stokes/>.

**Status of every claim.** Everything below is numerical and concerns model problems
(1D models and the 3D Taylor–Green vortex). Nothing here proves or disproves regularity of
the 3D Navier–Stokes equations, and no such claim is made.

## Question

Most candidate singularities of incompressible flow are found for the inviscid (Euler)
equations. The Millennium question is whether viscosity stops them. The usual scaling
argument: if near the blow-up time T the peak vorticity grows like (T−t)^−c_ω and its width
shrinks like (T−t)^c_ℓ, the viscous term over the stretching term scales like
ν (T−t)^m with **margin m = 2c_ℓ − c_ω**. So viscosity should win when m > 0
(γ = c_ℓ/c_ω > 1/2) and be irrelevant when m < 0. Constantin, Ignatova and Vicol (2026)
made γ = 1/2 a precise (conditional) threshold for self-similar Euler and axisymmetric
Navier–Stokes blow-up. We test the argument where both the inviscid and viscous problems can be
computed and resolved.

## Models

| model | equation | why |
|---|---|---|
| gCLM family | ω_t + a u ω_x = ω Hω + ν ω_xx, u_x = Hω | a = 0 Constantin–Lax–Majda, a = 1 De Gregorio: stretching vs advection, one knob |
| Hou–Luo wall model | ω_t + u ω_x = θ_x + ν ω_xx, θ_t + u θ_x = ν θ_xx | the Hou–Luo / Chen–Hou Euler scenario restricted to the wall (Choi et al. 2017) |
| Taylor–Green vortex | 3D Navier–Stokes, periodic box, Re 100–1600, plus inviscid | the classical 3D test case |

Fourier pseudo-spectral, 2/3 dealiasing, RK4 with an integrating factor, adaptive steps.
1D grids 4,096 to 65,536 points; 3D grids 64³ and 128³.

## Results

1. **Hou–Luo wall model: the scaling argument works, and viscosity wins slowly.**
   Inviscid collapse at T ≈ 2.09 with c_ω ≈ 0.68, c_ℓ ≈ 2.72 in the fitting window
   (γ ≈ 4, pre-asymptotic; Chen–Hou's Boussinesq profile has γ = 2.92). Every viscous run
   from ν = 10⁻² to 3×10⁻⁵ stops. Peak vorticity grows like **ν^−0.185** (R² = 0.9999),
   between the predictions 1/(2γ−1) = 0.144 (our γ) and 0.207 (Chen–Hou γ). The smallest
   width shrinks like ν^0.62 (predicted 0.57–0.60). The steepest θ slope grows like ν^−0.45
   (predicted 2q). Each tenfold drop in viscosity buys a factor 1.53 in peak vorticity:
   reaching 1,000 would take ν ≈ 10⁻¹⁶. Grid doubling changes the peak by ~10⁻⁴.
2. **gCLM family: the scaling argument fails.** Inviscid γ(a) falls almost linearly from
   2.45 (a = −1) through 1.04 (a = 0, exact value 1) to 0.20 (a = 0.6). Viscosity stops the
   growth for all a ≤ −0.05 tested, but the viscous equation **still blows up for a = 0 and
   a = 0.25**, where γ = 1.04 and 0.72 (margin positive). The blow-up time agrees to 4–5 digits
   on 4k/16k/65k grids, so it is not a resolution artefact. For a = 0 this is Schochet's (1986)
   explicit viscous pole solution (and Sakajo 2003); for a = 0.25 we know no explicit solution.
   So a positive margin is **not sufficient** for viscosity to win: comparing the sizes of the
   terms ignores how they are aligned.
3. **Onset of viscous survival.** In this family the switch lies between a = −0.05 (γ ≈ 1.12,
   stopped) and a = 0 (γ = 1, survives): empirically, viscous survival here goes with γ ≤ 1,
   not γ ≤ 1/2. Approaching the switch from below, the stopped peak grows like **|a|^−2**
   (p = 2.13 at ν = 10⁻³, 1.92 at 3×10⁻³, R² ≥ 0.9998). Where viscosity stops the growth, the
   peak follows ν^−q with q 1.27–1.43 times the prediction 1/(2γ−1). Hypothesis **H-NS1**
   (speculative, model-specific): in the gCLM family the viscous blow-up threshold is a = 0
   exactly, approached as |a|^−2. Finer runs are in `results.json` (`chk`).
4. **Non-collapsing blow-ups (a ≥ 0.5)** keep a width of order one and blow up with or
   without viscosity, as the argument predicts (a = 1/2 matches the exact solution with T = π).
   At a = 1 the datum −sin x is an exact steady state of the De Gregorio equation; at a = 0.8
   nothing has blown up by t = 6.
5. **Taylor–Green vortex:** no sign of a singularity at Re = 100–800 (resolved) or 1600
   (under-resolved on 128³, used qualitatively). Peak enstrophy grows with Re as expected;
   the analyticity strip stays open and its minimum shrinks like Re^−0.76 over the resolved
   runs (Kolmogorov −3/4); peak spectral entropy grows like ~0.6 ln Re.
6. **Entropy view: negative result.** The Shannon entropy of the enstrophy spectrum counts
   active scales well for spread-out turbulence, but under-reports a localised collapse: in the
   Hou–Luo model it grows like 0.20 ln(1/ν) while ln(1/ℓ_min) grows like 0.62 ln(1/ν),
   because the collapsing region holds a vanishing share of the enstrophy. Local measures
   (ℓ_min, analyticity width δ, max |ω|) are the right diagnostics.

## Negative results and limits

- No resolved 2D Boussinesq / 3D axisymmetric **wall** computation: reflecting the wall into
  a periodic box makes the wall vorticity discontinuous and destroys spectral accuracy. A
  wall-resolving (Chebyshev or adaptive-mesh) solver is the next step.
- Fitted exponents depend on the window: ±0.1 for γ ≲ 1, more for the Hou–Luo model, whose c_ω
  has not reached 1.
- Taylor–Green at Re 1600 needs at least 256³; ours is 128³.

## Reproduce

    nprime navier --out navier/          # everything, ~40 min on 4 cores
    nprime navier --out /tmp/ns --quick  # ~1 min (CI)
    python -m nprime.ns_paper navier/    # numbers + tables + figures for the paper

Code: `nprime/ns_models.py` (solvers), `ns_analysis.py` (fits), `ns_study.py` (driver),
`ns_figs.py`, `ns_paper.py`. Tests: `tests/test_navier.py` (exact CLM blow-up time T = 2,
De Gregorio steady state, Hou–Luo collapse and viscous arrest, Taylor–Green energy balance).

## Key references

Constantin–Lax–Majda 1985; De Gregorio 1990; Okamoto–Sakajo–Wunsch 2008; Schochet 1986;
Sakajo 2003; Lushnikov–Silantyev–Siegel 2021 (arXiv:2010.01201); Chen–Hou–Huang 2021;
Luo–Hou 2014; Choi–Hou–Kiselev–Luo–Šverák–Yao 2017; Chen–Hou arXiv:2210.07191, 2305.05660,
PNAS 2025; Hou arXiv:2107.06509; Wang–Lai–Gómez-Serrano–Buckmaster PRL 2023; Wang et al.
arXiv:2509.14185; Constantin–Ignatova–Vicol arXiv:2602.17570 and 2609.20762; Córdoba–Martínez-Zoroa
arXiv:2410.22920; Alpöge–Buckmaster (forced blow-up, see Tao's blog 7 Sep 2026); Brachet et al.
1983; Sulem–Sulem–Frisch 1983; Bustamante–Brachet 2012.

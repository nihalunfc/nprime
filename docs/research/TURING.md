# Study T2: when do Turing patterns appear robustly?

Nihal Vellaramkallingal Sulaiman, Independent Researcher. First run 7 December 2026.
Code: `nprime/turing.py`, `nprime/turing_figs.py`; command `nprime turing --out DIR`
(about 25 minutes on 4 cores; `--quick` about 15 s, run in CI). Numbers: `docs/results/T2_turing.json`.
Figures: `docs/figures/turing/t01-t10`.

## The question

Turing (1952) showed that two chemicals that react and diffuse can turn a uniform tissue into
spots or stripes. The **robustness problem** (Maini et al. 2012) is that the mathematics asks for
finely tuned conditions: the inhibitor must diffuse much faster than the activator, and the
kinetic rates must sit inside a thin region of parameter space. Real embryos, skins and bacterial
lawns pattern reliably anyway. Which mechanisms widen the window, and how sharp is the onset of a
pattern when noise, cell-to-cell differences and the geometry of the tissue are included?

We test five mechanisms with one yardstick each, and we test the onset rule of the emergence
study (`EMERGENCE.md`: the group size needed to see a collective grows as
N\* = C · ε^−(2β+γ)) on a new system.

Labels: **Established** = textbook or published; **Replicated** = a published result we
reproduced; **Measured** = computed here; **Candidate-new** = not found in the literature we
checked; **Negative** = a mechanism that did not help.

## R1. Random kinetics: how often is there a pattern? (atlas)

Random Jacobians, entries log-uniform in [0.1, 10] with random signs; 60,000 draws per diffusion
ratio d for two species, 12,000 for three species with one immobile species (Marcon et al. 2016).
Deterministic pattern = the uniform state is stable, a bounded band of wavenumbers is unstable
(type I). Noise-driven pattern = everything is stable, but the linear-noise structure factor
S(k) (white noise, Lyapunov equation per wavenumber) has an interior peak at k > 0 at least
2x (or 10x) above S(0).

All shares are of the kinetics whose uniform state is stable (about 25% of draws for two
species, 10% for three).

| d | 2 sp.: Turing | 2 sp.: noise peak only, ≥2x | 2 sp.: noise peak only, ≥10x | 3 sp.: type I | 3 sp.: noise peak only, ≥2x | 3 sp.: type II (grid-scale) |
|---|---|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0.57% | 0.16% | 13.8% |
| 2 | 0.01% | 0.01% | 0 | 0.71% | 0.08% | 14.8% |
| 5 | 0.35% | 0.10% | 0.007% | 1.18% | 0.08% | 15.0% |
| 10 | 0.98% | 0.32% | 0.04% | 2.19% | 0.32% | 14.7% |
| 20 | 2.08% | 0.94% | 0.13% | | | |
| 50 | 4.15% | 2.29% | 0.31% | | | |
| 100 | 5.87% | 2.84% | 0.41% | 5.85% | 2.64% | 15.5% |

- **Replicated.** Two species never pattern at d = 1 and the share grows with d
  (Haas & Goldstein 2021). A third, immobile species allows patterns at equal diffusivities
  (Marcon et al. 2016), but most of its instabilities are type II (unbounded in wavenumber, the
  wavelength is set by the cell size), as Shaberi et al. (2024) also report.
- **Negative (mostly).** Intrinsic (white) noise does not rescue random kinetics where help is
  needed most. Weak noise-driven peaks (≥2x) add 30–55% on top of the deterministic share, but
  only where d is already large; sharp ones (≥10x) add 2–8%; at d = 1–2 they add essentially
  nothing for two species. The kinetics
  that do give a noise peak are strongly non-normal (median Henrici departure 0.81–0.90 against
  0.53–0.57 for kinetics without a peak), which agrees with the "giant amplification" mechanism of
  Biancalani, Jafarpour & Goldenfeld (2017); non-normality is needed, and random kinetics rarely
  have enough of it.

## R2. Robustness to 10% jitter, and a one-number law

Each patterning kinetic set is jittered 60 times (two species) by log-normal noise of 10% on
every rate and on d.

| d | 5 | 10 | 20 | 50 | 100 |
|---|---|---|---|---|---|
| Turing kinetics that stay Turing | 46% | 66% | 75% | 83% | 85% |
| Noise-peak kinetics that keep a peak | 7% | 6% | 12% | 22% | 36% |
| ... that keep any pattern (peak or Turing) | 32% | 34% | 56% | 59% | 66% |

**Margin law (Measured, simple).** For two species the Turing condition has a closed form, so
the log-distance to the threshold, m = ln(d / d_c), and its gradient over the log-rates are exact.
The share kept under jitter σ is predicted by

  P(keep) ≈ Φ(m / (σ |∇m|)) · Φ(det J / (σ |∇ det J|)) · Φ(−tr J / (σ |∇ tr J|)),

with no simulation. Against the jitter experiment: mean absolute error 0.067, 0.053, 0.045,
0.032, 0.027 and correlation 0.85, 0.93, 0.96, 0.97, 0.97 for d = 5, 10, 20, 50, 100.
The diffusion margin alone over-predicts robustness (figure t03 right): **at small d the
patterns are lost mostly because the jitter pushes the uniform state itself unstable (det J
or tr J changes sign), not because d falls below d_c.** Turing kinetics have to sit close to
the edge of kinetic stability, and this is the larger part of their fragility at small d.
The law is a first-order (delta-method) estimate and is elementary; we label the observation
about which constraint fails first as Measured.

## R3. Onset size under intrinsic noise: the emergence rule on a new system

Brusselator (a = 1.5, D_u = 1, D_v = 10), chemical Langevin equation with the linear-noise
covariance of its four reactions, Ω molecules per site, on a ring of 32 sites (about 3.5
wavelengths), a ring of 256 sites (about 28 wavelengths) and the giant component of an
Erdős–Rényi network (296 nodes, mean degree 4). The threshold b_c is computed exactly for each
domain from its Laplacian spectrum. Twin test as in the emergence study: Ω\*(ε) = the smallest Ω
at which the pattern amplitude at b_c(1+ε) is 4x the amplitude at b_c(1−ε).

**Prediction.** Above threshold the amplitude obeys A² ∝ ε (β = 1/2). Below it the noise-driven
variance is a sum over the Laplacian spectrum, Var = (1/(NΩ)) Σ_q C_uu(q), with C from the
Lyapunov equation of each mode. When many modes sit in the unstable band this sum behaves as
ε^−1/2 (the Brazovskii 1975 integral over a shell of critical modes), so γ_eff = 1/2; when one
mode is isolated, γ = 1. The onset rule then predicts

  Ω\* ∝ ε^−(2β+γ_eff) = ε^−3/2 (many modes)  →  ε^−2 (single mode).

| domain | Ω\* exponent, simulation (4x) | 2x test | spectral prediction (no fit) | Ω\* at ε = 0.02 / 0.12 (sim) |
|---|---|---|---|---|
| ring 256 | 1.55 | 1.56 | 1.55 | 3,500 / 230 |
| ring 32 | 1.62 | 1.61 | 1.63 | 4,200 / 240 |
| random network | 3.76 (fails) | 5.8 | 0.99 | 280,000 / 57 |

- The linear-noise variance below threshold matches the simulation to within 1–7% on both rings
  at every ε (figure t07).
- **Candidate-new.** The onset rule N\* ∝ ε^−(2β+γ) carries over to Turing patterns once γ is
  replaced by the Brazovskii exponent γ_eff, and the whole curve Ω\*(ε) is predicted from the
  Laplacian spectrum plus the measured amplitude A²(ε), with no fitted constant (within 10% at
  all 14 ring points). The local exponent γ_eff(ε) computed from the spectrum is 0.50 ± 0.01 for
  the 256-site ring over 0.002 < ε < 0.05 and climbs to 0.9 for the 32-site ring at ε = 0.001,
  the predicted crossover to a single isolated mode (figure t06).
- **Unexpected (flag).** On the random network the rule fails: below threshold the simulated
  variance is up to 800x the linear prediction at ε = 0.02. See R5.

## R4. Frozen cell-to-cell differences

Same model, no noise, but each site gets its own b_i = b(1 + h ξ_i) (ξ standard normal; u\* = a
does not depend on b, so all variance of u is pattern). Below threshold the frozen differences
pin a static pattern whose variance is the **static** response, Σ_q |A_q^−1 F|², which scales as
the square of the susceptibility: ε^−3/2 with many modes, ε^−2 with one. The largest tolerable
spread h\* (twin test 4x) should therefore scale as h\* ∝ ε^5/4 (many modes) to ε^3/2 (one mode),
or in "group size" terms N\* ∝ 1/h\*² ∝ ε^−5/2 to ε^−3, a steeper law than noise gives.

| domain | h\* exponent (sim) | static-response prediction | h\* at ε = 0.02 / 0.12 / 0.3 |
|---|---|---|---|
| ring 32 | 1.52 | 1.42 | 0.26% / 3.7% / 16% |
| ring 256 | 1.44 | 1.35 | 0.36% / 4.2% / 18% |

**Measured / Candidate-new.** A pattern 10% past its threshold is only distinguishable from
the pinned pattern 10% before it if the cells differ by less than about 3–4% in one rate. Frozen
heterogeneity therefore blurs the onset much more than noise does, and the measured exponent is
between the two predicted limits (the 256-site ring has not reached the many-mode limit at these
ε because the static sum converges more slowly than the noise sum). The prediction is within
about 20% of the simulated h\* at every point.

## R5. Networks: the onset becomes subcritical

Deterministic runs on the random network below the linear threshold, started either from the
uniform state plus 10^−3 noise or from a large random state (0.5):

| ε below threshold | 1% | 2% | 3.5% | 5% | 7% | 10% | 15% |
|---|---|---|---|---|---|---|---|
| network, large start: final variance | 0.36 | 0.31 | 0.20 | 0.12 | 0 | 0 | 0 |
| network, large start: nodes off the uniform state by >0.1 | 251 | 252 | 223 | 155 | 0 | 0 | 0 |
| network, tiny start | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| ring 256, either start | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

(0 means below 10^−24, i.e. the uniform state.)

**Replicated + Measured.** On a random network a large patterned state (covering 155–252 of the 296 nodes)
coexists with the uniform state below the linear threshold, so the onset
is subcritical and hysteretic (Nakao & Mikhailov 2010 found the same hysteresis in network
Turing patterns). On the rings the same kinetics are supercritical. This is why the twin test
fails on the network: below threshold, noise kicks the network into the localized patterned
state, and Ω\* grows much faster than any power from the linear theory.

**Answer to the robustness question (Hypothesis).** On a network, subcriticality makes the
pattern **more** robust in parameter space: once formed it survives down to 5% below the
linear threshold (it is gone at 7%), and noise is what nucleates it. On a line or sheet the pattern is
supercritical and its onset is sharp, and the window is set by the spectral laws above.

## What survived and what did not

1. **Survived, Candidate-new:** the emergence onset rule with the Brazovskii exponent,
   Ω\* ∝ ε^−3/2 → ε^−2, and its no-fit prediction from the Laplacian spectrum.
2. **Survived, Candidate-new:** frozen heterogeneity tolerance h\* ∝ ε^(5/4 … 3/2): cell-to-cell
   differences of a few % erase the onset of a pattern 10% past threshold.
3. **Survived, Measured:** the margin law for robustness, and the finding that kinetic stability
   (not the diffusion ratio) is the binding constraint at small d.
4. **Negative:** white intrinsic noise does not rescue random kinetics at small d.
5. **Flag:** on random networks the onset is subcritical, so noise triggers patterns well below
   the linear threshold.

## Literature checked

Turing 1952; Gierer & Meinhardt 1972; Brazovskii 1975 (JETP 41, 85); Swift & Hohenberg 1977
(PRA 15, 319); Crampin, Gaffney & Maini 1999 (Bull Math Biol 61, 1093); Page, Maini & Monk 2005
(Physica D 202, 95); Butler & Goldenfeld 2009 (PRE 80, 030902) and 2011 (PRE 84, 011112);
Biancalani, Fanelli & Di Patti 2010 (PRE 81, 046215); Nakao & Mikhailov 2010 (Nat Phys 6, 544);
Kondo & Miura 2010 (Science 329, 1616); Woolley et al. 2011 (PRE 84, 046216); Maini et al. 2012
(Interface Focus 2, 487); Asllani et al. 2014 (Nat Commun 5, 4517); Raspopovic et al. 2014
(Science 345, 566); Marcon et al. 2016 (eLife 5, e14022); Biancalani, Jafarpour & Goldenfeld 2017
(PRL 118, 018101); Karig et al. 2018 (PNAS 115, 6572); Diego et al. 2018 (PRX 8, 021071); Scholes
et al. 2019 (Cell Systems 9, 243); Krause et al. 2020 (J R Soc Interface 17, 20190621); Haas &
Goldstein 2021 (PRL 126, 238101); Vittadello et al. 2021 (Phil Trans A 379, 20200272); Shaberi,
Kappassov, Matas-Gil & Endres 2024 (arXiv:2410.11513).

We did not find the twin-test onset law, its Brazovskii exponent or the frozen-heterogeneity
exponent in these papers; they remain Candidate-new until an expert reader checks them.

## Real biological data

Not tested in this first run. Public image sets of zebrafish stripes, digit spacing or
synthetic bacterial patterns (Karig et al. 2018) would let the two scaling laws be checked
against measured pattern contrast; the sandbox used here cannot reach most data hosts. This is
the first next step.

## Next

- Real data: pattern contrast vs distance from threshold in Karig et al. (2018) colonies.
- Two-dimensional sheets (the Brazovskii shell is a ring in 2D; the exponent should stay 1/2).
- Growing domains (Crampin et al. 1999) under the same twin test.
- Network subcriticality: size of the bistable window against degree heterogeneity.

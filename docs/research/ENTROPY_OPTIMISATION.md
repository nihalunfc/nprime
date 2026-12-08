# Study C2: the universe as an entropy optimisation

N Prime, phase 7. Nihal Vellaramkallingal Sulaiman, 8 December 2026.
Code: `nprime cosmo-opt --chains cosmo/chains.npz --out cosmo_opt/` ([nprime/cosmo_opt.py](../../nprime/cosmo_opt.py),
figures [nprime/cosmo_opt_figs.py](../../nprime/cosmo_opt_figs.py)). It reads the posterior chains of study C1
(`nprime cosmo`, [COSMOLOGY.md](COSMOLOGY.md)): DESI DR2 BAO, Pantheon+ with full covariance, Planck 2018 distance priors,
seven data combinations, six dark-energy models. Numbers: [docs/results/C2_entropy_optimisation.json](../results/C2_entropy_optimisation.json).
Figures: [docs/figures/cosmo_opt](../figures/cosmo_opt). Runtime about 20 s once the C1 chains exist.

Labels: **Proven** (a mathematical identity or theorem, checked numerically), **Established** (textbook physics or a published
measurement), **Measured** (our analysis of public data), **Model** (holds inside a stated model), **Speculative**.

## The idea

The singularity at t = 0 cannot be described by general relativity, but it can be described by entropy: the early universe was in a
state of extraordinarily low entropy, the most structured state the cosmos has had. From there the universe spreads its energy toward
equilibrium. If that is right, cosmic history is an optimisation problem: what is maximised, under which constraints, along which path?
And can data-analytic and multi-dimensional methods test it against the measured expansion history?

## The objective and the constraints

State: the composition of a flat universe, Ω = (Ω_r, Ω_m, Ω_de) on the probability simplex, with equations of state
w = (1/3, 0, w_de) and the Hubble rate H. Clock: ln a (the number of e-folds).
Constraints: the Friedmann equations (energy conservation for each non-interacting fluid), flatness (ΣΩ = 1), the null energy condition
w ≥ −1 for each component, and the observed early state (CMB, BAO, supernovae).
Entropies:

* horizon (Bekenstein–Hawking) entropy of the apparent horizon, S_H = π (c/H)² / L_P²;
* the instantaneous de Sitter entropy of the current dark energy alone, S_dS = π (c/H_de)² / L_P², with H_de² = 8πGρ_de/3;
* matter, radiation and black-hole entropy from the Egan & Lineweaver (2010) budget;
* Penrose's bound: all matter in the observable universe in one black hole.

## Results

### R1. Cosmic history is a natural-gradient ascent (Proven)

For non-interacting fluids ρ_i' = −3(1 + w_i)ρ_i, so the fractions obey

  Ω_i' = Ω_i (f_i − f̄),  f_i = −3 w_i,  f̄ = Σ Ω_j f_j = −3 w_eff = 1 − 2q.

This is exactly the **replicator equation** of evolutionary game theory, with fitness −3w: the component with the most negative
pressure "wins". With constant w_i the replicator flow is the gradient of the mean fitness f̄ in the Shahshahani metric, which on the
simplex is the **Fisher–Rao information metric** (Hofbauer & Sigmund 1998; Harper 2009). So:

* cosmic history is steepest ascent of f̄ = 1 − 2q (that is, of the acceleration) in information geometry;
* **Fisher's fundamental theorem** gives dq/d ln a = −(9/2) Var_Ω(w) ≤ 0: with constant-w ingredients the universe can only accelerate
  more, never less;
* the Lyapunov function is the Kullback–Leibler divergence from the dark-energy corner,
  KL(δ_de ‖ Ω) = −ln Ω_de, and since Ω_de = H_de²/H², **ln(S_dS/S_H) = KL(δ_de ‖ Ω) exactly**, in every flat model.

The entropy deficit of the cosmic horizon, in nats, is an information distance between today's composition and the de Sitter state.
Numerical checks on the ΛCDM fit: the replicator ODE reproduces the closed-form fractions to 1e−6, Fisher's theorem holds to 3e−5
(finite differences), KL equals the entropy deficit to 7e−15, q and KL are monotone. Figure co01.

The Friedmann/Lotka–Volterra connection was noted by Perez, Füzfa, Carletti, Mélot & Guedezounme (2014, "The Jungle Universe");
the replicator/Fisher–Rao reading, Fisher's theorem for q and the KL = ln(S_dS/S_H) identity are, as far as we found, new here.
They are rewritings of general relativity, not new physics: their value is that they say exactly what is being optimised.

### R2. Does the real universe follow the gradient? A Price-equation test (Measured)

When w_de changes in time the fitness drifts, and the Price equation splits the change of q into two parts:

  dq/d ln a = −(9/2) Var_Ω(w)  [selection, always ≤ 0]  +  (3/2) Ω_de dw_de/d ln a  [drift].

ΛCDM has no drift: q falls monotonically. A rising q today (acceleration slowing down) means dark energy is not a constant-fitness
component. Over 600 posterior samples per model and data set (figure co02):

| Data | w0wa: P(q rising today) | q0 (w0wa) | selection / drift today |
|---|---|---|---|
| BAO+CMB | 0.97 | +0.12 (−0.11, +0.32) | −0.16 / +1.74 |
| BAO+BBN | 0.90 | +0.14 (−0.18, +0.37) | −0.15 / +1.99 |
| BAO+CMB+SN (main) | 0.35 | −0.38 (−0.43, −0.32) | −0.70 / +0.59 |
| BAO+CMB+SN+SH0ES | 0.41 | −0.42 | −0.73 / +0.67 |
| BAO+BBN+SN | 0.14 | −0.43 | −0.74 / +0.23 |
| CMB+SN | 0.26 | −0.45 | −0.84 / +0.27 |

ΛCDM, wCDM and Tsallis/Barrow give P = 0 in every data set. So: **with supernovae included, the measured history is consistent with
steepest ascent (drift smaller than selection)**. DESI BAO without supernovae prefers a drift strong enough to stop the acceleration
(q minimum at z ≈ 0.40, about 2σ one-sided). This is the "slowing acceleration" signal reported by Shafieloo, Sahni & Starobinsky
(2009), Wang, Yu & Wu (2025) and Deng Wang (2025), here identified as a violation of Fisher's theorem.

### R3. The horizon entropy turns toward its maximum exactly when acceleration starts (Proven in ΛCDM; Measured)

S_H(t) grows convexly in the matter era and concavely later (figure co03a). The sign of d²S_H/dt² is the sign of
d/d ln a [ln(1 + w_eff) − ln H]. In ΛCDM without radiation this vanishes at **Ω_Λ = 1/3**, which is also where q = 0. So the moment the
universe began to accelerate is the moment its horizon entropy began to saturate, and at that moment the horizon held exactly one third
of its final entropy. With radiation the two redshifts differ by Δz = 4 × 10⁻⁴ (z = 0.664 for BAO+CMB+SN). For the w0wa fits the two
events separate (entropy inflection at z ≈ 0.13 with Ω_de ≈ 0.61, acceleration onset at z ≈ 0.69), so "inflection = onset" is a
signature of a cosmological constant. It depends on d²H/dt², like the jerk parameter, and could be tested with Euclid/DESI DR3.

### R4. Greedy versus bounded (Proven)

At the same state today, the horizon entropy at any later time is larger for larger w (H falls faster): +100 Gyr gives
ln(S/S_today) = 0.36 for Λ, 1.63 for w = −0.9, 4.89 for w = 0. So **a greedy (steepest-entropy-ascent) universe would have no dark
energy**. Only w → −1 gives a finite maximum (S_dS = S_today/Ω_Λ = 1.43 S_today). A single fluid with constant w > −1 has H ∝ 1/t and
S_H ∝ t², convex forever, so the Pavón–Radicella condition (S'' < 0 at late times, as for an ordinary system approaching equilibrium)
holds only if w → −1 with Λ_eff > 0. The real universe is a *bounded* optimiser: it ascends toward a finite ceiling, not as fast as
possible. Figure co03b.

### R5. Not the shortest path: the information clock (Proven for ΛCDM; Model for extrapolations)

The Fisher–Rao speed of the composition is ds/d ln a = 3 sd_Ω(w). From a = 10⁻⁹ to 10⁵ the ΛCDM path has length **1.95 π**, while the
geodesic from the radiation corner to the Λ corner is π: efficiency 0.51. The universe takes a detour past the matter corner, and that
detour, the matter era, is where all stars, black holes and structure are made. Today 81 % of the total distance has been travelled;
half was done by z = 9.6. The w0wa fit (CPL continued) travels 2.54 π and does not end at the Λ corner. Figure co07.

### R6. Multi-dimensional analysis of 900 fitted histories (Measured)

* **Functional PCA** of q(z), 0 ≤ z ≤ 3, over 150 posterior samples from each of six models (BAO+CMB+SN): PC1 carries 68 % of the
  variance, PC2 16 %, eight components reach 99 %. PC1 is the drift axis: Λ-like models sit at 0 (ΛCDM −0.01, THDE −0.01, wCDM +0.02),
  w0wa at +0.27 ± 0.11 and holographic DE at −0.27. PC2 picks out the sign-switching Λ. Figure co04a.
* **Diffusion map** (Coifman–Lafon, α = 1) of 2,400 pooled cosmic states (Ω_r, Ω_m, Ω_de, w_eff, q) from z = 3000 to a = 4: the
  slowest data-driven coordinate ψ₁ orders states like ln a (|Spearman ρ| = 0.999), ln S_H (0.998) and the entropy deficit KL (0.982).
  The state cloud is three-dimensional (73 %, 22 %, 5 % of variance), one direction dominating. Figure co04b.
* Reading: the data-driven "arrow" of the state space is horizon entropy, but it is indistinguishable from ln a here; the method finds
  an arrow, it does not decide what causes it.

### R7. The entropy ledger and the Weyl curvature hypothesis (Established inputs; Model history)

* Observable universe (ΛCDM fit): matter mass 4.5 × 10²³ M_☉; all of it in one black hole would hold **10^124.3 k_B**. The de Sitter
  horizon holds 10^122.50, the apparent horizon today 10^122.34.
* Contents today (Egan & Lineweaver 2010, Table 1, observable universe): 3.1 × 10¹⁰⁴, dominated by supermassive black holes. Before
  stars (z ≳ 20) only photons and neutrinos, 1.1 × 10⁹⁰ (5.4 × 10⁸⁹ + 5.2 × 10⁸⁹). So **S/S_max rose from 10^−34.3 to 10^−19.8**;
  Penrose's odds for the initial state are 10^(−10^124.0). (v0.1 of this note took the photon, neutrino and star entries from
  Egan & Lineweaver's Table 2, which is the interior of the cosmic event horizon, and the black holes from Table 1; the review of
  8 Dec 2026 put all entries on the observable universe.)
* **Expansion itself produces no entropy**: photons and neutrinos keep 1.1 × 10⁹⁰ in the comoving volume of today's observable universe as they cool (adiabatic). The
  entropy growth comes from gravity: clumping, stars, black holes, and the horizon. This is where the "energy spreads uniformly" picture
  breaks: for gravity the uniform state is the *minimum*, not the maximum.
* Weyl proxy (Penrose 1979): rms matter clumping on 8 Mpc/h, σ8(z) = 0.81 D(z), was 1.2 × 10⁻³ at recombination and 0.81 today
  (figure co06). In the entropy language the t = 0 state is "maximally structured" only in this gravitational sense: matter was
  in thermal equilibrium (maximal entropy for matter) while the gravitational field was as smooth as it could be (Weyl ≈ 0).

### R8. Which Λ does entropy prefer? (Model)

Following the causal entropic principle (Bousso, Harnik, Kribs & Perez 2007): weight each value of Λ by the entropy produced by
dust-reprocessed starlight inside the observer's causal diamond, with a flat prior in Λ and the observed star-formation history
(Madau & Dickinson 2014) in cosmic time.
(A) Λ changes only the diamond: P(Λ < Λ_obs) = 0.29, median 3.0 Λ_obs, 68 % range 0.42–22 Λ_obs.
(B) Λ also suppresses halo formation (Press–Schechter, σ = 1.5): P = 0.38, median 1.7 Λ_obs, range 0.28–8.4 Λ_obs.
The observed Λ is typical of entropy-weighted universes, as Bousso et al. found. Figure co05.

### R9. The end state (Proven conditions; Measured fractions)

With BAO+CMB+SN: ΛCDM and THDE approach a finite maximum in 100 % of samples; w0wa does in 0 % (CPL continued: S_H concave at late times
in 0.5 %; w frozen at w0: 0.3 %); wCDM in 3 %. If the universe is an optimiser with a finite optimum, **w(a) must return to −1**.

## Predictions

1. **P1 (Fisher's theorem).** If dark energy is a cosmological constant, q(z) has no minimum at z > 0. DESI DR3 and Euclid BAO
   together with supernovae decide whether the BAO-only drift (97 %) survives. A confirmed acceleration peak falsifies the
   constant-fitness optimiser.
2. **P2 (bounded optimum).** If the horizon entropy approaches a maximum, any present departure from w = −1 is transient: w(a) turns back
   toward −1 and Λ_eff > 0. A thawing field that keeps thawing means no equilibrium at all.
3. **P3 (inflection = onset).** For Λ the horizon-entropy inflection and the acceleration onset coincide to Δz < 10⁻³ (at Ω_Λ = 1/3).
4. **P4 (entropy-weighted Λ).** Λ_obs sits at the 29th–38th percentile of the entropy-weighted distribution.

## Where the idea breaks

* **Cooling is not the optimiser.** Homogeneous expansion is adiabatic. Entropy is made by gravity and horizons.
* **Uniform is not maximal for gravity.** Gravitating systems have negative heat capacity: they heat up and gain entropy by clumping.
  The equilibrium of the cosmos is first black holes, and after they evaporate the de Sitter vacuum at T = ħH/2πk_B ≈ 2.2 × 10⁻³⁰ K, which is
  uniform again only at the horizon level.
* **Not greedy, not shortest.** Steepest horizon-entropy ascent would pick no dark energy (R4); the path is twice the geodesic (R5). What
  the universe does maximise, in the exact sense of R1, is −q in the Fisher–Rao geometry, with the entropy deficit as its Lyapunov
  function.
* **The identity is not an explanation.** R1 is a rewriting of general relativity; it does not say *why* the initial state was smooth.
  The past hypothesis stays an input.
* **t = 0 is not resolved.** Translating the singularity into "minimum gravitational entropy" describes it; it does not remove it.
  Whether an ordering of states exists before or without a clock is treated in the companion study
  ["Does motion make time, or does time make motion?"](https://nihalsulaiman.com/n-prime/origin-of-time/).
* **Horizon entropy is observer-dependent.** S_H belongs to the observer's horizon, not to a global system.
* **CCC (Penrose 2010)** identifies the de Sitter end with the next big bang. It needs ~10^122 k_B of horizon entropy to be discarded at
  each crossover; claimed "Hawking points" in the CMB are disputed (Jow & Scott 2020). Speculative.

## Link to the time count (Q1)

Planck ticks per Hubble time = t_H/t_P = sqrt(S_H/π): 8.37 × 10⁶⁰ today, 1.00 × 10⁶¹ in the de Sitter end (checked against 1/(H0 t_P)).
The Fisher–Rao length of R5 counts distinguishable compositions: with resolution δ the cosmic composition has passed through about
L/δ distinguishable states (Wootters 1981), 81 % of them already. Speculative bridge to N_T in the flagship paper
([QUANTITY_OF_TIME.md](QUANTITY_OF_TIME.md)).

## References

Bousso, Harnik, Kribs & Perez 2007 (PRD 76, 043513); Egan & Lineweaver 2010 (ApJ 710, 1825); Fisher 1930; Harper 2009
(arXiv:0911.1383); Hofbauer & Sigmund 1998 (Evolutionary Games and Population Dynamics); Jow & Scott 2020 (JCAP 03, 021);
Madau & Dickinson 2014 (ARA&A 52, 415); Pavón & Radicella 2013 (GRG 45, 63, arXiv:1209.3004); Penrose 1979 (in General Relativity:
an Einstein Centenary Survey); Penrose 2010 (Cycles of Time); Perez et al. 2014 (GRG 46, 1753, arXiv:1306.1037); Price 1970 (Nature
227, 520); Shafieloo, Sahni & Starobinsky 2009 (PRD 80, 101301); Wang, Yu & Wu 2025 (arXiv:2507.22575); D. Wang 2025
(arXiv:2504.15635); Wootters 1981 (PRD 23, 357); Coifman & Lafon 2006 (ACHA 21, 5).

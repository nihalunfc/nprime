# Study C1: Einstein's constant, Boltzmann's entropy and the horizon clock

N Prime, phase 7. Nihal Vellaramkallingal Sulaiman, 7 December 2026.
Code: `nprime cosmo --out cosmo/` ([nprime/cosmo.py](../../nprime/cosmo.py), figures [nprime/cosmo_figs.py](../../nprime/cosmo_figs.py)).
Numbers: [docs/results/C1_cosmology.json](../results/C1_cosmology.json). Figures: [docs/figures/cosmo](../figures/cosmo).
Runtime about 10 minutes on 4 cores (42 adaptive-Metropolis chains of 12,000 steps).

Labels: **Proven** (a mathematical identity), **Established** (textbook physics or a published measurement we reproduce),
**Measured** (our fit to public data), **Model** (holds inside a stated model), **Speculative**.

## The questions

1. **Einstein's constant.** Is the cosmological constant Λ a constant, or does dark energy evolve, as DESI's 2025 baryon acoustic
   oscillation (BAO) data hint? Does any entropy-motivated (holographic) model of dark energy do better?
2. **The Hubble tension.** Supernovae calibrated by Cepheids (SH0ES) give H0 ≈ 73 km/s/Mpc; BAO and the CMB give ≈ 68. Does any of
   these models close the gap?
3. **Boltzmann's entropy.** How far is the universe from maximum entropy, what does the past hypothesis cost, does the expansion obey the
   generalised second law, and what does each fitted future say about the Boltzmann-brain problem?
4. **The link to entropy-based time (study T1b).** If time is counted by entropy, the cosmic horizon is a natural clock. Does it stop?

## Data (all public, nothing large committed)

* **Pantheon+SH0ES** (Brout et al. 2022, Scolnic et al. 2022; Riess et al. 2022): 1701 light curves and the full 1701×1701 STAT+SYS
  covariance (33 MB), downloaded at run time to `~/.cache/nprime/cosmo`. Uncalibrated fits use the 1590 Hubble-flow supernovae with
  z > 0.01 with the absolute magnitude marginalised analytically. SH0ES fits use those plus the 77 Cepheid-host calibrators.
* **DESI DR2 BAO** (DESI Collaboration 2025, arXiv:2503.14738): 13 numbers (D_V, D_M, D_H over r_d at seven redshifts) and their
  covariance, from the public Cobaya `bao_data` repository; a 3 kB copy ships in `nprime/data/desi_dr2`.
* **Planck 2018 distance priors** R, l_A, ω_b (Chen, Huang & Wang 2019, TT,TE,EE+lowE, n_s marginalised).
* **BBN**: ω_b = 0.02218 ± 0.00055 (the prior DESI uses), for fits without the CMB.

Checks of the code (all in `tests/test_cosmo.py`): extended models reduce exactly to ΛCDM at their ΛCDM point; matter-only distances
match the closed form; at the Planck 2018 best fit the code returns r_s(z*) = 144.44 Mpc (Planck: 144.43), r_d = 147.2 Mpc and
R = 1.7496. The Hu–Sugiyama z* fit is rescaled by 0.998 so that it gives Planck's z* = 1089.92. CMB-only ΛCDM returns
Ω_m = 0.316, h = 0.674 (Planck: 0.315, 0.674). With BAO+CMB+SN the CPL fit gives w0 = −0.85 ± 0.06, wa = −0.56 ± 0.21, close to
DESI's own −0.84, −0.62 for DESI+CMB+Pantheon+. Our compressed CMB is weaker than the full Planck likelihood, so our evidence for
evolving dark energy is a little lower than DESI's (2.2σ against their 2.8σ).

## Models (flat; photons, relativistic neutrinos and one 0.06 eV neutrino included)

| Model | Extra parameter | What it is |
|---|---|---|
| ΛCDM | none | Einstein's cosmological constant |
| wCDM | w | constant equation of state |
| w0waCDM | w0, wa | w(a) = w0 + wa(1 − a), the form DESI uses |
| HDE (Li 2004) | c | ρ_de = 3c²M_p²/L², L = future event horizon: the holographic (entropy-bound) model |
| THDE | δ | horizon entropy S ∝ A^δ (Tsallis; Barrow is δ = 1 + Δ/2 ≤ 1.5) with the Hubble horizon as cutoff, so ρ_de ∝ H^(4−2δ); δ = 2 is exactly Λ |
| ΛsCDM | z† | Λ switches sign from negative to positive at z† (Akarsu et al.), proposed for the Hubble tension |

## Result 1. Model comparison (Measured)

Δχ² against ΛCDM at the best fit, with ΔAIC in brackets (negative = better than ΛCDM). The ΛCDM column gives its χ².

| Data | ΛCDM | wCDM | w0waCDM | HDE (Li) | Tsallis/Barrow | ΛsCDM |
|---|---|---|---|---|---|---|
| BAO+BBN | χ² 10.3 | -1.3 (+0.7) | -4.7 (-0.7) | -0.3 (+1.7) | -0.9 (+1.1) | +0.0 (+2.0) |
| BAO+CMB | χ² 14.6 | -0.6 (+1.4) | -7.8 (-3.8) | +22.4 (+24.4) | -1.2 (+0.8) | -3.6 (-1.6) |
| CMB+SN | χ² 1403.5 | -0.7 (+1.3) | -0.9 (+3.1) | +1.5 (+3.5) | -0.7 (+1.3) | +0.5 (+2.5) |
| BAO+BBN+SN | χ² 1416.2 | -4.7 (-2.7) | -4.9 (-0.9) | -3.5 (-1.5) | -4.1 (-2.1) | +0.0 (+2.0) |
| BAO+CMB+SN | χ² 1420.2 | -0.7 (+1.3) | -7.3 (-3.3) | +47.1 (+49.1) | -0.0 (+2.0) | -3.9 (-1.9) |
| BAO+CMB+SN+SH0ES | χ² 1498.0 | -1.3 (+0.7) | -8.9 (-4.9) | +52.0 (+54.0) | -3.1 (-1.1) | -7.9 (-5.9) |
| SN+SH0ES | χ² 1452.0 | -0.3 (+1.7) | -0.3 (+3.7) | -0.3 (+1.7) | -0.3 (+1.7) | -2.7 (-0.7) |

Posteriors for BAO+CMB+SN (Planck priors + DESI DR2 + Pantheon+):

- **ΛCDM**: Om = 0.303 ± 0.004, h = 0.6835 ± 0.0031, ob = 0.02252 ± 0.00013
- **wCDM**: Om = 0.3058 ± 0.0051, h = 0.6791 ± 0.0057, ob = 0.02255 ± 0.00013, w = -0.9784 ± 0.023
- **w0waCDM**: Om = 0.3122 ± 0.0058, h = 0.6759 ± 0.0059, ob = 0.02242 ± 0.00013, w0 = -0.8495 ± 0.055, wa = -0.558 ± 0.21
- **HDE (Li)**: Om = 0.2982 ± 0.0049, h = 0.6786 ± 0.0057, ob = 0.02285 ± 0.00013, c = 0.7194 ± 0.026
- **Tsallis/Barrow**: Om = 0.3033 ± 0.0047, h = 0.6828 ± 0.0056, ob = 0.02253 ± 0.00014, delta = 1.991 ± 0.047
- **ΛsCDM**: Om = 0.304 ± 0.0039, h = 0.686 ± 0.0032, ob = 0.02238 ± 0.00013, zdag = 2.989 ± 0.44

What this says:

* **Evolving dark energy (w0wa) is preferred at about 2.2σ** whenever BAO is combined with the CMB (Δχ² = −7.3 to −8.9 for two
  extra parameters). Without the CMB, BAO+BBN gives −4.7 and BAO+BBN+SN −4.9. CMB+SN alone sees nothing (−0.9). So the hint needs
  DESI's BAO; this matches DESI's finding. BIC, which penalises parameters harder with 1600 points, still prefers ΛCDM (ΔBIC = +7.5).
  **Not decided.**
* **Holographic dark energy (Li 2004) is ruled out** once BAO and the CMB are combined: Δχ² = +22 (BAO+CMB) and +47 (BAO+CMB+SN).
  It fits BAO+BBN+SN well (−3.5) but needs ω_b = 0.0228, 3.3σ above the Planck value, and a high H0 from BAO+CMB that SN then refuse.
  The entropy-bound idea, in its best-known form, fails.
* **Tsallis/Barrow horizon entropy with a Hubble cutoff returns δ = 1.99 ± 0.05,** that is, exactly the Λ point δ = 2.
  The data re-measure Einstein's constant and leave no room for the deformation. **Barrow's range δ ≤ 1.5 is excluded at more than
  10σ** in this cutoff.
* **Sign-switching Λ** finds z† = 3.0 ± 0.4 and Δχ² = −3.9 (BAO+CMB+SN), but does not move H0 (68.6 ± 0.3).

## Result 2. The Hubble tension survives every model (Measured, a negative result)

H0 in km/s/Mpc (median ± sd):

| Data | ΛCDM | wCDM | w0waCDM | HDE (Li) | Tsallis/Barrow | ΛsCDM |
|---|---|---|---|---|---|---|
| BAO+BBN | 68.5 ± 0.5 | 66.3 ± 2.1 | 64.1 ± 2.0 | 64.4 ± 2.4 | 66.7 ± 2.4 | 68.5 ± 0.5 |
| BAO+CMB | 68.4 ± 0.3 | 69.1 ± 0.9 | 63.5 ± 1.8 | 72.7 ± 1.3 | 69.2 ± 0.8 | 68.7 ± 0.3 |
| CMB+SN | 67.1 ± 0.5 | 66.6 ± 0.8 | 67.2 ± 1.3 | 64.7 ± 0.7 | 66.6 ± 0.9 | 67.9 ± 0.8 |
| BAO+BBN+SN | 68.5 ± 0.5 | 66.5 ± 1.2 | 66.8 ± 1.8 | 63.8 ± 1.2 | 66.0 ± 1.6 | 68.5 ± 0.6 |
| BAO+CMB+SN | 68.3 ± 0.3 | 67.9 ± 0.6 | 67.6 ± 0.6 | 67.9 ± 0.6 | 68.3 ± 0.6 | 68.6 ± 0.3 |
| BAO+CMB+SN+SH0ES | 68.8 ± 0.3 | 69.3 ± 0.5 | 69.0 ± 0.5 | 69.3 ± 0.5 | 69.5 ± 0.5 | 69.1 ± 0.3 |
| SN+SH0ES | 73.6 ± 1.0 | 73.5 ± 1.0 | 73.2 ± 1.0 | 73.4 ± 1.0 | 73.7 ± 1.0 | 73.5 ± 1.0 |
| tension SH0ES vs BAO+CMB+SN | 5.1σ | 4.8σ | 4.7σ | 4.8σ | 4.7σ | 4.8σ |

SH0ES-calibrated supernovae give 73.2–73.7 in every model, because the supernova shape barely depends on dark energy below z ≈ 0.15.
BAO+CMB+SN gives 67.6–68.6. **The gap stays at 4.7–5.1σ in all six models.** Holographic DE reaches H0 = 72.7 from BAO+CMB alone, but
only by fitting those data badly (Δχ² = +22), and adding supernovae pulls it back to 67.9. Late-time dark energy, with or without
entropy motivation, does not fix the Hubble tension; the sound horizon r_d would have to change (early-universe physics), as other
groups have argued.

## Result 3. Einstein's Λ in Planck units (Measured + Established)

* Λ = 1.141 × 10⁻⁵² m⁻², or Λ L_P² = (2.981 ± 0.044) × 10⁻¹²², so the vacuum energy is 10^−122.9 of the Planck density:
  the famous 10¹²² gap with a naive quantum-field estimate.
* The holographic bound (Cohen, Kaplan & Nelson 1999) says a region of size L cannot hold more vacuum energy than a black hole of the
  same size, ρ ≲ M_p²/L². With L = c/H0 this gives the right order of magnitude. That explains the size of Λ only in the sense that
  ρ_Λ ~ ρ_crit today, which is the coincidence problem again. (Established.)
* **CosMIn (Padmanabhan & Padmanabhan 2013)** predicts Λ L_P² = (3/4)·β⁻²·C·exp(−24π²μ) with μ = 1, and quoted 3.39 × 10⁻¹²² for
  inflation at 1.16 × 10¹⁵ GeV. Our measured value is 12% lower, so with μ = 1 the inflation scale must be **V^(1/4) = 1.12 × 10¹⁵ GeV**,
  which means a **tensor-to-scalar ratio r ≈ 1.5 × 10⁻⁶**. **Testable consequence:** a detection of primordial gravitational waves with
  r ≳ 10⁻³ (LiteBIRD, CMB-S4 range) would rule out CosMIn with μ = 1 unless the order-one factors change. (Model.)

## Result 4. Boltzmann's ledger (Established numbers, our fit)

* Apparent-horizon (Bekenstein–Hawking) entropy today: S_H = π(c/H0)²/L_P² = 2.20 × 10¹²² k_B.
* ΛCDM's de Sitter maximum: S_dS = 3.16 × 10¹²² k_B (10^122.50).
* **Identity (Proven, inside ΛCDM): S_H(today)/S_dS = Ω_Λ = 0.697.** Because S ∝ H⁻² and H_∞² = H0²Ω_Λ, the horizon has already reached
  70% of its final entropy.
* Everything inside the horizon (Egan & Lineweaver 2010): 3.1 × 10¹⁰⁴ k_B, dominated by supermassive black holes. The universe is
  10^18 times below its horizon entropy.
* **Past hypothesis.** A fluctuation from maximum entropy to the present state has odds of about exp(−S_dS) = 10^(−1.37 × 10¹²²),
  Penrose's famous number recomputed with these data.
* The horizon-entropy clock ticks at dS_H/dt = 2 S_H H0 (1 + q0) = 4.4 × 10¹⁰⁴ k_B per second today (q0 = −0.545).

## Result 5. The generalised second law along the fitted histories (Measured + Model)

The horizon entropy grows if and only if dH/dt ≤ 0, that is q ≥ −1 (total fluid not phantom). Checked on 300 posterior samples per model
from z = 1000 to today: **every model obeys it in the past (100% of samples), including w0wa, whose dark energy alone is phantom
(w < −1) above z ≈ 0.4.** Matter keeps the total fluid non-phantom: the phantom phase is hidden from the second law.

The future is a different matter ([cs05](../figures/cosmo/cs05_entropy_clock.jpg)):

| Fitted model (BAO+CMB+SN) | Fate of the horizon entropy | Samples |
|---|---|---|
| ΛCDM, THDE | rises to the de Sitter maximum S_dS = 10^122.5 | 100% |
| w0waCDM, CPL continued | grows without bound (dark energy thins, H → 0) | 99.7% |
| w0waCDM, w frozen at w0 after today | grows without bound | 99.7% |
| wCDM | grows without bound 75%, de Sitter 7%, phantom 17% | 300 samples |
| HDE (Li) | **shrinks: phantom, Big Rip in 47 (+8/−6) billion years** | 100% |

**Unexpected (flagged):** the holographic model, built from the horizon-entropy bound, is the one model whose fit violates the
generalised second law for the apparent horizon in the future (q → −1.39). Holographic DE is both excluded by the data and
thermodynamically inconsistent in this sense. The paradox has been noticed for phantom fluids before; the number here is ours.

## Result 6. Boltzmann brains depend on an extrapolation (Model, Speculative where marked)

The Boltzmann-brain problem (Dyson, Kleban & Susskind 2002; Albrecht & Sorbo 2004; Page 2006; Carroll 2017) needs a universe that
settles into eternal de Sitter space with finite entropy S_dS and temperature T = H/2π. There, given Poincaré recurrence times of order
exp(10^122.5), random fluctuations into observers eventually outnumber ordinary ones.

* **ΛCDM and THDE fits:** the problem is present.
* **DESI-preferred w0wa fits (either extrapolation):** S grows without bound and T → 0. There is no maximum-entropy equilibrium,
  and the fluctuation rate per horizon volume, roughly exp(−E/T), collapses. The problem as usually posed does not arise.
* **HDE fit:** a Big Rip in ~47 Gyr ends everything long before any fluctuation (but the model is excluded).

So the data, at their present 2.2σ preference for evolving dark energy, lean towards a universe without Boltzmann brains, but **this
rests on extrapolating w(a) far beyond z = 0, where no data exist.** We state it as a model statement, not a result.

## Result 7. Entropic time and the cosmic clock (Model / Speculative)

In the entropy-based time model (study T1b, page /n-prime/entropic-time/), time is the count of irreversible records, and the clock stops
when entropy stops growing (development D6, "heat death"). Taking the horizon entropy as the cosmic record count:

* ΛCDM: the clock is 70% of the way to its end (S/S_max = Ω_Λ). It never stops in finite time, but its rate decays like e^(−3H_∞t)
  and the remaining 30% is spent within a few Hubble times. **Entropic time effectively freezes**, as D6 proposed.
* DESI-preferred w0wa: the clock never saturates; entropic time runs forever.
* Phantom futures (HDE): the clock runs backwards before the rip. If time is entropy, that is not a physical future, which reads as a
  second argument against phantom energy.

## Approaches that gave nothing (negative results, recorded on purpose)

1. **Padmanabhan's "emergence of cosmic space"** (dV/dt = L_P²(N_sur − N_bulk)) reproduces exactly the Friedmann acceleration equation
   of general relativity. With distances alone it cannot be told apart from ΛCDM: no test is possible with this data. (Proven.)
2. **Late-time dark energy and the Hubble tension:** no model reduces the gap below 4.7σ (Result 2).
3. **Barrow/Tsallis entropy with the Hubble cutoff** only works at δ = 2, which is Λ itself (Result 1).
4. **Holographic DE (Li)**: excluded at Δχ² = +47 (Result 1).
5. **Sign-switching Λ**: mild χ² gain, no H0 gain.
6. **A general entropic clock law** dS/dt ∝ (S_max − S) is not a new model: ΛCDM already obeys
   d(H⁻²)/dt = 3(H_∞²/H)(H_∞⁻² − H⁻²) exactly, so any "relaxation to maximum entropy" with this rate is ΛCDM rewritten. (Proven.)

## Limitations

Compressed CMB (distance priors, n_s marginalised) instead of the full Planck likelihood; the drag-epoch sound horizon r_d from DESI's
calibrated fitting formula (accurate to ~0.1%); flat universe; no perturbation data (growth, S8); adaptive Metropolis with 12,000 steps
per chain (acceptance 0.16–0.36). The HDE and THDE perturbations are not modelled, so their CMB fit through distance priors is a
background-level test.

## References

Bekenstein (1973) PRD 7, 2333 · Gibbons & Hawking (1977) PRD 15, 2738 · Penrose (1989) The Emperor's New Mind ·
Hu & Sugiyama (1996) ApJ 471, 542 · Cohen, Kaplan & Nelson (1999) PRL 82, 4971 · Haario, Saksman & Tamminen (2001) Bernoulli 7, 223 ·
Dyson, Kleban & Susskind (2002) JHEP 10, 011 · Albrecht & Sorbo (2004) PRD 70, 063528 · Li (2004) PLB 603, 1 ·
Page (2006) hep-th/0610079 · Egan & Lineweaver (2010) ApJ 710, 1825 · Padmanabhan (2012) arXiv:1206.4916 ·
Padmanabhan & Padmanabhan (2014) IJMPD 23, 1430011 (arXiv:1302.3226) · Pavón & Radicella (2013) GRG 45, 63 ·
Boddy, Carroll & Pollack (2016) arXiv:1505.02780 · Carroll (2017) arXiv:1702.00850 · Tavayef et al. (2018) PLB 781, 195 ·
Chen, Huang & Wang (2019) JCAP 02, 028 · Saridakis (2020) PRD 102, 123525 · Akarsu et al. (2021) PRD 104, 123512 ·
Brout et al. (2022) ApJ 938, 110 · Scolnic et al. (2022) ApJ 938, 113 · Riess et al. (2022) ApJL 934, L7 ·
DESI Collaboration (2024) arXiv:2404.03002 · DESI Collaboration (2025) arXiv:2503.14738 · Chaudhary et al. (2026) arXiv:2611.23340.

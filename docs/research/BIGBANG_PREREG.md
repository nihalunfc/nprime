# Study BB1 pre-registration: an entropy–time account of the cosmos

Registered 2026-12-14, 20:10 UTC (3:10 PM Toronto), before any of the fits
below were run. Code: `nprime/bigbang.py`. Results will go to
`docs/results/BB1_bigbang.json`, whatever they say.

## The account being tested (summary)

Built on the time–entropy theory (time = count of distinguishable instants,
direction = entropy production, axioms A1–A4 in `TIME_THEORY.md`) and on
studies T3 (finite entropic past, Janus point), C1 (cosmology fits),
C2 (Friedmann = replicator / Fisher–Rao ascent), S2 (density is not order)
and R1 (relativity of entropy).

* **Origin (O).** The Big Bang is the entropy minimum of the universe and the
  first instant of its time count, not a moment inside a prior time. Two
  arrows point away from it (Janus point). Nothing survives from "before"
  as a record.
* **Expansion (E).** Expansion is the horizon's entropy ascent. Rule E-weak:
  the apparent-horizon entropy never falls, so H never grows (no phantom
  total expansion, at any past or future epoch). Rule E-strong: every
  component's own entropy current runs forward, so no component is phantom
  (w_i >= -1 for every fluid, the null energy condition per component).
* **Dark energy (D).** Lambda is the entropy budget of the final state
  (S_dS = 3 pi / (Lambda l_P^2)). Any departure from a constant is a relaxation
  of the vacuum toward that final state, so the dark-energy density can only
  fall with time (w_DE >= -1). Model "erde" (entropic relaxation dark energy):
  rho_DE = rho_inf + rho_x (S_H / S_H0)^(-eps), S_H the apparent-horizon entropy
  (so rho_x term ~ H^(2 eps)).
* **Dark matter (M).** Two readings are tested, not assumed: (M1) entropic
  (horizon) gravity supplies the missing pull with acceleration scale
  a0 = c H0 / (2 pi) (horizon temperature reading) or c H0 / 6 (Verlinde 2016);
  (M2) dark matter is real matter that is already present at recombination.
* **CMB (C).** The CMB is the first permanent record of the universe and its
  largest entropy store. A record that is kept must stay adiabatic: no
  measurable entropy injected into the photons since thermalisation.

## Registered tests and pass bars

| id | test | data | pass bar |
|---|---|---|---|
| T1 | horizon second law along fitted w0wa histories (past and future to a = 100) | DESI DR2 BAO + Planck priors + Pantheon+ / DES-Y5 (Dovekie) | reported as probabilities, no bar (reading of the CPL fit) |
| T2 | E-strong: best 2-parameter NEC-respecting dark energy (thawing CPL with w >= -1 at all a <= 1, and erde) vs free w0wa | same, three combinations | PASS if Delta chi2 (best NEC model - w0wa) < 4 in all three combinations; STRAINED if 4 to 9 in any; FAIL if >= 9 in any |
| T3 | D: erde vs Lambda | same | reported: eps and Omega_x posteriors, Delta chi2 vs LCDM; account predicts Delta chi2 <= 0 (cannot be worse than LCDM, it contains it) and eps >= 0 |
| T4 | M1: radial acceleration relation, fitted a0 vs c H0 / 2 pi and c H0 / 6 | SPARC RAR, 2693 points (Lelli et al. 2017) | PASS if the fitted a0 lies within 25% (the SPARC mass-to-light systematic) of the predicted value, for H0 = 67.4 or 73 |
| T5 | M1 at recombination: CMB TT peaks with no cold dark matter (baryons + Lambda + neutrinos only), best fit over omega_b, h, A_s, n_s | Planck 2018 binned TT (l >= 30) | "no dark matter needed" PASSES only if Delta chi2 (no-CDM - LCDM) < 25 |
| T6 | C: CMB adiabaticity, fit of FIRAS residuals with Delta T, mu, y and a Galaxy template | COBE/FIRAS monopole (Fixsen et al. 1996) | PASS if mu and y are both within 2 sigma of zero |

Also computed (derived quantities, labelled Model, no bar): the time count of
the universe under the counter law (thermometer = CMB photons in the Hubble
volume, resolution 1/sqrt(N)) and the record-law caps (CMB entropy, de Sitter
entropy).

Failures will be published as failures.

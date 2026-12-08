# Independent checks: "Einstein's constant, Boltzmann's entropy and the cosmic horizon" (v2.0 → v2.1), Section 4

Written for the 8 Dec 2026 final-six review; none of these imports the `nprime` package. Chains: the C1 posterior
chains (`chains.npz`, 1680 thinned samples per model and data set) from the 8 Dec backup of the study output.
Run with `OMP_NUM_THREADS=1`; each script takes under two minutes.

| Script | Checks | Output |
|---|---|---|
| `derivations.py` | sympy: replicator form with fitness −3w; Shahshahani gradient of Σf_iΩ_i; Price form of dq/dln a; ln(S_dS/S_H) = −ln Ω_de; ΛCDM inflection at Ω_Λ = 1/3 where q = 0; Fisher–Rao speed 3 sd(w), vertex geodesic π | `derivations.out` (all True) |
| `lcdm_numbers.py <C2 json>` | ΛCDM with radiation: z_acc = 0.6625, z_infl − z_acc = 3.6e−4; Fisher–Rao length 1.947π, 80.9% before today, half-way z = 9.59; ln S(+10, +100 Gyr) for constant w (w = 0: 4.882); S_H, S_dS, ticks, T_dS; M_obs = 4.47e23 M_sun, S_BH = 10^124.32; S/S_max with Egan–Lineweaver entries | `lcdm_numbers.out` |
| `price_posterior.py <chains.npz>` | analytic q′(today) = −(9/2)Var(w) + (3/2)Ω_de(−w_a) on all samples: P(q′>0) BAO+CMB 0.963 (600-sample subsets 0.962 ± 0.006), BAO+CMB+SN 0.359 (± 0.016); q0, selection, drift medians for seven data sets | `price_posterior.out` |
| `infl_check.py <chains.npz> combos` | w0wa horizon-entropy inflection: nearest-to-today crossing (study's estimator, median z 0.135, 22% in the future) vs latest past crossing (median z 0.21) | `infl_check.out` |
| `pca_diffusion.py <chains.npz>` | own q(z) for all six models, own functional PCA (PC1 69.1%; scores w0wa +0.26, HDE −0.27, Λ-like ≤ 0.03) and own diffusion map (|ρ(ψ1, ln a)| = 0.990, KL 0.946) | `pca_diffusion.out` |
| `cep_lambda.py <C2 json>` | causal-entropic weighting, variant A: P(Λ < Λ_obs) = 0.288, median 2.98 Λ_obs; extending the grid to 10^5 Λ_obs gives 0.286 / 3.02 | `cep_lambda.out` |

The ledger entries were checked against Egan & Lineweaver (2010) Tables 1 and 2: photons, neutrinos and stars had been taken from
Table 2 (inside the cosmic event horizon) and black holes from Table 1 (observable universe). `nprime/cosmo_opt.py` now uses Table 1
throughout; a rerun of `nprime cosmo-opt` on the same chains reproduces every other number in `C2_entropy_optimisation.json`
exactly and changes only the ledger entries (before stars 1.06e90, S/S_max 10^−34.30).

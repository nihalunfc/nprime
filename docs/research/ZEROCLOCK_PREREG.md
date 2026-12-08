# Study Z3 pre-registration: the Riemann zeros as a clock

Registered 2026-12-08T20:50:08+00:00 UTC, before any zero window was analysed for this study
(the zeros themselves were used before in studies Z1 and Z2 for other statistics).

## Quantity
Flagship time count (Quantity of Time, Q1): ticks on a history [0, T], `ln N_T = ln T - (1/T) sum g ln g`.
Clock rate per tick `r = N_T / n = exp(-E[S ln S])`, S = gap / mean gap. Primes: r -> e^(gamma-1) = 0.655220.

## Theory fixed before the run (docs/results/Z3_theory.json)
| law | E[s ln s] | r | spacing entropy | r / frontier r at same entropy |
|---|---|---|---|---|
| Poisson (primes' limit) | 0.422784335 | 0.655219926 | 1 | 1 |
| GOE (Gaudin, Fredholm) | 0.144276943 | 0.865647980 | 0.731152 | 0.99917 |
| GUE (Gaudin, Fredholm) | 0.091469776 | 0.912588898 | 0.533031 | 0.99970 |
| GSE (Gaudin, Fredholm) | 0.052762296 | 0.948605473 | 0.275264 | 0.99995 |

* Wigner surmise, closed form: r_beta = Gamma(1+beta/2)/Gamma((1+beta)/2) * exp(-psi(1+beta/2)/2).
  For beta = 2 this is (2/sqrt(pi)) e^((gamma-1)/2) = 0.913374, because psi(2) = 1 - gamma:
  the square root of the primes' constant times 2/sqrt(pi). It is 0.086% above the exact GUE value.
* No closed form found for exact r_GUE among q0 + q1 gamma + q2 ln pi + q3 ln 2 (small rationals, tolerance 3e-8).
* Finite size. Forrester and Shen (arXiv:2505.09865) give the CUE(N) bulk correction
  P_N = P - (1/(6 beta N^2)) (s^2 P)'' + O(N^-4) (proven for beta = 1, 2, 4). For any statistic f,
  the shift is -(1/(6 beta N^2)) E[s^2 f''], and for f = s ln s that is -(1/(6 beta N^2)) E[s] = -1/(6 beta N^2) whatever P is.
  So ln r_N = ln r_inf + 1/(6 beta N^2) + O(N^-4). Our Fredholm fit for CUE gives a2 = -0.08333342 (exact -1/12 = -0.08333333), a4 = -0.01820.
* Zeros (Bogomolny et al. 2006, N_eff = log(T/2pi)/sqrt(12 Lambda), Lambda = gamma^2 + 2 gamma_1 + sum_p log^2 p/(p-1)^2 = 1.57314):
  **ln r(T) = ln r_GUE + Lambda / log^2(T/2pi) + O(log^-3)**  (model A).
* Whole history (all zeros up to T): ln r_whole = -<e(t)>_t - J, J = ln<rho> - <ln rho>, rho(t) = log(t/2pi)/2pi
  (Jensen cost of the drifting density); approx ln r_GUE + (Lambda - 1/2)/log^2(T/2pi).

## Predictions (model A; E[s ln s] and r per window)
| window | T | N_eff | E[s ln s] | r |
|---|---|---|---|---|
| Odlyzko zeros3 | 2.677e+11 | 5.633 | 0.08883 | 0.91501 |
| Odlyzko zeros4 | 1.442e+20 | 10.260 | 0.09068 | 0.91331 |
| Odlyzko zeros5 | 1.371e+21 | 10.779 | 0.09075 | 0.91324 |
| RS 1e+04 | 9878 | 1.694 | 0.06022 | 0.94156 |
| RS 1e+05 | 7.492e+04 | 2.160 | 0.07278 | 0.92981 |
| RS 1e+06 | 6.003e+05 | 2.639 | 0.07913 | 0.92392 |
| RS 1e+07 | 4.992e+06 | 3.127 | 0.08276 | 0.92058 |
| RS 1e+08 | 4.265e+07 | 3.621 | 0.08501 | 0.91851 |
| RS 1e+09 | 3.719e+08 | 4.119 | 0.08649 | 0.91714 |
| RS 1e+10 | 3.294e+09 | 4.621 | 0.08753 | 0.91619 |
| RS 1e+11 | 2.954e+10 | 5.126 | 0.08827 | 0.91551 |
| RS 1e+12 | 2.677e+11 | 5.633 | 0.08883 | 0.91501 |
| RS 1e+13 | 2.446e+12 | 6.142 | 0.08925 | 0.91462 |

Whole history of the first 2,001,052 zeros (Odlyzko zeros6), T ~ 1.1e6: r = 0.92074 (J = 0.00480); recomputed at the exact T in the run.

## Model C (procedure fixed now, number fitted later)
Study Z2 found the entropy deficit of the zeros at only 58-73% of the CUE(N_eff) N^-2 term, closed by c3/N^3.
Model C = model A + c3/N_eff^3 on E[s ln s], c3 fitted ONLY on windows with first zero index <= 1e9 and N_eff >= 2.
It must then predict the 7 windows above 1e9 (own Riemann-Siegel 1e10, 1e11, 1e12, 1e13; Odlyzko 1e12, 1e21, 1e22).

## Hypothesis and refutation
H-Z3: the zeros' clock rate r = N_T/n tends to r_GUE (Gaudin) and, at height T, follows CUE(N_eff) (model A); model C adds c3/N_eff^3 fitted ONLY on windows n0 <= 1e9 and must predict the 7 windows above 1e9 (RS 1e10..1e13, Odlyzko 1e12/1e21/1e22) within 2 standard errors.

Refuted if: H-Z3 refuted if the zeros' r at the 1e21/1e22 windows differs from r_GUE by more than 3 s.e. in the direction away from CUE(N_eff), or if model C misses >= 3 of the 7 out-of-sample windows at 2 s.e.

Expected answer to "do the zeros tell apart more instants than the primes?": yes, r_GUE / e^(gamma-1) = 1.3928 in the limit.

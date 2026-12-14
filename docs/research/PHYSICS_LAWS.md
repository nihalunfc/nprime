# Study PL: the laws of physics in time-count form, and can entropy replace t?

Author: Nihal Vellaramkallingal Sulaiman. Paper: `docs/paper/physics-laws` (v1.0, 9 pp).
Code: `python -m nprime.physics_laws` (~3 min), `python -m nprime.paper_physics_laws`.
Results: `docs/results/PL_physics_laws.json`. Tests: `tests/test_physics_laws.py`.

## Verdict
* No law receives a measurable deviation. The count is built on standard statistical mechanics and
  quantum theory; it adds bounds on how much time a system holds and what an instant costs.
* Entropy cannot replace t. In entropy production the counting law loses its rate constant (80 random
  counters: spread 13.1x at fixed t, 1.38x at fixed Sigma, ordered by the affinity per step alone),
  but entropy stalls in equilibrium and in all reversible dynamics, and along one history it runs
  backwards in 23% of ticks at 1 nat/tick (1.2% at 10, 5e-5 at 30). Three variables: t orders,
  Sigma gives direction and cost, N_T gives amount.

## Results (status)
| Item | Statement | Status |
|---|---|---|
| Zeroth | long-run heat count across a contact <= F0 = 1.142 iff equal temperature | proven (unbiased counter); certificate uses the sharp ceiling (conjectural) |
| First | conserved quantities hold no time, I(t; f(X_t)) = 0 | identity |
| Second | ln N_T <= D(p0‖pi) - D(pT‖pi) (spent form) | numerical, 0/400; median use 2.5% |
| Third / quantum | closed system: N_T <= e^chi <= e^{H(p_E)} | proven (pinching), 0/1500 |
| Quantum speed form | N_T <= 1 + 2 ΔE T/(pi hbar) | conjectural, max share 0.89 (random + adversarial) |
| Quantum mean-energy form | N_T <= 1 + 2 <E-E0> T/(pi hbar) | **refuted** (share 2.2 random, 7.9 adversarial) |
| Newton I | coasting body: N_T -> sqrt(e/2pi) v0/sigma_v, independent of duration; E = (pi/e) N^2 kT | proven (asymptotic), exact numerics to r = 300 |
| Newton II | constant force: N_T -> aT/(sigma_v sqrt(2 pi e)); E = pi e N^2 kT; dragged 4 pi N^2 kT | proven (asymptotic), exact numerics |
| SR | dilation of the count: records gamma, counters sqrt(gamma), coasting 1 | identity |
| GR | Tolman N_T = 1; horizon 116 l_P^2 per first instant | identity; speculative |
| Light | laser N_T = nu sqrt(T/Δnu); photon counter sqrt(RT/2pi) | proven (Gaussian counter law) |
| Weak | arrow at 90% needs >= 2.0e4 kaon decays (A_T = 6.6e-3) | proven (Roldán floor) |
| Reversible | fine N_T = #states (Kac 4000); coarse 148 with arrow, exact recurrence | exact |

Prior art: Connes-Rovelli thermal time, Salamon-Berry/Diósi thermodynamic time, Jacobson 1995,
Verlinde 2011, Mandelstam-Tamm, Margolus-Levitin, Coles et al. 2019, Roldán et al. 2015,
Esposito-Van den Broeck 2010, JKO 1998, Maas 2011.

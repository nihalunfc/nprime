# Study DM: the DEAD model (Decentralised, Evolving, Adaptive, self-Determining)

Paper: `docs/paper/dead-model/` (Draft v1.0, 13 pp). Code: `nprime/dead_model.py`, `nprime/dead_model_figs.py`.
Results: `docs/results/DM_dead_model.json`. Pre-registration (committed before any run): `DEAD_MODEL_PREREG.md`.

## Definition
A system is DEAD if every update reads only a bounded neighbourhood (no variable reads all others), its composition
changes through the same local rules, its parts track their surroundings, and some macro variable is informationally
closed (the micro state adds nothing to predicting the macro's future).

## Headline results
* **A. Hub vs local rules, equal measurement budget (b nats/site/tick).** Local rules had lower error in 72/72 settings
  (ratio 1.06-57). The hub loses through latency (log2 N hops): with instant messages it would win. The hub wins only if
  the world is mostly global (rho = 0.9) and changes ~1000x slower than a hop (tau = 1280: 0.021 vs 0.026).
  Polycentric (local reflex + hub) within 0.01 of the better in 68/72. Local rules recover from local shocks in ~2 ticks
  vs 4-8. Stuck sensors hurt local rules about 2x more (averaging spreads a liar's bias). Hub outages cost little.
  The hub holds more instants after a shock in 12/12 settings (fast adaptation forgets). Retrodiction horizon 10 vs 8.
  One-nat crossing at N = 4-8 for hub, local rules and the world alike.
* **B. 256 elementary CA, exact, ring of 16.** 8 rules keep the whole past; 24 keep >90 % after 12 steps (30: 0.954,
  45: 0.994); 110: 0.725; 184: 0.559; 60/102 lose 1 bit/step; 90 nilpotent by step 8. Reversible rules 150/90: a cell's
  past needs a window of radius exactly t-1 (GF(2) exact). Closed ring keeps all bits, coarse entropy recurs (dip at
  t = 50); any open edge (1-4 cells to a bath) destroys interior retrodiction within half a light-crossing time.
* **C. Separate-universe patches.** Volume fractions obey the replicator equation with fitness = local expansion rate;
  d<theta>/dt = <dtheta/dt> + Var(theta) is the Price equation and is Buchert-Ehlers' commutation rule (maths known,
  reading new). Gaussian curvature never gives average acceleration; void + collapse does (q_D to -0.39). Collapse loses
  less information than the collapsed fraction (fact of collapse is a record).
* **D. Macros.** 2D Ising: all spins add 0.003-0.015 R^2 to the magnetisation's own prediction just below beta_c, vs
  0.15-0.19 at beta = 0.3 (closure at the transition). Rosas Psi < 0 at every coupling (CW exact, 2D Ising). Hoel EI:
  macro > micro only for N = 4; macro effectiveness higher at all N.
* **Open vs closed.** Geometry (Omega_k) does not decide; a horizon makes every observer's region thermodynamically open;
  informational closure decides retrodiction.

## Scorecard
Passed: A1, A3, A8, B1, B2, C1, C2. Failed: A2, A4, A5, A6, A7, B3 (by one cell), B4 (half), C3.

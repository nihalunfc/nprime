# Study DM: the DEAD model (Decentralised, Evolving, Adaptive, self-Determining)

Pre-registration, written and committed before any model in `nprime/dead_model.py` was run
(14 December 2026, 3:30 PM ET). Results that miss a prediction are reported as misses.

## Question

Can a system whose parts follow only local rules, with no central controller, adapt as fast and
as robustly as a centrally controlled one under the same entropy budget, and how much of its
past can be recovered from its present? Three models, one per scale.

## Model A: agents tracking a changing world (centralised vs decentralised)

N sites on a ring. Each site's world value is theta_i(t) = g(t) + l_i(t): a global part g
(share rho of the variance) and a local part l_i, both AR(1) with time constant tau.
Each tick every site is measured with Gaussian noise whose information is b nats per site,
so both architectures spend the same measurement budget B = N b nats per tick.

* C (centralised): a hub receives all N measurements, runs the exact Kalman filter of the
  full model, and sends actions back. Messages travel one hop per tick through a binary tree,
  so the action delay is ceil(log2 N) ticks (commands are free: generous to C).
* D (decentralised): each site runs its own Kalman filter on its own measurement and mixes
  its estimate of the global part with its ring neighbours' estimates from the last tick
  (diffusion). No hub. Action delay 0. Mixing weight and radius tuned on separate calibration
  runs (disclosed).

Controls: N, rho, tau, b. Variables: tracking error, recovery time after a shock, time count,
retrodiction. Boundary: periodic ring; world is an open system driven by noise.

Predictions (registered):
* A1. At N = 256, rho = 0.5, tau = 20, b = 0.5: D has lower steady tracking error than C.
* A2. C beats D when rho >= 0.9 and N <= 16.
* A3. After a local shock (one eighth of sites), D recovers faster than C at every N >= 64.
* A4. A hub outage of 5 % of ticks (mean outage 20 ticks) raises C's error by more than
  twice the rise D suffers from 10 % of its agents failing.
* A5. A stuck sensor (k = N/32 sites report +5) raises error in both; D less than C.
* A6. Retrodiction: the present state of D recovers the global part g(t-k) with R^2 >= 0.5
  out to a lag at least twice C's.
* A7. Time count after a global shock: across configurations, longer recovery goes with more
  instants (Spearman >= 0.5).
* A8. Collective information of the agents' estimates crosses one nat at an N within a
  factor 2 for C and D (the one-nat test sees order, not who made it).

## Model B: a universe of local rules (cellular automata, exact)

All 256 elementary cellular automata on a ring of L = 16 (closed, isolated: every state
enumerated). Retrodiction R(t) = I(x_0; x_t) / L, uniform x_0.
* B1. Rules bijective on the 16-ring keep R = 1 at all t; every other rule loses bits.
* B2. Class-3 rules 30 and 45 keep R(8) >= 0.75; rule 110 keeps less than rule 30.
* B3. Local retrodiction: in a reversible second-order rule, a window of radius r at time t
  recovers the central cell's initial value only when r >= t (light cone).
* B4. Open versus closed: the same reversible rule with an open boundary (cells exchanged
  with a random bath at the edges) loses interior retrodiction at a rate set by the
  boundary flux; the closed ring keeps it and recurs (Poincare).

## Model C: a universe of patches with local Friedmann laws (separate universe)

Dust patches, each obeying its own Friedmann equation with its own curvature, no global
controller. Volume fractions v_i, local expansion rate theta_i = 3 H_i.
* C1. Identity (proof + numerics to 1e-10): dv_i/dt = v_i (theta_i - <theta>): the volume
  fractions follow the replicator equation with fitness = local expansion rate, and
  d<theta>/dt = <d theta/dt> + Var(theta) (Fisher/Price), which is the variance part of
  Buchert's kinematical backreaction.
* C2. With early-time Gaussian curvature amplitudes of realistic size, the volume average
  never accelerates (q_D > 0) without a cosmological constant.
* C3. Retrodiction of each patch's initial curvature from its present density is exact for
  patches still expanding and lost for collapsed ones; the lost fraction equals the
  collapsed mass fraction.

## What decides open versus closed (stated before results)

Geometric: the sign of Omega_k (data: consistent with 0). Thermodynamic: whether entropy can
leave through a horizon (de Sitter: yes). Informational: whether the dynamics inside a region
is invertible from data inside the region. These are reported side by side; no single basis
is assumed to be right.

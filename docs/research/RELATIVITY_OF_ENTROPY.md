# Study R1: is there a relativity of entropy?

Question (2026-12-08): time is relative; is entropy relative too? How do local entropy changes and the
global increase of entropy fit into one time? Does entropy make time?

Tool: `nprime relativity --out DIR` (nprime/relativity.py, under a minute), figures and numbers with
`nprime relativity-paper`. Results: `docs/results/R1_relativity.json`. Paper: `docs/paper/relativity-of-entropy/`.

The time count is ln N_T = S(mean state) - mean S(state), a difference of entropies, so it inherits every
relativity of entropy.

| # | Result | Label | Check |
|---|--------|-------|-------|
| 1 | Counts of record events are invariant; continuous counts change by at most the density ratio, ln N^p <= sup(p/q) ln N^q; capacity invariant; inertial observers agree exactly | Proven | accelerated Poisson clock, aT = 3: 1.134 vs 1.254 nats, capacity 1.534 |
| 2 | Free-energy price of an instant: ln N_T <= beta <F - F_eq>; equilibrium/stationary => N_T = 1; ln N_T <= ln d - <S> (entropy not yet produced) | Proven (elementary, Donald identity) | 400 random relaxations, tightness median 0.91 |
| 3 | Tolman ledger: heat Q_inf dumped at any depth makes entropy Q_inf/T_inf, so the entropy ceiling on N_T is height-independent (global, Killing time) | Proven given Tolman + TUR | exact counter clocks: B constant 3.78 at every lapse; A (same lab) 2.81 at lapse 0.5 per Killing time |
| 4 | Unruh: horizon bath has entropy but N_T = 1; N instants cost >= k T_U ln N free energy; counter N=2 >= 29.1 nats -> horizon area >= 116 l_P^2 (Jacobson) | Proven / Model | Unruh-DeWitt detector counts only while relaxing |
| 5 | Horizon entropy on a lattice matches Bisognano-Wichmann beta(x) = 2 pi x(l-x)/l to 2e-5 (l = 64), S = 0.333 ln l | Numerical (field theory proven) | 110-digit arithmetic |
| 6 | Accelerated quantum memory loses instants: ln 2 -> 0.477 nats as a -> infinity; including the hidden wedge restores ln 2 | Model (single-mode) | exact |
| 7 | Covariant second law: every foliation sees entropy rise, totals "now" differ, crossing slices unordered | Proven (Gauss) / Established | diffusion with exact entropy current, tilts -0.9..0.9 |

Answer: entropy is relative in the same ways as time (rates, slices, gravity) and in one more (horizons,
access). Entropy as an amount does not make time; entropy being produced does: time is the spending of the
entropy not yet produced.

Prior work closest to this: Connes-Rovelli thermal time (1994), Rovelli-Smerlak Tolman from thermal time
(2011), Haggard-Rovelli distinguishable states per thermal time (2013; a count of motion, not records),
Dunkel-Hanggi-Hilbert light-cone averaging (2009), Alsing et al. Dirac entanglement under acceleration (2006).

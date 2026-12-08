# Study G2b: where does geometry really switch on?

Follow-up to study G2 (`nprime emergent-gravity`, Sec. 13 of the emergence-theory paper). Code:
`nprime/gravity_onset.py`, `nprime gravity-onset --out DIR` (about 70 minutes on four cores; `--quick`
for CI), figures `nprime gravity-onset-figures`. All numbers: `G2b_gravity_onset.json`.

G2 found that in the averaged (annealed, Rényi-2) random tensor network on a flat square lattice, a
Ryu–Takayanagi area law switches on at bond dimension 1 + √2. Two things were open: networks sampled
directly (quenched) are more entangled, so their threshold is lower, and the bulk was flat. This study
pins the quenched threshold and repeats the test on a hyperbolic (curved) bulk.

## Methods

* **Exact annealed solver for any planar bulk.** The Rényi-2 to Ising mapping (Hayden et al. 2016;
  Vasseur, Potter, You, Ludwig 2019) gives a zero-field Ising model with fixed boundary spins. The
  boundary is imposed by a ring of ghost spins with couplings ±60, and the partition function is
  computed exactly with the Kac–Ward determinant (sparse LU). Checked against brute-force enumeration
  (square, disk and wedge graphs) and against G2's transfer matrix: largest difference 6e-14.
* **Quenched, flat.** Complex-Gaussian networks on W × W square grids, contracted exactly, legs of
  dimension 2 at the two ends, W = 3…9, 200–800 samples per point. Three ensembles that make the bond
  dimension continuous: F1 bonds 2 with probability p else 1, F2 bonds 3 or 2, F3 every bond 2 with
  Schmidt weights (1, t). D̃ = exp⟨ln D⟩ (Levy and Clark's convention; for F3 the exponential of the
  bond's von Neumann entropy). Diagnostic: sign of dS/dlnW at fixed shape.
* **Hyperbolic bulk.** The binary tiling of the hyperbolic plane (ring k has n₀2ᵏ sites, each site one
  parent and two children), as a disk (n₀ = 4, up to 131,072 boundary sites for the annealed solver)
  and as an open wedge. Quenched wedges are contracted outwards layer by layer as a matrix product
  state (checked against dense contraction to 1e-12).

## Results

Labels: **exact** (computed exactly inside the model), **measured** (sampled, with errors), **derived**.

1. **Sampled flat networks switch on near D̃ ≈ 1.8** (measured). Sign change of dS/dlnW at fixed
   shape: D̃_c = 1.844 ± 0.021 (F1, diluted) and 1.803 ± 0.022 (F3, weighted), i.e. 0.59–0.61 nat per
   bond against 0.881 for the annealed model. F2 (D̃ ≥ 2.04) and uniform D = 2 are past the
   threshold. Consistent with 1 < D_c < 2 (Vasseur et al. 2019); about two standard errors below Levy
   and Clark's 2.02(7) on a different network shape. The corner-free purification test (decay length
   ξ of left-right entanglement along strips of length 4W) gives ξ/W flat within errors over
   1.74–2.13 at W ≤ 9: inconclusive. Honest bracket 1.8–2.0.
2. **Curved bulk, averaged: D_c = 1.772** (exact; ln D_c = 0.572). Entropy added per layer rises
   linearly from the threshold, 2.47 nats per unit of D (disk, K up to 15, increments extrapolated).
   Flat value 2.414.
3. **Curved bulk, sampled: between D̃ ≈ 1.2 and 1.4** (measured). Weighted bonds: slope per layer
   0.000 ± 0.008 at D̃ = 1.18, 0.032 ± 0.011 at 1.33, 0.104 ± 0.020 at 1.49 (extrapolated zero 1.21);
   diluted bonds: flat to 1.32, then 0.023 ± 0.010 at 1.41, 0.045 at 1.52, 0.093 at 1.62 (zero 1.41).
   Wedges up to 512 boundary sites, MPS bond 96–128, points with truncation > 0.02 excluded.
4. **Grade: logarithm, not area** (exact). Single interval on a disk with 4,096 boundary sites: each
   doubling of the interval adds 0.55 nats at D = 2 and 1.98 at D = 3, the log law S = (c/3) ln ℓ with
   c_eff ≈ 2.4 and 8.6. With c = 3R/2G, Newton's constant is again an output that diverges at the
   threshold (derived).
5. **One-nat onset law fails in the curved bulk** (exact). Mutual information of two opposite arcs
   of 3/8 of the boundary each saturates as the disk grows (up to 4,096 sites): 0.69 at D = 1.9,
   0.98 at 1.95, 1.26 at 2.0, 3.28 at 2.414. One nat needs D ≥ D₁ = 1.954; for 1.772 < D < 1.954
   geometry exists but never carries one nat between those regions at any size. The onset becomes a
   threshold on the coupling and the shape, not on size: a new failure case of N* ∝ ε^−x, next to
   first-order transitions and frozen disorder (onset theorem, Q1).


## Prior work

Hayden, Nezami, Qi, Thomas, Walter, Yang (2016) for random tensor networks and the Ising mapping;
Vasseur, Potter, You, Ludwig, PRB 100, 134203 (2019) for the entanglement transition and the
expectation 1 < D_c < 2; Levy and Clark, arXiv:2108.02225 (2021) for the first quenched measurement,
D_c = 2.02(7) with ν = 1.5(1); Lopez-Piqueres, Ware, Vasseur (2020) for tree tensor networks, the
diag(1, γ, …) interpolation and the log law; Kac and Ward (1952) for the determinant; Onsager (1944)
for the flat tension. The hyperbolic binary tiling is Böröczky's.

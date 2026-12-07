# S1. When does a deep sparse network start to learn?

Side study of N Prime. Nihal Vellaramkallingal Sulaiman, Independent Researcher. First run 7 December 2026.

Code: `nprime onset --out DIR` (nprime/onset.py, nprime/onset_figs.py; ~19 min on 4 cores plus ~40 min for O9; `--quick` ~1 min;
`--raw raw.json` = figures only). Numbers: [docs/results/S1_onset.json](../results/S1_onset.json).
Figures: docs/figures/onset s01–s07. Tests: tests/test_onset.py.

## Where it came from

Experiment X8 of phase 7 (`nprime primeuses`, [NATURE.md](NATURE.md)) wired a deep network with one sparse
graph: 2,184 neurons, 6 links each plus a self-link, the same graph in every layer, the 64 pixels of an 8×8
handwritten digit fed into 64 neurons, and a linear read-out from the 64 neurons farthest from them. Test
accuracy stayed at chance until the depth reached the graph distance from the inputs to the read-out, then
jumped to 94–99% in one layer (random graph at 3 layers, LPS prime graph at 4, small-world at 8, ring lattice
never). This study replicates that, explains it, and tests it across graphs, sizes, degrees, activations,
initialisations, per-layer wiring and six tasks.

## Model

h₀ = x on the input neurons, zero elsewhere; h_{l+1} = φ(W_l h_l + b_l), where W_l has the sparsity pattern
of graph A_l plus self-loops, weights N(0, gain²/fan-in); soft-max read-out on a fixed set R of m neurons; Adam,
cross-entropy. φ = tanh unless stated, gain 1.5, no biases unless stated (as in X8). Numba kernels, numpy only.

## Results

Labels: **Proven** (a short argument given here), **Measured** (computed here; could change with more data),
**Hypothesis**.

| # | What | Result | Label |
|---|---|---|---|
| R1 | Replication, 3 seeds, every depth | Same pattern as X8. Onset at 4 layers (prime graph, 97.2 ± 0.2%), 3 (random 6-regular, 96.4 ± 0.4%), 7 (small-world; X8 tested only 6 and 8), never for the ring lattice (first contact at 343 layers). Every depth below onset gives exactly 7.8% on all seeds: the network outputs one constant class. | Measured |
| R2 | Light-cone law | If the hidden state starts at zero, a neuron at depth L depends only on inputs within L hops. Below d_min = min over inputs i and read-outs r of d(i, r), the read-out is input-independent, so accuracy is that of a constant guess, with or without biases (checked: biases give 7.8% at 2 layers, 97.0% at 3). Onset ≥ d_min is therefore exact; that it is *equal* to d_min is the measured part. | Proven (≥), Measured (=) |
| R3 | Onset depth from three numbers | For s scattered inputs on a random k-regular graph of n neurons with the m farthest neurons as read-out: L* = smallest d with n·exp(−B_d/n) < m, where B_d = s(1 + k((k−1)^d − 1)/(k−2)) is the tree-like size of the input cone. Hits the graph distance in 16 of 16 graphs (n = 512–12,180, k = 4–16, four LPS prime graphs), and the trained onset in 15 of 15 that were trained. | Measured |
| R4 | Input placement | X8's one-layer lag of the prime graph is due to where the inputs sit, not to the graph. Nodes 0–63 of the LPS graph are a ball in breadth-first order. Same graph, scattered inputs: onset 3, 95.6%, identical to random. Random graph with ball-shaped inputs: onset still 3 but only 52.1%. | Measured |
| R5 | Height of the jump | Accuracy after onset follows the share of input pixels inside the read-out cones. A linear model trained on only those pixels predicts it before the deep net is trained: within 0–3 points on the random graph (76/91/98% vs 78/94/98%); the net falls below the prediction on a ring by up to 21 points (72% vs 93% at 14 layers) and on a small-world net by up to 24 points (47% vs 71% at 2 layers). The gap grows where information must squeeze through few links. | Measured |
| R6 | Why the jump is sharp | Sharpness = expansion. On expanders the cone of the inputs grows by a factor k−1 per layer, so one layer after first contact 100% of the read-out sees inputs (random: 0 → 80% → 100%). On a ring, coverage grows by 3 pixels per side per layer and accuracy rises gradually (25% → 72% over 14 layers); on a 2D grid it grows by area (15% → 94% over 8). | Measured |
| R7 | Task-specific onset | Random 4-regular, 4,096 neurons. Single-input tasks switch on at the distance of *that* input to the read-out: input 0 at 5, input 53 at 6, as predicted. Digits at 5, breast-cancer measurements at 6, random linear teacher at 5. 5 of 5 tasks exactly at the predicted depth. | Measured |
| R8 | XOR of two inputs | Without biases, XOR stays at chance at every depth, even with both inputs wired straight into the read-out (52%). A bias-free tanh network and a linear read-out of it are odd functions, f(−x) = −f(x), while XOR(x_i, x_j) = sign(x_i x_j) is even, so no depth can fit it. With biases it switches on one layer after the first read-out neuron can see both inputs: pair (0, 10) joint cone 7 → onset 8 (99%); pair (0, 1) joint cone 5 → onset 6 (99%). | Proven (no-bias), Measured (onset) |
| R9 | Fresh wiring per layer | A new random 6-regular graph in every layer (the layered sparse MLP of X-Nets / RadiX-Nets) reaches the same read-out one layer sooner (first path at 2 layers; tied graph 3), and the onset moves with it: 95.2% at 2 layers. The law applies with the layered distance. | Measured |
| R10 | Upper edge of the window | Above onset the window closes where mean-field signal propagation predicts (Poole et al. 2016; Schoenholz et al. 2017). tanh gain 1 (χ₁ = 1.00, edge of chaos): 96% at 32 layers. Ordered (gain 0.5, χ₁ = 0.25): 97% at 16, 8% at 32. Chaotic: gain 2 → 69%, gain 3 → 22%, gain 4 → 11% at 32 layers. ReLU stays at 90–97% to 32 layers at all three gains with Adam. | Measured, consistent with established theory |
| R11 | Why XOR is one layer late (O9) | 10 input pairs × 3 seeds, distractor inputs zeroed. At the joint-cone depth J, 10 of 30 runs succeed (>90%); at J+1, 24 of 30. The number of read-out neurons seeing both inputs (1 to 12) does not predict success. The initial sensitivity of the read-out to both inputs does (AUC 0.80 over 60 runs; 23 of 31 runs above 10⁻⁴ succeed, 3 of 16 below 10⁻⁵). Median sensitivity rises ~28× from J to J+1. At J the two signals arrive only along shortest paths, as products of J random weights and tanh′ factors; at J+1 every walk that pauses once at a self-link also arrives (J+1 per shortest path) and the signals add. Mainly an optimisation bottleneck: pair (0, 10) reaches 95.8% at J with 150 epochs, 98.5% with distractors removed. | Measured |

So the trainable depth of a sparse network is a window [L*, L_max]: L* is set by the wiring (light cone, R2–R3),
L_max by the initialisation (signal propagation, R10). For the X8 network the window runs from 3 layers to at least 32 at gain 1;
at gain 3 accuracy is already down to 84% at 16 layers.

## Unexpected findings (flagged)

1. **The prime graph is not what made X8 different (R4).** The lag came from the input placement. With the
   same placement, the LPS Ramanujan graph and a random regular graph switch on at the same depth with the
   same accuracy, in line with Friedman's theorem that random regular graphs are nearly Ramanujan.
2. **Packing the inputs together can halve accuracy at onset (R4)** on the random graph, with no change in the
   onset depth: the read-out is reached by only a part of the input field.
3. **XOR is impossible for any bias-free tanh network (R8)**, independent of wiring. The X8 setting had no biases,
   so it could learn digits but would never have learned an interaction with that symmetry.
4. **XOR needs one layer more than contact (R8, explained in R11).** At the joint-cone depth 22 of 64 read-out
   neurons already see both inputs, yet accuracy is 50%; one layer later it is 99%.

## Literature and what is new

Known, and confirmed here:

- **Under-reaching.** A k-layer message-passing network cannot use information more than k hops away (Barceló
  et al., ICLR 2020; Alon & Yahav, ICLR 2021). R2 is this fact for a weight-untied sparse net.
- **Expanders shorten the distance.** Expander-wired layers give every output a path from every input in
  O(log n) layers (Prabhu, Varma & Namboodiri, *Deep Expander Networks*, ECCV 2018; Kepner & Robinett,
  *RadiX-Net*, 2019); expander/Cayley graphs as a propagation shortcut in GNNs (Deac, Lackenby & Veličković,
  NeurIPS 2022).
- **Bottlenecks (over-squashing).** Information through few links is compressed (Alon & Yahav 2021; Topping
  et al., ICLR 2022). R5's gap between the network and the covered-pixel prediction on lattices is a direct
  measurement of that cost.
- **Disconnection kills training.** Pruning that cuts all input–output paths collapses a layer (Tanaka et al.,
  SynFlow, NeurIPS 2020); dropout as percolation, with no gradient when no path survives (Devlin & Sanders,
  arXiv 2512.13853); forward/backward/functional reachability in extreme sparse training, with a sharp drop
  near 99.6–99.7% sparsity (Pasande, Jaworski, Rook & Mocanu, arXiv 2610.17425).
- **Ramanujan graphs and sparse nets.** Winning lottery tickets tend to be Ramanujan (Pal et al., ICML 2022);
  the Ramanujan property alone does not predict pruning-at-initialisation quality (Hoang, Liu, Marculescu &
  Wang, ICLR 2023); deterministic Ramanujan sparse architectures (Biswas, Kalra, Mitra & Basu, ICML 2024).
- **Graph structure predicts accuracy.** Accuracy varies smoothly with average path length and clustering of the
  relational graph (You, Leskovec, He & Xie, ICML 2020).
- **Depth limits from initialisation.** Order–chaos transition and depth scales (Poole et al., NeurIPS 2016;
  Schoenholz et al., ICLR 2017).

Not found in the literature searched (candidate contributions, at small scale):

1. A parameter-free formula for the onset depth from n, k, the number of inputs and of read-outs (R3), checked
   on 16 graphs.
2. Predicting the post-onset accuracy curve *before training* from the inputs covered by the read-out cones,
   with the network's shortfall from that prediction as a measured over-squashing cost (R5).
3. Input placement as a variable as strong as the wiring (R4), and the correction that the prime graph's lag in
   X8 was placement.
4. The odd-symmetry obstruction to XOR in bias-free sparse tanh networks, and the one-layer delay past the joint
   cone when biases are present (R8).

Limits: 8×8 digits, 569-sample breast-cancer data and synthetic tasks; at most 12,180 neurons; one optimiser;
weights tied in topology but not in value. The searches covered the work above, not every paper on sparse
training. Larger images (MNIST/CIFAR) could not be downloaded from the cloud sandbox and are the first
follow-up.

## Next

- MNIST and CIFAR-10 at 28×28 / 32×32 on nihal's machine or a GPU, to check R3 and R5 at scale.
- Paper: docs/paper/onset (arXiv-ready, cs.LG).
- A placement rule: which input layout minimises L* for a given graph (links R4 to the H-E1 layout question in
  [EMERGENCE.md](EMERGENCE.md)).
- Pruned real networks: compute L* layer by layer from the pruned mask and compare with layer collapse.

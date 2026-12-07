# Study T1b: emergence of entropy-based time

**Author.** Nihal Sulaiman (V S. Nihal). The cavity model was first formulated about 2021 as "Emergence of Entropy based Time"; this study develops and tests it.

**Model.** A universe with no prior notion of time holds one particle in a static, closed 3D cavity with x + 1 allowed places. Time is identified with change: each time unit the particle jumps to one of the other x places with probability 1/x. After n units there are W = xⁿ = e^{n ln x} equally likely histories, so Boltzmann's formula gives S = k ln W = k n ln x = C n, with C = k ln x. Entropy grows in proportion to elapsed time, by log₂ x bits per tick.

**Command.** `nprime etime --out etime/` (about 50 s): figures `et01`–`et09` and `results.json` (copy: [`docs/results/T1b_entropic_time.json`](../results/T1b_entropic_time.json)). Web page: nihalsulaiman.com/n-prime/entropic-time/.

## Results

| | Test | Result |
|---|---|---|
| ET1 | exact history entropy vs state entropy | cavity model, x = 26: history entropy rate = ln 26 = 3.258097 per jump exactly; state entropy ln 26 after 1 jump, at most ln 27 = 3.2958. 8³ cavity with nearest-neighbour moves: history rate 1.669; state entropy levels at 5.53 (= equilibrium 6.23 − ln 2, bipartite lattice). Monte Carlo −⟨ln P(history)⟩ over 4,000 histories within 0.23% of exact |
| ET2 | entropy clocks | spread of 10,000 particles reads 39.7 ± 0.5 at t = 40, 72.3 at 80, then sticks near 87; a recorded history reads t exactly at a memory cost of log₂ x bits per tick (4.70 for x = 26), ≥ 1.35 × 10⁻²⁰ J per tick to erase at 300 K |
| ET3 | direction | ring walk, forward probability p: forward and backward films are indistinguishable at p = 0.5; for p = 0.51, 0.55, 0.7 the detection probability collapses onto one curve in nσ, σ = (2p − 1) ln(p/(1 − p)): ≈ 0.76 at nσ = 1, ≈ 0.99 at nσ ≈ 10 |
| ET4 | entropy cost of a tick | biased ring clock, d = 1, 3, 10 states, 20,000 ticks each: all 15 clocks obey accuracy ≤ Σ_tick/2k (thermodynamic uncertainty relation); exact accuracy d(a − b)/(a + b) |

## Development D1–D6

| | Step | Result |
|---|---|---|
| D1 | no background clock | 6³ cavity, jumps at Poisson moments, entropy rate h = 1.623242 per jump. Entropic time τ = −ln P(sequence)/h read from the sequence alone: mean τ/n = 1.0001, relative spread 0.177% at n = 20,000, falling as 1/√n (CLT, variance 0.165 per jump). An outside Poisson clock spreads 0.71% at the same n |
| D2 | direction | ring cavity x = 8 with circulating drive e = 0, 0.05, 0.1, 0.2: history rate stays ≈ ln 8 = 2.079 while entropy production σ = 0, 0.00125, 0.00502, 0.0203 per jump. Mean ln[P(forward)/P(reversed)] over 400 jumps = nσ (0.500, 1.994, 8.118 vs 0.500, 2.007, 8.109); backward-looking histories 32.6%, 16.1%, 2.5%; fluctuation theorem slopes 0.995, 0.984, 0.96 (theory 1) |
| D3 | deterministic chaos | coarse-grained entropy of a small blob (400,000 points, 256² cells) grows linearly then saturates. Growth vs Kolmogorov–Sinai entropy: baker 2 strips 0.676/0.693, baker 3 strips 1.057/1.099, cat [[2,1],[1,1]] 0.922/0.962, cat [[3,2],[1,1]] 1.311/1.317. ln x becomes h_KS (Pesin) |
| D4 | records | 200,000 events in a 6³ cavity: full positions 7.755 bits/event, lzma 2.776, minimum = entropy rate 2.342 bits (Shannon source coding). Erasure ≥ 6.72 × 10⁻²¹ J per event at 300 K (Landauer) |
| D5 | quantum (Page–Wootters) | 4-place cavity, U = C/√3 with C the antisymmetric conference matrix of order 4 (every jump probability 1/3; U² = −I). Without records the clock–universe entanglement stays ≤ ln 2; with one record per tick it is ln(N + 1), the maximum (2.079 at N = 7); record entropy = n ln 3 exactly. Time is as fine-grained as the records are distinguishable |
| D6 | heat death (illustrative) | state clock stops at saturation (400); record clock with 2,000 bits of memory and h = 2.4 bits/event stops at 833 events; a free-energy budget to erase 3,000 bits extends it to 2,083. Without free energy, record clocks stop too (Speculative) |

## Conclusions

S = C n is the entropy rate of the process (Shannon; Kolmogorov–Sinai). Elapsed time can be defined as accumulated history entropy, τ = S/(k ln x), and by the Shannon–McMillan–Breiman theorem this agrees with the tick count for almost every single history. The direction of time is a separate quantity, set by entropy production σ. The development shows that the model survives without background ticks (D1), gains an arrow when driven (D2), carries over to deterministic chaos with C = k h_KS (D3), has a physical memory and energy cost (D4), and has a quantum form in which time is the entanglement between a clock and records (D5). Next: analytic proofs of the D1 spread and D5 entanglement formula, an interacting gas, and a paper draft. Related work: entropic time (Caticha 2010), thermal time (Connes–Rovelli 1994), Page–Wootters (1983), causal sets (Bombelli et al. 1987), clock thermodynamics (Erker et al. 2017; Pearson et al. 2021).

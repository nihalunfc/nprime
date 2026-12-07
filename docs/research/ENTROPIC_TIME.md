# Study T1b: emergence of entropy-based time

**Author.** Nihal Sulaiman (V S. Nihal). The cavity model was first formulated about 2021 as "Emergence of Entropy based Time"; this study develops and tests it.

**Model.** A universe with no prior notion of time holds one particle in a static, closed 3D cavity with x + 1 allowed places. Time is identified with change: each time unit the particle jumps to one of the other x places with probability 1/x. After n units there are W = xⁿ = e^{n ln x} equally likely histories, so Boltzmann's formula gives S = k ln W = k n ln x = C n, with C = k ln x. Entropy grows in proportion to elapsed time, by log₂ x bits per tick.

**Command.** `nprime etime --out etime/` (about 40 s): figures `et01`–`et04` and `results.json` (copy: [`docs/results/T1b_entropic_time.json`](../results/T1b_entropic_time.json)). Web page: nihalsulaiman.com/n-prime/entropic-time/.

## Results

| | Test | Result |
|---|---|---|
| ET1 | exact history entropy vs state entropy | cavity model, x = 26: history entropy rate = ln 26 = 3.258097 per jump exactly; state entropy ln 26 after 1 jump, at most ln 27 = 3.2958. 8³ cavity with nearest-neighbour moves: history rate 1.669; state entropy levels at 5.53 (= equilibrium 6.23 − ln 2, bipartite lattice). Monte Carlo −⟨ln P(history)⟩ over 4,000 histories within 0.23% of exact |
| ET2 | entropy clocks | spread of 10,000 particles reads 39.7 ± 0.5 at t = 40, 72.3 at 80, then sticks near 87; a recorded history reads t exactly at a memory cost of log₂ x bits per tick (4.70 for x = 26), ≥ 1.35 × 10⁻²⁰ J per tick to erase at 300 K |
| ET3 | direction | ring walk, forward probability p: forward and backward films are indistinguishable at p = 0.5; for p = 0.51, 0.55, 0.7 the detection probability collapses onto one curve in nσ, σ = (2p − 1) ln(p/(1 − p)): ≈ 0.76 at nσ = 1, ≈ 0.99 at nσ ≈ 10 |
| ET4 | entropy cost of a tick | biased ring clock, d = 1, 3, 10 states, 20,000 ticks each: all 15 clocks obey accuracy ≤ Σ_tick/2k (thermodynamic uncertainty relation); exact accuracy d(a − b)/(a + b) |

## Conclusions

S = C n is the entropy rate of the process (Shannon; Kolmogorov–Sinai). Elapsed time can be defined as accumulated history entropy, τ = S/(k ln x), and by the Shannon–McMillan–Breiman theorem this agrees with the tick count for almost every single history. The direction of time is a separate quantity, set by entropy production σ. Next steps: a version without background ticks (continuous-time jumps), a driven version with an arrow, a chaotic many-particle version (Pesin), and a Page–Wootters quantum version. Related work: entropic time (Caticha 2010), thermal time (Connes–Rovelli 1994), Page–Wootters (1983), causal sets (Bombelli et al. 1987), clock thermodynamics (Erker et al. 2017; Pearson et al. 2021).

# Study T1b: "Emergence of Entropy based Time" (V S. Nihal), tested

**Idea and author.** V S. Nihal, note "Emergence of Entropy based Time" (about 2021): one particle in a static, closed 3D cavity with x + 1 allowed places jumps to one of the other x places with probability 1/x per time unit. After n units there are W = xⁿ equally likely histories, so S = k ln W = k n ln x = C n: entropy proportional to elapsed time. (The note writes xⁿ = e^{n ln(xⁿ)}; the correct identity is xⁿ = e^{n ln x}, which keeps the linear result.)

**Command.** `nprime etime --out etime/` (about 40 s): figures `et01`–`et04` and `results.json` (copy: [`docs/results/T1b_entropic_time.json`](../results/T1b_entropic_time.json)). Web page with the full assessment: nihalsulaiman.com/n-prime/entropic-time/.

## Results

| | Test | Result |
|---|---|---|
| ET1 | exact path (history) entropy vs state entropy | Nihal's model, x = 26: path entropy rate = ln 26 = 3.258097 per jump exactly; state entropy ln 26 after 1 jump, ln 27 = 3.2958 at most. 8³ cavity, nearest-neighbour moves: path rate 1.669, state entropy levels at 5.53 (= equilibrium 6.23 − ln 2, bipartite lattice). Monte Carlo −⟨ln P(path)⟩ over 4,000 histories within 0.23% of exact |
| ET2 | entropy clocks | spread of 10,000 walkers reads 39.7 ± 0.5 at t = 40, 72.3 at 80, then sticks near 87; a recorded path reads t exactly but costs log₂ x bits per tick (4.70 for x = 26), ≥ 1.35 × 10⁻²⁰ J per tick to erase at 300 K |
| ET3 | arrow | ring walk, forward probability p: chance of telling forward from backward films is 0.5 forever at p = 0.5; with p = 0.51, 0.55, 0.7 it collapses onto one curve in nσ, σ = (2p − 1) ln(p/(1 − p)): ≈ 0.76 at nσ = 1, ≈ 0.99 at nσ ≈ 10 |
| ET4 | cost of a tick | biased ring clock, d = 1, 3, 10 states, 20,000 ticks each: all 15 clocks obey accuracy ≤ Σ_tick/2k (TUR); exact accuracy d(a − b)/(a + b) |

## Verdict

S = C n is correct (with the fix) and is the entropy rate of the process (Shannon; Kolmogorov–Sinai). Time can be *defined* as accumulated history entropy, and by the Shannon–McMillan–Breiman theorem that definition agrees with the tick count for almost every single history. The model does not yet derive time without assuming ticks, and with uniform jumps it gives no arrow (σ = 0). Development plan, comparison with entropic time (Caticha 2010), thermal time (Connes–Rovelli 1994), Page–Wootters (1983), causal sets (Bombelli et al. 1987) and clock thermodynamics (Erker et al. 2017; Pearson et al. 2021), and a paper outline are on the web page.

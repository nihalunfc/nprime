# Study Q1: how much time is there?

Flagship paper of N Prime. Author: Nihal Vellaramkallingal Sulaiman. Paper: [docs/paper/quantity-of-time](../paper/quantity-of-time/). Code: `nprime/quantity.py` (`nprime quantity`), figures `nprime/paper_quantity.py` (`nprime quantity-paper`). Numbers: [`docs/results/Q1_quantity_of_time.json`](../results/Q1_quantity_of_time.json). Page: nihalsulaiman.com/n-prime/quantity-of-time/.

**Idea.** Entropy counts distinguishable states. Count time the same way: N_T = exp I(t; X_t), the number of instants a system's state can tell apart (t uniform over the history; for a Page–Wootters state, e^E).

## Results

| | Result | Check 1 | Check 2 | Status |
|---|---|---|---|---|
| L0 | no memory / equilibrium: N_T = O(1); unbiased counter -> 1.142 for ever | exact lattice sums 1.14208 at A = 1e5 | continuum integral 1.14218 | proven; constant numerical |
| L1 | counter of a current: N_T ~ sqrt(J²T/4πD) <= sqrt(Σ/4π k_B), <= sqrt(A/2π) | exact (FFT of the characteristic function): within 1% at A = 1e5 | Monte Carlo with direct convolution: within s.e. | asymptotic theorem (Clarke–Barron); TUR/KUR bounds |
| L2 | records: (N+1)e^{-h(p)/p} classical, 1+Np quantum; cavity N_T − 1 = S/(k ln x) | exact posterior sums | Szegő / exact diagonalisation | proven |
| L3 | primes: ln N_T = ln(N−2) − (1/(N−2)) Σ g ln g; N_T/π(N) -> e^{γ−1} | all primes to 4e9: 0.7217 | E[S ln S] in windows 1e18–1e30 vs Gallagher law | identity; limit conditional on HL |
| E1 | onset N* ∝ ε^-(2β+γ) = one nat of twin relative entropy | Curie–Weiss exact: twin 1.992(1), KL 1.991(1), local slope 1.998; N*_KL/N*_twin = 0.235 constant | ER percolation, signal-to-noise: 3.12(3) vs 3 | heuristic derivation; numerical |
| E2 | arrow of time at 90%: Σ = 3.285 nats at every bias | exact binomial: 3.27–3.32 (ε 0.01–0.1) | Gaussian 2Φ⁻¹(0.9)² | known form; exact |
| E3 | direction before duration: counter needs Σ ≈ 29 nats for N_T = 2 vs 3.29 for the arrow | exact, u = 0.02, 0.05, 0.1 | | numerical |
| P1 | residue memory ln(q/(q−1)) nats/gap per odd prime q; Σ_{q<=Q} = ln(e^γ ln Q / 2) + o(1) (unbounded) | windows 1e9–1e18: Σ_{q<=13} r_q = 1.067 -> 1.002 (limit 0.958) vs single-gap deficit 0.059 | LLR test: residues 90% at 2 gaps, single gaps need 64 | conditional on HL; Mertens proven |
| C | de Sitter: Planck times per Hubble time = sqrt(S_dS/π) ≈ 1.0e61 | | | speculative (holographic scaling) |

Credits: D is J. C. Kerr's limit (Zenodo, 5 Dec 2026). Known ingredients: Page–Wootters, Clarke–Barron, TUR (Barato–Seifert, Gingrich et al.), KUR (Di Terlizzi–Baiesi), Kawai–Parrondo–Van den Broeck, Roldán et al. 2015, clock precision (Erker 2017, Pearson 2021, Meier 2023, Prech 2025), Gallagher 1976, Lemke Oliver–Soundararajan 2016.

## Next

Experiment: measure N_T for a real clock (driven molecular motor, or a qubit with tunable records). Prove the onset rule beyond the Gaussian argument. Rate of convergence of r_q to ln(q/(q−1)) from the Lemke Oliver–Soundararajan expansion.

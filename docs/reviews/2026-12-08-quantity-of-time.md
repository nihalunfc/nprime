# Two-pass review: "How much time is there?" (flagship paper, study Q1)

Reviewed 2026-12-08. Paper v1.0 (7 Dec 2026) -> v1.1. Independent checks: [`quantity-checks/check_q1.py`](quantity-checks/check_q1.py) (no import of `nprime.quantity`; output `check_q1.json`).

**Verdict: sound after corrections.** One statement was wrong (the size of the error of the counter law) and four were overstated (the TUR bound at finite length, the "nine times" comparison, the conditions for the linear record law, and novelty of the distinguishability reading of phase transitions). No result is withdrawn.

## Pass 1: proofs re-derived, numbers recomputed

| Claim | Re-derivation | Independent number | Outcome |
|---|---|---|---|
| Definition; Holevo N_T <= e^E | Holevo chi of {1/(N+1), psi_t} = S(G/(N+1)) = E | | holds |
| L0: d-valued or relaxing X_t gives O(1) | I = avg D(p_t ‖ p̄) <= avg D(p_t ‖ π) -> 0 | | holds |
| L0: unbiased counter constant | scale invariance of N(0, t), t ~ U | continuum quadrature 1.1421780 (paper 1.14208 lattice, 1.14218 continuum) | holds |
| L1: N_T ~ sqrt(J²T/4πD) | Clarke–Barron with I(t) = J²/2Dt (+1/2t², whose region t <~ D/J² contributes O(1/A)) | Gaussian-continuum method matches the lattice values to 4 digits (e.g. u = 0.5, A = 1e4: 20.3136 vs 20.313) | holds, but the error claim was wrong (below) |
| L1 bounds (TUR, KUR) | J²/D <= σ/k_B, J²/D <= 2a | | hold for the leading term only (below) |
| L2 classical (N+1)e^{-h(p)/p} | posterior geometric beyond the last write | Monte Carlo 4,000 draws: 39.33 vs exact 39.39 (N = 1000, p = 0.1); 250.9 vs 250.8 (p = 0.5) | holds |
| L2 quantum 1 + Np | Szegő (record-time paper, reviewed in the physics group) | | holds |
| Cavity N_T − 1 = S/(k ln x) | p = 1 records, I = ln(n+1) | | holds (in units of changes) |
| Onset = one nat (Curie–Weiss) | Gaussian twins: KL ≈ N m²/2χ | log-space bisection: N*_KL ε² = 0.845, 0.851, 0.861 at ε = 0.002, 0.005, 0.01 (constant; exponent 2) | holds |
| Arrow: Φ(sqrt(Σ/2)), 3.285 nats | LLR mean nσ, variance 2nσ near equilibrium | exact binomial sums 3.27–3.32 (paper) | holds |
| Primes: ln N_T = ln(N−2) − Σ g ln g/(N−2) | t sits in one gap; determinism makes count = list | independent sieve, N = 1e7: 0.74188 (paper 0.74188) | holds |
| Residue rates add over q | CRT independence | 1e6–1e7: r_15 = 0.6934 vs r_3 + r_5 = 0.6893 | holds (0.6% joint term) |
| Mertens sum | Π_{3<=q<=Q} q/(q−1) ~ e^γ ln Q / 2 | | holds |
| de Sitter identity (t_Λ/t_P)² = S_dS/π | both = 3/(Λ L_P²) | | holds (identity) |

## Pass 2: hostile referee

1. **Wrong: "agrees with Eq. (3) to 1% at A = 1e5 for every bias".** The excess over the leading term is additive (0.36–0.38), so the relative error is 6.1% at u = 0.05, 1.4% at 0.2, 0.6% at 0.5, 0.25% at 0.9. *Fixed in v1.1.*
2. **Overstated: the TUR and KUR bounds as written apply to N_T.** At finite A and small bias the exact N_T exceeds sqrt(Σ/4π) by the same O(1) excess (u = 0.05, A = 1e5: 6.69 vs 6.31). The bounds hold for the growth law. *Restated in v1.1; figure caption says so.*
3. **Overstated: "a clock knows its direction nine times sooner".** 3.29 nats (90% correct) and 29 nats (one bit about the time) are different criteria. On matched information, half a bit about direction needs 2.1 nats and half a bit about time 8.0 nats: about four times. *v1.1 gives both and headlines the matched factor.*
4. **Missing condition for the linear law (L2).** Records must be ordered: each reference tick opens a fresh register (tape, tree rings, sediment). If the registers are opened by the random events themselves, a memory of the sequence alone is a counter in physical time and L1 applies. The cavity's count is in units of changes. Also, the corollary compares stored entropy (records) with dissipated entropy (counters); v1.1 says so and adds the Landauer cost of erasing records.
5. **Novelty.** Reading phase transitions through the distinguishability of neighbouring states is established (fidelity approach, Zanardi and Paunković 2006; Fisher information, Prokopenko et al. 2011). The new parts are the onset size at fixed ε and the exact test that the twin and one-nat criteria agree. *Cited and restated in v1.1.*
6. **Primes.** (a) The detection test mostly sees what the sieve guarantees (random sequences hit multiples of 3, 5, 7); v1.1 says this plainly and keeps the quantitative point (single gaps see a fraction ~q⁻² of each prime's contribution). (b) "No finite limit": at height x the sum is meaningful for q up to about the mean gap, giving ≈ ln(e^γ ln ln x / 2), growing like ln ln ln x and below the reference entropy; v1.1 states this. (c) For all primes to N, normalising by the global mean gap adds a slowly vanishing term to E[S ln S]; noted.
7. **Wording.** "exactly 1.142" -> "about 1.142, independent of duration"; arrow as the case β = 1, γ = 0 "formally".

Checked and fine: the Holevo direction of the inequality; Szegő limit (N+1)p vs finite 1 + Np; Kerr credited for D; labels (proven / conditional / numerical / speculative) match the content; the cosmology remark is labelled speculative and called holographic scaling.

## Needs an expert

- Whether "time as e^{I(t;X_t)}" has an earlier statement in the clock-thermodynamics literature (closest found: Prech et al. 2025 on optimal time estimation; Meier et al. 2023).
- A rigorous LAN/Clarke–Barron proof for the growing-information family of L1, with the O(1) constant (numerically 0.36–0.38).
- The onset rule beyond the Gaussian argument (another thread is working on this).

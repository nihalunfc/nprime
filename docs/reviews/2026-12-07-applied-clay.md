# Verification record: applied and Clay papers (7 December 2026)

Nine papers were checked twice. **Pass 1** re-derived every proof step and recomputed the key numbers with code written separately from the study code ([applied-clay-checks/](applied-clay-checks/)). **Pass 2** read each paper as a hostile referee would: unstated assumptions, novelty against the literature, statistics, circular arguments and missing citations.

Verdicts: **Sound** (stands as written), **Revised** (new version, conclusions intact), **Claim withdrawn** (a stated result does not hold), **Specialist check** (correct as far as checked, novelty needs an expert).

| Paper | Verdict | Version |
|---|---|---|
| Primes in nature (sieve or resonance) | Revised | v1.1 |
| N6 in real signal-processing systems | Sound, one statement revised | v1.1 |
| Learning onset in deep sparse networks | Sound | v1.0 |
| How large must a crowd be? (emergence onset) | Revised | v1.1 |
| How sharply does a Turing pattern switch on? | Sound, wording revised | v1.1 |
| P vs NP through phase transitions (study C1) | Claim withdrawn (two statements), revision on its own PR #65 | v1.0 → v1.1 pending |
| Clay problems with data (baseline) | Revised | v1.1 |
| Hodge census (H1) | Sound after v1.3 (credit to Aoki's standard cycles added by its own thread) | v1.3 |
| Meaning for maths with no known use | Revised, one equivalence withdrawn | v1.2 |

## 1. Primes in nature (v1.0 → v1.1)

**Pass 1.** `nprime nature` rerun with freshly computed zeros: every number in `P7_nature.json` reproduced exactly. Independent code (`n6_check.py`) reproduces zeros alone first error 1,428 (533 errors to 6,000) and N6 first error 3,061 for Q = 7, 31, 97 (150/149/148 errors). The N6 normalisation (peak height Λ(m)T/(4√π m)) was re-derived from the Gaussian-tapered explicit formula. The independence identity "error share = b + ρ − 2bρ" is the probability of a symmetric difference of independent events: correct.

**Pass 2.**
- The clock-sieve fault law came from one seeded run per jitter. Over 30 seeds the first error has medians 675, 297, 105, 43 (σ = 10⁻³ … 3·10⁻²) with spreads of about a factor 2; the slope −0.82 holds but the constant is 2.5, not 2.15, and a single-seed slope can lie anywhere in −1.07 … −0.61. v1.1 reports the 30-seed law.
- "A spectrum cut at height T separates every integer only up to T/4.9" conflicted with the paper's own measurement (zeros alone exact to 1,428 = T/3.8). The 4.9 constant belongs to the windowed ranking criterion; the plain threshold first errs at T/3.4 … T/3.9 for K = 250 … 5,000 (both linear in x). The six windows behind 4.9 hold only 4–23 prime powers and their T*/x ranges 3.4–6.9. v1.1 states both criteria and the scatter.
- Biological extrapolation (CV 0.1–0.3) lies outside the fitted σ range; marked as such.
- Ebrahem (2026) priority is acknowledged correctly.

## 2. N6 in real systems (v1.0 → v1.1)

**Pass 1.** Table 2 recomputed independently: first wrong call 173, 331, 653, 1,259, 3,061; X/(T ln X) = 0.0713, 0.0703, 0.0710, 0.0701, 0.0700; false/missed 4/268, 6/247, 2/204, 1/147, 0/18. Identical. The ZC worst cross-correlation √(gcd(u−v,N)/N) = 1/√p_min(N) was re-derived (e.g. N = 611: u = 1, v = 48 gives 0.277). K ≈ (T/2π)ln(T/2πe) and the 5,400–6,000-zero estimate check out.

**Pass 2.** "Sizes below 37² are decided by the sieve alone" did not match the definition, which still requires S_T(n) > ½. Every standard size below 37² passes for K ≥ 250 (checked), so no result changes; v1.1 states this and notes that trusting the sieve below Q′² would be exact at any K. The exact-range law X ≈ 0.0705 T ln X (wheel + zeros) and the T ∝ x scaling of the zeros alone are different criteria and now are stated as such in the nature paper.

## 3. Learning onset (v1.0, sound)

**Pass 1.** Lemma (light cone) and Proposition (odd networks cannot exceed ½ + ½ max P(y) on even labels) re-derived: correct. The onset-depth formula re-implemented and compared with the graph distance on 12 random regular graphs × 5 seeds: 12/12 match. LPS sizes (2,184, 4,896, 2,448, 12,180) re-derived from the Legendre symbols (5/13), (5/17), (13/17), (5/29). Training runs were not repeated.

**Pass 2.** The formula is the standard tree-like ball-growth estimate of typical distances in random regular graphs; the paper presents it as parameter-free, not as a new theorem, which is fair. No change.

## 4. Emergence onset (v1.0 → v1.1)

**Pass 1.** Floor-correction proposition re-derived (linear in 1/N, monotone ratio, ceiling √(ρ_o/ρ_d)): correct. Golomb identity Φ² = ρ + (1−ρ)/N correct. Independent percolation twin test: N* ≈ 363, 2,035, 17,517, 63,730 at ε = 0.2, 0.1, 0.05, 0.03 (paper: 1.9×10³ at ε = 0.1). Erdős–Kac numbers recomputed (0.24/√(log log x) gives 0.173 and 0.124 at 10³ and 10¹⁸).

**Pass 2.**
- For percolation the "Φ² ≈ χ/N" step does not apply: the subcritical largest component is of order ε⁻² ln(Nε³)/N. The twin condition then fixes Nε³, which gives exponent 3 exactly. v1.1 states this.
- "r = 0.98 for the ten constructed layouts" is a subgroup chosen after the data; v1.1 marks it so and explains that a 13-point Pearson r over a two-cluster variable is weak evidence; the block-jittered family is the stronger test.
- 5% Erdős–Kac scale is x ≈ 10^(4×10⁹), not 10^(10¹⁰).
- Firefly exponent from four sizes with a kink between 10 and 20; neuron onset sizes are extrapolations. Both stated.
- Specialist check: whether ν̄ ≈ 1/δ_D for Kuramoto layouts is new, against Hong et al. (2007, 2015) on random vs regular frequency sampling.

## 5. Turing onset (v1.0 → v1.1)

**Pass 1.** Ω* ∝ ε^−(2β+γ) and h* ∝ ε^(5/4)…ε^(3/2) re-derived (1D shell sum ∝ ε^−½; squared susceptibility ∝ ε^−3/2). Turing boundary d_c = (2 det J − ae + 2√(det J(det J − ae)))/a² re-derived. b_c = (1 + a√(D_u/D_v))² = 2.1737 checked. Simulations were not repeated (hours of Langevin runs).

**Pass 2.** "No fitted constant" is true, but the prediction takes the simulated amplitude above threshold as input; v1.1 says so in the abstract. The negative result on noise-driven patterns uses identity noise covariance; v1.1 limits it to white noise.

## 6. P vs NP through phase transitions (study C1, open PR #65)

**Pass 1.** The 2-SAT window was rerun on a fine grid (49 α values, N = 2,000–128,000): W = 0.098, 0.062, 0.038, 0.027, slope −0.316, consistent with the proven N^−1/3. The paper's own grid (spacing 0.03) is coarser than the window at large N (W(32,000) = W(128,000) = 0.034), so its 0.306 is right partly by luck. **3-XORSAT:** on a fine grid (N = 250–4,000) W = 0.035, 0.021, 0.015, 0.0093, 0.0073, slope −0.57, consistent with the proven Θ(N^−1/2) window ([arXiv:1610.07431](https://arxiv.org/abs/1610.07431)).

**Pass 2. Claims withdrawn:**
- "3-XORSAT does not fit a single power law (1/ν ≈ 0.08), as expected for a discontinuous transition": an artefact of the α grid; discontinuous transitions have power-law windows.
- "Local search fails near the clustering threshold α_d ≈ 0.818 because of clustering": the failure starts at α ≈ 0.6, below α_d, so clustering is not the demonstrated cause.

Also revised: "sharpness indistinguishable across complexity classes" (the windows differ: N^−1/3, N^−1/2, 3-SAT ν ≥ 2 by Wilson 2002); the coNP witness for factoring is a full prime factorisation with primality certificates, not one Pratt certificate; trial division by primes costs π(√N), local exponent ≈ 0.45 over 16–40 bits, which matches the measured 0.46; the baseline Clay paper's 2.8 bits per doubling for semiprimes comes from a different range and budget; backbone/cluster/entropy measurements at N ≤ 18 are finite-size proxies. These fixes were sent to the study's own thread for PR #65.

## 7. Clay problems with data (v1.0 → v1.1)

**Pass 1.** Rank census sums (876,914 classes) and average rank 0.745 recomputed. Delaunay's limits 58.1%, 36.1% (rank 0) and 16.1% (rank 1) re-derived from his product formula. Goldfeld table internally consistent (without-√2 column = with-√2 + ln √2 = 0.347). Free-photon energies 1.317, 0.962 from 2 asinh(sin(π/L)) re-derived; strong-coupling 3.95 from −4 ln(I₁/I₀(0.8)). Fermat-surface Picard numbers for primes from 3(m−1)(m−2)+1. Independent brute force gives 2,880 and 4,320 residual characters on X₂₅⁴ and X₃₅⁴ = 144(m−5).

**Pass 2.** The residual characters are Aoki's standard characters (Aoki 1987; identified explicitly in Jumagulov, [arXiv:2608.18134](https://arxiv.org/abs/2608.18134), 2026), so their classes are already known to be algebraic; and the Hodge conjecture for X_m⁴ is proven for gcd(m,6) = 1, m ≤ 100 (da Silva Jr.) and for every odd m ≤ 199 (Jumagulov 2026). The v1.0 phrase "announced for all gcd(m,6) = 1" is replaced. The new content is the exact count. Also: the Picard list covers m = 3–9, 11, 13; the Sha-square check is a consistency check of the table; quenched < annealed entropy is expected from Jensen's inequality.

## 8. Hodge census (H1, v1.3 on the site)

**Pass 1.** Proposition (coset law) and the v1.2 prime-power completeness theorem (Lemma on odd primitive characters via B₁,χ ≠ 0, coset proposition, theorem) re-derived step by step: correct. Brute force confirms 2,880 and 4,320.

**Pass 2.** The coset classes are Aoki's standard cycles; v1.3 (merged by the Hodge thread, site PR #165) now credits Aoki, da Silva Jr. and Jumagulov. Specialist check: whether the "moreover" clause (m = q^k, n + 2 ≤ q ⇒ all classes linear) is already in Shioda (1979).

## 9. Meaning for maths with no known use (v1.1 → v1.2)

**Pass 1.** Banach–Tarski pair recomputed with independent Wigner matrices: max |λ| = 0.8652 at ℓ = 30 for ℓ ≤ 58, no breaks of √3/2; Pythagorean pair max 0.890 with 5 breaks in ℓ ≤ 40. Identical. Quaternion count for E12 (48 + 32 = 80 → 40 rotations → 10 classes; 3 inert in Q(√2), bound 0.6) re-derived. j-coefficients (196884, 21493760) and the 5% Cardy onset at level 18 reproduced; p(n) 10% onset 1,599 reproduced. Irregular-prime and Poisson(½) entropy numbers check out.

**Pass 2.**
- E9: Akiyama–Tanigawa show that discrepancy N^(−1/2+ε) would *imply* RH for all symmetric powers; the converse is not known (proven bounds under GRH are far weaker). "Equivalent" is withdrawn; the fitted −0.548 (one sequence, N ≤ 6,057, no error bar) is read as pre-asymptotic.
- E1: the Monster's 10% onset is level 1 (the code started at n = 10).
- E6: the explanation (multiplicities) is replaced by a stated, untested hypothesis (small irreducible blocks).

## Open items for specialists

Clock-sieve decorrelation and fault law (probabilistic number theory); the ν̄ ≈ 1/δ_D relation for Kuramoto layouts (synchronisation); the Banach–Tarski pair staying Ramanujan to degree 58 and the edge deficit of quadratic-symbol matrices (arithmetic groups, random matrices); completeness of the Hodge coset law for composite m.

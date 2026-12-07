# Study B1: Bose and Saha counting in the integers

Nihal Vellaramkallingal Sulaiman, 7 December 2026. Page: <https://nihalsulaiman.com/n-prime/bose-saha/>. Paper: [docs/paper/bose-saha](../paper/bose-saha/).

`nprime bosesaha --out DIR` (module `nprime/bosesaha.py`, figures `nprime/bosesaha_figs.py`) factors every integer up to x for
x = 1.25·10⁸·2^j (j = 0…6) and x = 10¹⁰ with an exact segmented factorisation (Numba, 4 cores, 511 s at 10¹⁰),
keeps only small histograms (Ω, ω, exponents of the first 25 primes, squarefree occupations), and writes `bosesaha.json` + figures.
The NIST part needs `pip install nprime[saha]` (mendeleev, which packages the NIST ASD ionisation energies).

## Question

S. N. Bose's counting (1924) and M. N. Saha's ionisation equation (1920): what do they say about the primes, and does real data agree?

## Results (labels: Proven / Derived / Numerical / Empirical / Null)

| ID | Result | Label |
|---|---|---|
| B1 | Mean exponent of p over n ≤ x → 1/(p−1) (Bose–Einstein at the Hagedorn point β = 1); variance → n̄(1+n̄) (bosonic bunching). | Proven, elementary |
| B2 | Bijection: {n ≤ x : Ω(n) = k} ↔ {m odd : m·2^−Ω(m) ≤ x/2^k, Ω(m) ≤ k}; the last condition is automatic when 3^(k+1) > 2x. The odd part is a microcanonical Bose gas with levels log(p/2): chemical potential pinned at the ground-state energy log 2 (a condensate). | Proven |
| B2a | Scaling: N_k(x) = A(x/2^k) and N_k(x) = N_{k+1}(2x) for 3^(k+1) > 2x. Holds as exact equalities in the data (e.g. 8,510 = N_19(10⁹) = N_20(2·10⁹)). | Proven + checked |
| B2b | E[ν_p ∣ Ω = k] = Σ_e A(Y(2/p)^e)/A(Y) → 2/(p−2) (BE occupation, fugacity 2), with correction −2p log(p/2)/((p−2)² log Y). | Proven (identity) + Derived (expansion) |
| B2c | A(Y) = (Y/4C₂)(log Y + 2 log 2 · log log Y + c), C₂ twin-prime constant. Leading term = Nicolas (1984). The log log term from the s-dependence of the pole order 2^s. Fitted c = 1.33. | Derived (sketch) + Numerical |
| B2d | With c fitted on the counts only, predicted ν₃, ν₅, ν₇ match the data within 1.2% for 16 ≤ k ≤ 21 at x = 10¹⁰ (3.4% for 14 ≤ k ≤ 23). | Numerical |
| R1 | Canonical cloud: B(Y) = Σ_{λ(m)≤Y} 1/λ(m) ~ (log Y)²/(8C₂), λ(m) = m 2^−Ω(m) (Karamata Tauberian theorem on F(1+ε) ~ ε⁻²/(4C₂)). | Proven (v1.1) |
| R2 | Canonical ensemble: P(ν_p ≥ e) → (2/p)^e, E ν_p → 2/(p−2), independent across primes: exactly an ideal Bose gas with fugacity 2. | Proven (v1.1) |
| R3 | Microcanonical (natural density): E[ν_p ∣ Ω=k] → 2/(p−2) whenever A is regularly varying of index 1 (Potter bounds), e.g. given Nicolas's leading term. | Proven, conditional (v1.1) |
| R4 | Second route to the log log term: saddle point over j = Ω(m) with the Sathe–Selberg formula for odd integers gives the same 2 log 2. Direct count of all 1.66·10⁸ odd m with λ(m) ≤ 2·10⁷ (`shell_counts`): fitted β = 1.40 with next-order terms (two-term fit 1.06), predicted 1.386. | Heuristic + Numerical (v1.1) |
| S1 | Saha ladder: N_{k+1}/N_k ≈ log log x / k (thermal) below, → ½ (Boltzmann factor of the ground level) above; they cross at k = 2 log log x. | Reading of known asymptotics |
| B3 | Squarefree n with ω(n) = k: P(p ∣ n) fits Fermi–Dirac 1/((p/e^μ)^β + 1) within a few %; β rises with k (colder Fermi sea). | Empirical |
| B4 | Partitions of n: mean multiplicity of part j = Σ_r p(n−rj)/p(n) ≈ 1/(e^(βj)−1), β = π/√(6n) (Auluck–Kothari 1946). | Known, reproduced |
| S2 | NIST ionisation energies (5,847): no prime-indexed structure. Prime electron count p = 0.080 is the shell structure (alkali-like counts 3, 11, 19, 29, 37, 47, 79 are prime); without them p = 0.98. Prime Z: p = 0.17 (IE1), 0.10 (all). Benford first digits hold (p = 0.50), known (Pain 2008). | Null |

Parity matters in every NIST test: all primes above 2 are odd and ionisation energies stagger with electron pairing,
so labels are permuted only within parity classes, and the unit is the electron count (or Z), not the single energy.

## Literature check (7 Dec 2026)

- Primon gas: Julia 1990; Spector 1990; Bakas & Bowick 1991. Partitions and Bose statistics: Auluck & Kothari 1946; Fristedt 1993.
- Integers with Ω(n) = k > 2 log log x: Nicolas, Acta Arith. 44 (1984) 191–200; Balazard, Ann. Inst. Fourier 40 (1990).
- Searches for a Bose–Einstein-condensation reading of this regime, the 2/(p−2) occupation law and the log log term found nothing; the closest physics papers treat condensation in generic spectra (e.g. arXiv:1902.03959) or factoring with real condensates (cond-mat/0403295).
- Benford in atomic spectra: Pain, Phys. Rev. E 77, 012102 (2008).

## Unexpected

- The twin-prime constant normalises the condensate.
- The apparent prime signal in ionisation energies is a coincidence of shell closures.

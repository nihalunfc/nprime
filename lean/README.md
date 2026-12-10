# Machine-checked proofs (Lean 4 + Mathlib)

Every result here is a theorem that a study of N Prime proved by hand. Each one is
restated in Lean 4 and checked by Lean's kernel against Mathlib. CI
(`.github/workflows/lean.yml`) rebuilds everything on every change. It then fails if any
source contains `sorry`, `admit`, a new `axiom` or `native_decide`, or if any headline
theorem depends on an axiom other than Lean's standard three (`propext`,
`Classical.choice`, `Quot.sound`). See `scripts/check_axioms.sh` and `AxiomCheck.lean`.

| File | Paper / study | What is checked |
|---|---|---|
| `NPrimeProofs/OddPerfect.lean` | odd-perfect, Lemma "parity" | An odd Descartes-type spoof with odd `x` needs `m` square, `d(m) ∣ m`, `x = 2m/d − 1`, `x ≡ 1 (mod 4)` |
| `NPrimeProofs/Erdos458.lean`, `Erdos458Lcm.lean` | erdos, Lemmas "reformulation" and "exponent budget" (1), (3) | `lcm(1..p'−1) = lcm(1..p)·J`, so #458 at `p` ⇔ `J < p`; at most one `d`-th power per short gap; exponents distinct and coprime; a failure of #458 needs ≥ 3 prime powers in one gap |
| `NPrimeProofs/Collatz.lean` | collatz, Theorem "cycle", Corollary "two" | `θ^a < 2^L`, `m (2^(L/a) − θ) < 1`; no cycle for `θ ≥ 2^(L/a)`; exact 2-cycle criterion |
| `NPrimeProofs/EntropicTime.lean` | entropic-time, Eq. (SCn) | `W = x^n` jump histories; `S = k ln W = k n ln x` (Boltzmann and Shannon forms) |
| `NPrimeProofs/TimeCount.lean` | quantity-of-time, Eqs. (NT), (etime), (primeclock) | `N_T = e^{I(t;X_t)}` for finite joint laws; deterministic clock `ln N_T = ln M − (1/M) Σ g ln g`; `1 ≤ N_T ≤ M`, `N_T ≤ d` (L0), coarse readouts never tell more (`N_T(g∘f) ≤ N_T(f)`); cavity `N_T = n + 1` and `N_T − 1 = S/(k ln x)`; record clock at `p = 1` is deterministic; geometric posterior entropy `= h(p)/p`; prime clock identity and cell of `p` = gap `[p, q)` |
| `NPrimeProofs/RecordLimit.lean` | quantity-of-time, Eq. (records), Supplement S2 | **Classical record law** `N_T/(N+1) → e^{−h(p)/p}` for `0 < p < 1`, from the exact joint law |
| `NPrimeProofs/Chakravala.lean` | chakravala, Thm "middle", Cor. `p ≡ 3 (mod 4)` | v1.1 route: middle norm `\|k\| ∈ {1, 2}`; no ties for `p ≡ 3 (mod 4)`; odd case only at `p = 3, 5` (the `p = 3` exception to v1.1, already fixed in v1.2) |
| `NPrimeProofs/Hodge.lean` | hodge, Proposition "law" | Coset characters are non-zero, distinct, sum to 0, satisfy the Hodge condition for every unit, have no pairs; there are exactly `(p+1)!(s−1) = (p+1)!(m−p)/p` of them |
| `NPrimeProofs/Kaprekar.lean` | kaprekar, Thm "two" (step), Cor. "artin" | Step `T(j) = \|B+1−2j\| ≡ ±2j`; for prime `B+1 = p` every state has cycle length `λ(p)`; `λ(p) = (p−1)/2` iff `2` or `−2` is a primitive root mod `p` |
| `NPrimeProofs/OnsetOneNat.lean` | quantity-of-time, Supplement Thm T1 (onset) | For any law `exp(h + θT)/Z` on a finite set: `KL(P_a‖P_b) = (a−b)E_aT − ln Z_a + ln Z_b`; twin identity `KL(P_a‖P_b)+KL(P_b‖P_a) = (a−b)(E_aT−E_bT)`; Gibbs' inequality; the twin signal never decreases; scaling onset `ε N*^{1/ν} = x₁` |
| `NPrimeProofs/QuantityOfTime.lean` | quantity-of-time laws L0–L2; quantity-predictions P6, P7, P10 | `N_T = exp H(f t)` for a deterministic read-out: at most the number of values (L0); `= n+1` for a record clock, so `N_T − 1 = S/(k ln x)` in the entropic-time cavity; TUR ⇒ counter ceiling; resonator ratio `4Q²`; `Σ q^{|k−l|} ≤ (N+1)(1+q)/(1−q)`, so the quantum record count is `≥ (N+1)p/(2−p)`; Planck times per Hubble time `= √(S_dS/π)` |
| `NPrimeProofs/GapRate.lean` | gap-entropy v1.1, Theorem "rate" (elementary steps), Lemma "second", Corollary "kerr" | Geometric-law mass of the multiples of `d` is `(1-r)r^(d-1)/(1-r^d) ≤ 1/d`; local identities `a_p(1-1/p) = 1`, `b_p(1+1/(p-2)) = a_p`, `a_p/p + (1-1/p)b_p = 1` (why the constant of `R(z) - ln(1/z)` is `-ln 2`); every term `u + (1-u)ln(1-u)` of `R₁` is `≥ 0`; `\|ln(1+z) - z\| ≤ 2z²`; second-order reduction `Y/Z - ln Z = D + y - (1+D)z + O(z² + \|yz\|)`; Kerr side |

What is not formalised, and why, is in [docs/research/PROOFS.md](../docs/research/PROOFS.md).

## Build

```
cd lean
lake exe cache get   # downloads compiled Mathlib (a few minutes)
lake build
bash scripts/check_axioms.sh
```

Toolchain: `lean-toolchain`. Mathlib is pinned by commit in `lakefile.toml` and `lake-manifest.json`.

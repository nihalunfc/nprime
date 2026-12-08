# Machine-checked proofs: what is verified, what is not, and what the check found

Lean code: [lean/](../../lean/) · Page: https://nihalsulaiman.com/n-prime/proofs/

The standard used is formal verification. Each statement below is written in Lean 4 and
checked by Lean's kernel against Mathlib. CI fails on `sorry`, new axioms or
`native_decide`. All 63 headline theorems depend only on Lean's three standard axioms.
One finite check (`five_sixths` in the Erdős file, `11 ≤ p < 100`) is evaluated by the
kernel itself (`decide +kernel`). It is not run by compiled code.

Labels: **Verified**: the full statement in the paper is machine-checked.
**Verified (core)**: the mathematical content is checked, and cited theorems stay
outside, named. **Not formalised**: why, and what it would need.

## Results

| Study | Statement | Status | What the check found |
|---|---|---|---|
| Odd perfect numbers | Parity lemma: `σ(m)(x+1) = 2mx`, `m, x` odd ⇒ `m` square, `d ∣ m`, `x = 2m/d − 1`, `x ≡ 1 (mod 4)`; non-square `m` ⇒ `x` even | **Verified** | No gap. The hypotheses `\|x\| ≥ 2` and `m > 1` are not needed. A shorter route: `(x+1)d = 2m` with `x` odd makes `d` odd, so `σ = xd` is odd and `m` is a square. This avoids the 2-adic case split. |
| Erdős #458 | Exponent budget (1): at most one `d`-th power per gap `g < 2√p`; distinct, pairwise coprime exponents. (3): `J_k ≥ p`, `p ≥ 11` ⇒ at least 3 prime powers in the gap | **Verified** (reformulation lemma; budget parts 1 and 3, first claim) | No gap. The reformulation `lcm(1..p'−1) = lcm(1..p) · J_k`, and hence "#458 holds at `p` iff `J_k < p`", is checked against Mathlib's `lcmUpto` (file `Erdos458Lcm.lean`). Part (3) needs only *distinct* exponents, not coprimality. The bound "`log p / log(p+2√p)` > 5/6 for `p ≥ 11`" is checked exactly as `(p+g)^5 ≤ p^6`. Not formalised: the `p ≥ 1000` refinement (an enumeration), and the computations. |
| Collatz family | `T_θ` cycle with `a ≥ 1` odd, `L` even elements ⇒ `θ^a < 2^L` and `m (2^(L/a) − θ) < 1`; no cycle for `θ ≥ 2^(L/a)`; 2-cycles iff `n(2−θ) < 1` | **Verified** | No gap. The hypothesis "`θ y ∉ ℤ` for odd `y`" is proved for irrational `θ` and for `θ = p/2^k` (`p` odd, `k ≥ 1`), which covers every `θ` used in the runs. |
| Entropic time | `W = x^n` histories of `n` jumps among `x + 1` places; `S = k ln W = k n ln x`; Shannon entropy of the uniform history distribution is also `k n ln x` | **Verified** | No gap. |
| Chakravala | v1.1 route to the exact-middle stop: a middle element with `β²/\|k\| ∈ ℤ[√p]`, `\|k\| < p` has `\|k\| ∈ {1, 2}`; no ties for `p ≡ 3 (mod 4)`; the odd-`C` case is excluded | **Verified (core)** of the v1.1 argument. The mirror condition is a hypothesis there. The unconditional v1.2/v1.3 proof (palindrome + nearest-square singularisation) is **not formalised yet** | **Gap found in v1.1.** The odd-`C` exclusion fails only at `p = 3`: `odd_length_cases` shows `m² − p = K²` with `K² < p` happens only for `(p, K, m) = (3, 1, 2), (5, 2, 3)`. At `p = 3` the chakravala stops at once (`2² − 3 = 1`), so `C(3) = 1`, and v1.1's "every prime `p ≡ 3 (mod 4)`" is false there. Versions 1.2 and 1.3 already restrict the law to `p > 7`, so the current paper is correct. The Lean check confirms that `p = 3` is the only prime `≡ 3 (mod 4)` the old argument missed. |
| Hodge (H1) | For `p ≥ 5` prime, `m = ps`, all prime factors of `m` at least `p`: the coset characters `α_x` are non-zero, distinct, sum to 0, satisfy `Σ⟨t a_i⟩ = (p+1)m/2` for every unit `t`, contain no pair, and there are exactly `(p+1)!(s−1) = (p+1)!(m−p)/p` ordered ones | **Verified (core)** | No gap. The proof uses only `gcd(s, 2(p−1)(p+1)) = 1`, which is derived from the prime-factor hypothesis. Outside Lean: Shioda's theorem (character with the Hodge condition ⇒ rational Hodge class) and Shioda–Ran (linear subspaces ↔ pair-decomposable characters). Hodge theory is not in Mathlib. |
| Kaprekar | Two-digit step: `desc − asc = j(B−1)`, digits `j−1`, `B−j`, next `j' = \|B+1−2j\| ≡ ±2j`. For `B + 1 = p` prime: every odd state has cycle length exactly `λ(p)`, so there are `(p−1)/(2λ(p))` cycles. Corollary: `λ(p) = (p−1)/2` iff `2` or `−2` is a primitive root mod `p` | **Verified** for prime `B + 1` (Theorem "two" with `d = p`, and the corollary) | No gap. Not formalised: the general count `φ(d)/(2λ(d))` for composite `B + 1` (divisors `d`, and halving for even `B + 1`), the `e + 2` step bound, and the GRH density `3A/2`, which rests on Hooley's conditional theorem. |
| Quantity of time (Q1) | `N_T = e^{I(t;X_t)}` with `I` the Shannon mutual information of a finite joint law. Deterministic readout: `ln N_T = ln M − (1/M) Σ_cells g ln g`; `1 ≤ N_T ≤ M`; `N_T ≤ d` for a readout with `d` values (L0); `N_T(g∘f) ≤ N_T(f)` for every coarse-graining `g`; injective readout ⇒ `N_T = M` | **Verified** | No gap. |
| Quantity of time (Q1), Eq. (etime) | Cavity with `x + 1` places, record after `t` changes = first `t` places of the history: after `n` changes `N_T = n + 1`, and with `S = k ln W`, `W = x^n`: `N_T − 1 = S/(k ln x)` (for `x ≥ 2`, `k ≠ 0`) | **Verified** | No gap. The record clock with write probability `p` is the same deterministic clock at `p = 1` (`recJoint_one`), so `N_T = N + 1` there. |
| Quantity of time (Q1), Eq. (records) classical | Record clock (each tick writes with probability `p`, readout = last written register): the joint law is normalised; given the last record `l` the moment has weight `(1−p)^(t−l)`; the geometric posterior has entropy exactly `h(p)/p`; and `N_T/(N+1) → e^{−h(p)/p}` as `N → ∞`, for every `0 < p < 1` | **Verified** | No gap. The proof follows Supplement S2: `ln N_T = ln(N+1) + (1/(N+1)) Σ_l G_l`, each `G_l` is a truncated-geometric term that tends to `−h(p)/p`, and the Cesàro mean carries the limit (Mathlib's `Tendsto.cesaro`). The `l = 0` term (no record yet) stays bounded and vanishes after division by `N + 1`. |
| Quantity of time (Q1), Eq. (primeclock) | `t` uniform on `[2, N)`, readout `π(t)`: `ln N_T = ln(N−2) − (1/(N−2)) Σ_cells g ln g` exactly; for consecutive primes `p < q ≤ N`, `π(t) = π(p)` iff `p ≤ t < q`, so the cell of `p` has `g = q − p` | **Verified** (exact identity) | No gap. Not formalised: the limit `N_T/π(N) → e^{γ−1}`, which is conditional on the Hardy–Littlewood conjectures (through Gallagher's theorem) and is not a theorem. |
| Quantity of time (Q1), Holevo | `N_T ≤ e^E` for every measurement on a Page–Wootters history state | **Not formalised** | Mathlib has no density matrices, von Neumann entropy or quantum channels, so Holevo's theorem cannot be stated there yet. The classical deterministic case (a readout that is a function of a finer readout never tells more instants apart) is verified as `NT_comp_le`. |
| Record time | `e^E ≃ 1 + Np` | **Not formalised** | This is an asymptotic law (`E = ln[(N+1)p] + o(1)`) proved through Szegő's limit theorem for Toeplitz matrices, which Mathlib does not have. It is not a finite identity, so it is labelled accordingly. |

## Next

1. Chakravala v1.2/v1.3 unconditional proof (continued-fraction palindrome and nearest-square singularisation).
2. Kaprekar orbit count `φ(d)/(2λ(d))` for composite `B + 1`.
3. Chakravala Lemma "bound" (`|k_j| < √d`) and Lemma "mirror step" (algebra in `ℤ[√d]`).
4. Collatz-family cycle-count conjecture: not provable yet, stays a conjecture.

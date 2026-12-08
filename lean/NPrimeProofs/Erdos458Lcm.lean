/-
# Erdős Problem #458: the reformulation `lcm(1..p'−1) / lcm(1..p) = J`

Paper: docs/paper/erdos/main.tex, Lemma "reformulation".

Let `p < p'` with no prime strictly between them. Then
`lcm(1, …, p' − 1) = lcm(1, …, p) · J`, where `J` is the product of `q` over the
prime powers `q^a` in `(p, p')` (each has `a ≥ 2`, since the interval has no primes).
So Erdős's inequality `lcm(1..p'−1) < p · lcm(1..p)` is equivalent to `J < p`.

`Nat.lcmUpto n` is Mathlib's `lcm(1, …, n)`.
-/
import Mathlib.NumberTheory.Chebyshev
import Mathlib.Tactic

namespace NPrime.Erdos458

open Finset

/-- If `n + 1` is not a power `r^k` (`k ≥ 1`) of the prime `r`, then
`log_r (n + 1) = log_r n`. -/
theorem log_succ_eq {r n : ℕ} (hr : r.Prime) (h : ∀ k, 1 ≤ k → r ^ k ≠ n + 1) :
    Nat.log r (n + 1) = Nat.log r n := by
  apply le_antisymm _ (Nat.log_mono_right (by omega))
  set k := Nat.log r (n + 1) with hk
  rcases Nat.eq_zero_or_pos k with h0 | h0
  · rw [h0]; exact Nat.zero_le _
  have hle : r ^ k ≤ n + 1 := Nat.pow_log_le_self r (by omega)
  have hne : r ^ k ≠ n + 1 := h k h0
  exact Nat.le_log_of_pow_le hr.one_lt (by omega)

/-- **Step, no prime power.** If `n + 1 ≥ 2` is not a prime power,
`lcm(1..n+1) = lcm(1..n)`. -/
theorem lcmUpto_succ_of_not_primePow {n : ℕ} (hn : 1 ≤ n) (h : ¬ IsPrimePow (n + 1)) :
    Nat.lcmUpto (n + 1) = Nat.lcmUpto n := by
  apply Nat.eq_of_factorization_eq (Nat.lcmUpto_ne_zero _) (Nat.lcmUpto_ne_zero _)
  intro r
  by_cases hr : r.Prime
  · rw [Nat.factorization_lcmUpto _ hr, Nat.factorization_lcmUpto _ hr]
    apply log_succ_eq hr
    intro k hk hrk
    exact h ((isPrimePow_nat_iff _).mpr ⟨r, k, hr, hk, hrk⟩)
  · simp [Nat.factorization_eq_zero_of_not_prime _ hr]

/-- **Step, prime power.** If `n + 1 = q^a` with `q` prime and `a ≥ 1`,
`lcm(1..n+1) = q · lcm(1..n)`. -/
theorem lcmUpto_succ_of_primePow {n q a : ℕ} (hq : q.Prime) (ha : 1 ≤ a)
    (hqa : q ^ a = n + 1) : Nat.lcmUpto (n + 1) = Nat.lcmUpto n * q := by
  apply Nat.eq_of_factorization_eq (Nat.lcmUpto_ne_zero _)
    (Nat.mul_ne_zero (Nat.lcmUpto_ne_zero _) hq.ne_zero)
  intro r
  rw [Nat.factorization_mul (Nat.lcmUpto_ne_zero _) hq.ne_zero, Finsupp.add_apply,
    hq.factorization]
  by_cases hr : r.Prime
  · rw [Nat.factorization_lcmUpto _ hr, Nat.factorization_lcmUpto _ hr]
    by_cases hrq : r = q
    · subst hrq
      rw [Finsupp.single_eq_same, ← hqa, Nat.log_pow hr.one_lt]
      have h1 : Nat.log r n < a := Nat.log_lt_of_lt_pow (by
        rintro rfl; have := hr.one_lt
        have : r ^ a ≥ r := Nat.le_self_pow (by omega) r
        omega) (by omega)
      have h2 : a - 1 ≤ Nat.log r n := Nat.le_log_of_pow_le hr.one_lt (by
        have : r ^ (a - 1) < r ^ a := Nat.pow_lt_pow_right hr.one_lt (by omega)
        omega)
      omega
    · rw [Finsupp.single_eq_of_ne hrq, add_zero]
      apply log_succ_eq hr
      intro k hk hrk
      apply hrq
      have : r ∣ q ^ a := hqa ▸ hrk ▸ dvd_pow_self r (by omega)
      exact (Nat.prime_dvd_prime_iff_eq hr hq).mp (hr.dvd_of_dvd_pow this)
  · simp [Nat.factorization_eq_zero_of_not_prime _ hr, Finsupp.single_apply,
      show q ≠ r from fun h => hr (h ▸ hq)]

/-- The base `q` of a prime power `q^a`, and `1` for other numbers. -/
def base (k : ℕ) : ℕ := if IsPrimePow k then k.minFac else 1

/-- **Reformulation lemma.** Let `p ≥ 1` and `p < p'` with no prime in `(p, p')`.
For every `m` with `p ≤ m < p'`,
`lcm(1..m) = lcm(1..p) · ∏_{p < k ≤ m} base k`. -/
theorem lcmUpto_gap {p p' : ℕ} (hp : 1 ≤ p) (hgap : ∀ k, p < k → k < p' → ¬ k.Prime)
    {m : ℕ} (hpm : p ≤ m) (hmp : m < p') :
    Nat.lcmUpto m = Nat.lcmUpto p * ∏ k ∈ Ioc p m, base k := by
  induction m, hpm using Nat.le_induction with
  | base => simp
  | succ m hpm ih =>
    rw [prod_Ioc_succ_top hpm, ← mul_assoc, ← ih (by omega)]
    unfold base
    split_ifs with hpp
    · obtain ⟨q, a, hq, ha, hqa⟩ := (isPrimePow_nat_iff _).mp hpp
      rw [lcmUpto_succ_of_primePow hq ha hqa, ← hqa, hq.pow_minFac (by omega)]
    · rw [lcmUpto_succ_of_not_primePow (by omega) hpp, mul_one]

/-- Prime powers inside a prime gap have exponent at least 2. -/
theorem exponent_ge_two {p p' k : ℕ} (hgap : ∀ k, p < k → k < p' → ¬ k.Prime)
    (hk1 : p < k) (hk2 : k < p') {q a : ℕ} (hq : q.Prime) (hqa : q ^ a = k) (ha : 1 ≤ a) :
    2 ≤ a := by
  by_contra h
  have : a = 1 := by omega
  subst this
  exact hgap k hk1 hk2 (by rw [← hqa, pow_one]; exact hq)

/-- **Erdős #458 at `p`, reformulated.** With `J = ∏_{p < k < p'} base k`,
`lcm(1..p'−1) < p · lcm(1..p)` iff `J < p`. -/
theorem erdos458_iff {p p' : ℕ} (hp : 1 ≤ p) (hpp' : p < p')
    (hgap : ∀ k, p < k → k < p' → ¬ k.Prime) :
    Nat.lcmUpto (p' - 1) < p * Nat.lcmUpto p ↔ ∏ k ∈ Ioo p p', base k < p := by
  have hIoo : Ioo p p' = Ioc p (p' - 1) := by
    ext k; simp only [mem_Ioo, mem_Ioc]; omega
  rw [lcmUpto_gap hp hgap (by omega) (by omega), ← hIoo, mul_comm (Nat.lcmUpto p)]
  exact Nat.mul_lt_mul_right (Nat.lcmUpto_pos p)

end NPrime.Erdos458

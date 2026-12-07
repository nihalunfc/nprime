/-
# Chakravala: the arithmetic core of "Bhāskara's stop is exactly in the middle"

Paper: docs/paper/chakravala/main.tex, Theorem "Middle of the cycle" and
Corollary for `p ≡ 3 (mod 4)`. Study: docs/research/CHAKRAVALA.md (row L3p).

The paper's argument has a conditional part (the *mirror condition*, checked for
every `d ≤ 200 000` but not proved) and an unconditional arithmetic part. The
conditional part is **not** formalised; the mirror condition stays a hypothesis.
Formalised here are the three arithmetic steps the proof rests on:

* `middle_norm`: if the middle element `β = a + b√p` (coprime `a, b`) has
  `k = a² − p b² ≠ 0`, `|k| < p` and `k ∣ a² + p b²`, `k ∣ 2ab`
  (which is what `β² / |k| = ε ∈ ℤ[√p]` says), then `|k| ∈ {1, 2}`;
* `no_tie`: for `p ≡ 3 (mod 4)` there is no tie `m₁² + m₂² = 2p`;
* `odd_length_cases`: the odd-length case `m² − p = K²` with `K² < p` (from
  `|k| < √p`) happens only for `(p, K, m) = (3, 1, 2)` or `(5, 2, 3)`.

**Gap found (paper v1.1).** `odd_length_cases` shows that v1.1's exclusion of odd `C`
covers every prime `p ≡ 3 (mod 4)` except `p = 3`, and `p = 3` really is an
exception: `a₀ = 2`, `k₀ = 2² − 3 = 1`, so the chakravala stops at once with `C(3) = 1`
and `(C − 2)/2` is not an index. The v1.1 corollary ("every prime `p ≡ 3 (mod 4)`")
is false at `p = 3`. Paper v1.2/v1.3 state the law for `p > 7` and prove it by a different,
unconditional route (palindrome of the continued fraction + nearest-square
singularisation); that route is not formalised here. `chakravala_three` records the
`p = 3` run.
-/
import Mathlib.Tactic
import Mathlib.Data.Nat.Prime.Basic
import Mathlib.Data.Int.GCD

namespace NPrime.Chakravala

/-- **Middle norm.** -/
theorem middle_norm {p : ℕ} (hp : p.Prime) {a b k : ℤ} (hab : IsCoprime a b)
    (hk : k = a ^ 2 - p * b ^ 2) (hk0 : k ≠ 0) (hkp : |k| < p)
    (h1 : k ∣ a ^ 2 + p * b ^ 2) (h2 : k ∣ 2 * a * b) :
    |k| = 1 ∨ |k| = 2 := by
  -- k divides 2a² and 2p b²
  have hA : k ∣ 2 * a ^ 2 := by
    have : 2 * a ^ 2 = (a ^ 2 + p * b ^ 2) + k := by rw [hk]; ring
    rw [this]; exact dvd_add h1 dvd_rfl
  have hB : k ∣ 2 * p * b ^ 2 := by
    have : 2 * p * b ^ 2 = (a ^ 2 + p * b ^ 2) - k := by rw [hk]; ring
    rw [this]; exact dvd_sub h1 dvd_rfl
  -- no odd prime divides k
  have hodd : ∀ q : ℕ, q.Prime → (q : ℤ) ∣ k → q = 2 := by
    intro q hq hqk
    by_contra hq2
    have hqZ : Prime (q : ℤ) := Nat.prime_iff_prime_int.mp hq
    have hq2' : ¬ (q : ℤ) ∣ 2 := by
      intro h
      have := Int.le_of_dvd (by norm_num) h
      have h2 := hq.two_le
      have : q ≤ 2 := by exact_mod_cast this
      omega
    have hqa : (q : ℤ) ∣ a := by
      have := dvd_trans hqk hA
      rcases hqZ.dvd_or_dvd this with h | h
      · exact absurd h hq2'
      · exact hqZ.dvd_of_dvd_pow h
    have hqb : ¬ (q : ℤ) ∣ b := fun hb => hqZ.not_isUnit (hab.isUnit_of_dvd' hqa hb)
    have hqp : (q : ℤ) ∣ p := by
      have := dvd_trans hqk hB
      rcases hqZ.dvd_or_dvd this with h | h
      · rcases hqZ.dvd_or_dvd h with h' | h'
        · exact absurd h' hq2'
        · exact h'
      · exact absurd (hqZ.dvd_of_dvd_pow h) hqb
    have hqp' : q = p := (Nat.prime_dvd_prime_iff_eq hq hp).mp (by exact_mod_cast hqp)
    -- but q ≤ |k| < p
    have : (q : ℤ) ≤ |k| := by
      have := Int.le_of_dvd (abs_pos.mpr hk0) ((dvd_abs _ _).mpr hqk)
      exact this
    rw [hqp'] at this; linarith
  -- 4 does not divide k
  have h4 : ¬ (4 : ℤ) ∣ k := by
    intro h4
    have ha : (2 : ℤ) ∣ a := by
      have : (4 : ℤ) ∣ 2 * a ^ 2 := dvd_trans h4 hA
      have : (2 : ℤ) ∣ a ^ 2 := by
        obtain ⟨c, hc⟩ := this; exact ⟨c, by linarith⟩
      exact Int.prime_two.dvd_of_dvd_pow this
    have hb : ¬ (2 : ℤ) ∣ b := fun hb => Int.prime_two.not_isUnit (hab.isUnit_of_dvd' ha hb)
    have hp2 : (p : ℤ) % 4 ≠ 0 := by
      intro h
      have : (2 : ℤ) ∣ p := by omega
      have : (2 : ℕ) ∣ p := by exact_mod_cast this
      have := (Nat.prime_dvd_prime_iff_eq Nat.prime_two hp).mp this
      subst this; omega
    obtain ⟨a', rfl⟩ := ha
    obtain ⟨b', hb'⟩ : ∃ b', b = 2 * b' + 1 := ⟨b / 2, by omega⟩
    subst hb'
    have : k = 4 * (a' ^ 2 - p * (b' ^ 2 + b')) - p := by rw [hk]; ring
    omega
  -- so |k| is 1 or 2
  have hpos : 0 < |k| := abs_pos.mpr hk0
  set K := (|k|).toNat with hK
  have hKk : (K : ℤ) = |k| := Int.toNat_of_nonneg (abs_nonneg k)
  have hKdvd : ∀ q : ℕ, q.Prime → q ∣ K → q = 2 := by
    intro q hq hqK
    apply hodd q hq
    have : (q : ℤ) ∣ |k| := by rw [← hKk]; exact_mod_cast hqK
    exact (dvd_abs _ _).mp this
  have hK4 : ¬ 4 ∣ K := by
    intro h; apply h4
    have : (4 : ℤ) ∣ |k| := by rw [← hKk]; exact_mod_cast h
    exact (dvd_abs _ _).mp this
  have hK0 : K ≠ 0 := by intro h; rw [h] at hKk; simp at hKk; linarith
  -- K is a power of 2 (every prime factor is 2) and not divisible by 4
  have : K = 1 ∨ K = 2 := by
    by_contra hc; push_neg at hc
    obtain ⟨q, hq, hqK⟩ := Nat.exists_prime_and_dvd hc.1
    have hq2 := hKdvd q hq hqK; subst hq2
    obtain ⟨K', hK'⟩ := hqK
    have hK'1 : K' ≠ 1 := by rintro rfl; omega
    obtain ⟨r, hr, hrK'⟩ := Nat.exists_prime_and_dvd hK'1
    have hr2 := hKdvd r hr (by rw [hK']; exact Dvd.dvd.mul_left hrK' 2); subst hr2
    exact hK4 (by rw [hK', show (4 : ℕ) = 2 * 2 by rfl]; exact Nat.mul_dvd_mul_left 2 hrK')
  rcases this with h | h
  · left; rw [← hKk, h]; simp
  · right; rw [← hKk, h]; simp

/-- **No ties for `p ≡ 3 (mod 4)`.** A tie means `d − m₁² = m₂² − d`, i.e.
`m₁² + m₂² = 2p`; for `p ≡ 3 (mod 4)` this has no integer solution. -/
theorem no_tie {p : ℕ} (hp : p % 4 = 3) (m₁ m₂ : ℕ) : m₁ ^ 2 + m₂ ^ 2 ≠ 2 * p := by
  intro h
  have h1 : m₁ ^ 2 % 8 = 0 ∨ m₁ ^ 2 % 8 = 1 ∨ m₁ ^ 2 % 8 = 4 := by
    have : m₁ % 8 < 8 := Nat.mod_lt _ (by norm_num)
    rw [Nat.pow_mod]; interval_cases m₁ % 8 <;> simp
  have h2 : m₂ ^ 2 % 8 = 0 ∨ m₂ ^ 2 % 8 = 1 ∨ m₂ ^ 2 % 8 = 4 := by
    have : m₂ % 8 < 8 := Nat.mod_lt _ (by norm_num)
    rw [Nat.pow_mod]; interval_cases m₂ % 8 <;> simp
  omega

/-- **Odd cycle length.** If `m² = p + K²` with `p` prime and `K² < p`
(the bound `|k| < √p`), then `(p, K, m)` is `(3, 1, 2)` or `(5, 2, 3)`.
So for primes `p ≡ 3 (mod 4)` the odd case is excluded only when `p ≠ 3`. -/
theorem odd_length_cases {p K m : ℕ} (hp : p.Prime) (h : m ^ 2 = p + K ^ 2)
    (hK : K ^ 2 < p) : (p = 3 ∧ K = 1 ∧ m = 2) ∨ (p = 5 ∧ K = 2 ∧ m = 3) := by
  have hmK : K < m := by
    by_contra hc; push_neg at hc
    have := Nat.pow_le_pow_left hc 2; have := hp.pos; omega
  -- p = (m - K)(m + K)
  have hfac : p = (m - K) * (m + K) := by
    obtain ⟨t, rfl⟩ : ∃ t, m = K + t := ⟨m - K, by omega⟩
    rw [show K + t - K = t by omega]
    nlinarith
  have hdvd : (m - K) ∣ p := ⟨m + K, hfac⟩
  rcases (Nat.dvd_prime hp).mp hdvd with h1 | h1
  · -- m - K = 1, so p = 2K + 1, and K² < 2K + 1 forces K ≤ 2
    have hm : m = K + 1 := by omega
    have hp' : p = 2 * K + 1 := by rw [hfac, h1, hm]; ring
    have hK2 : K ≤ 2 := by nlinarith
    interval_cases K
    · subst hp'; exact absurd hp (by norm_num)
    · left; omega
    · right; omega
  · -- m - K = p would make m + K = 1
    have : m + K = 1 := by
      have hp0 := hp.pos
      have : p * 1 = p * (m + K) := by rw [mul_one]; nth_rewrite 1 [hfac]; rw [h1]
      exact (Nat.eq_of_mul_eq_mul_left hp0 this).symm
    have hK0 : K = 0 := by omega
    have hm1 : m = 1 := by omega
    subst hK0 hm1
    have := hp.one_lt
    simp at h; omega

/-- The `p = 3` run: the nearest integer to `√3` is `2`, and `2² − 3·1² = 1`, so the
chakravala stops at its first triple and `C(3) = 1` is odd. -/
theorem chakravala_three : (2 : ℤ) ^ 2 - 3 * 1 ^ 2 = 1 ∧ (1 : ℕ) ^ 2 < 3 ∧ 3 < (2 : ℕ) ^ 2 ∧
    (2 : ℕ) ^ 2 - 3 < 3 - 1 ^ 2 := by decide

end NPrime.Chakravala

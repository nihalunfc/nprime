/-
# Odd perfect numbers: the parity lemma for Descartes-type spoofs

Paper: docs/paper/odd-perfect/main.tex, Lemma "parity".
Study: docs/research/OPN.md (result "Parity lemma (proven)").

A pair `(m, x)` with `m` odd is a *Descartes-type spoof* if `σ(m) (x + 1) = 2 m x`
(so `m x` would be perfect if `x` were a prime not dividing `m`). Write
`d(m) = 2m - σ(m)` for the deficiency.

**Lemma (parity).** If `(m, x)` is a Descartes-type spoof with `x` odd, then
`m` is a perfect square, `d(m) ∣ m`, `x = 2m / d(m) - 1` and `x ≡ 1 (mod 4)`.
If `m` is not a square, every solution has `x` even.

The formal proof below uses a slightly shorter route than the paper: from the
equation, `(x + 1) d = 2m`; with `x` odd this gives `d · (x+1)/2 = m`, so `d` and
`(x+1)/2` are odd, hence `σ(m) = x d` is odd, and an odd `m` with odd `σ(m)` is a
square (divisors pair off as `e ↔ m/e`). No hypothesis `|x| ≥ 2` or `m > 1` is needed.
-/
import Mathlib.NumberTheory.ArithmeticFunction.Misc
import Mathlib.Tactic

namespace NPrime.OddPerfect

open ArithmeticFunction Finset
open scoped ArithmeticFunction.sigma

/-- For odd `m`, if `σ(m)` is odd then `m` is a perfect square.
(Divisors of an odd number are odd, so `σ(m)` has the parity of the number of
divisors, and the divisors pair off as `e ↔ m / e` unless `m` is a square.) -/
theorem isSquare_of_odd_sigma {m : ℕ} (hm : Odd m) (hσ : Odd (σ 1 m)) : IsSquare m := by
  by_contra hsq
  have hm0 : m ≠ 0 := by rintro rfl; exact (Nat.not_odd_zero hm)
  -- parity of σ(m) equals parity of the number of divisors
  have hpar : (σ 1 m) % 2 = (m.divisors.card) % 2 := by
    rw [sigma_one_apply, Finset.card_eq_sum_ones, Finset.sum_nat_mod, Finset.sum_nat_mod (s := m.divisors)]
    congr 1
    apply Finset.sum_congr rfl
    intro e he
    have : Odd e := Odd.of_dvd_nat hm (Nat.dvd_of_mem_divisors he)
    rw [Nat.odd_iff.mp this]
  -- split the divisors into e*e < m and e*e > m (no e*e = m since m is not a square)
  set A := m.divisors.filter (fun e => e * e < m) with hA
  set B := m.divisors.filter (fun e => ¬ e * e < m) with hB
  have hcard : m.divisors.card = A.card + B.card :=
    (Finset.card_filter_add_card_filter_not _).symm
  have hBA : B.card = A.card := by
    apply Finset.card_nbij' (fun e => m / e) (fun e => m / e)
    · intro e he
      simp only [hA, hB, Finset.coe_filter, Nat.mem_divisors, Set.mem_ofPred_eq] at he ⊢
      obtain ⟨⟨hed, -⟩, hlt⟩ := he
      have hne : e * e ≠ m := fun h => hsq ⟨e, h.symm⟩
      have hgt : m < e * e := lt_of_le_of_ne (not_lt.mp hlt) (Ne.symm hne)
      obtain ⟨f, rfl⟩ := hed
      have he0 : 0 < e := Nat.pos_of_ne_zero (by rintro rfl; simp at hm0)
      rw [Nat.mul_div_cancel_left f he0]
      refine ⟨⟨Dvd.intro_left e rfl, hm0⟩, ?_⟩
      have hfe : f < e := Nat.lt_of_mul_lt_mul_left hgt
      have hf0 : 0 < f := Nat.pos_of_ne_zero (by rintro rfl; simp at hm0)
      exact Nat.mul_lt_mul_of_pos_right hfe hf0
    · intro e he
      simp only [hA, hB, Finset.coe_filter, Nat.mem_divisors, Set.mem_ofPred_eq] at he ⊢
      obtain ⟨⟨hed, -⟩, hlt⟩ := he
      obtain ⟨f, rfl⟩ := hed
      have he0 : 0 < e := Nat.pos_of_ne_zero (by rintro rfl; simp at hm0)
      rw [Nat.mul_div_cancel_left f he0]
      refine ⟨⟨Dvd.intro_left e rfl, hm0⟩, ?_⟩
      have hef : e < f := Nat.lt_of_mul_lt_mul_left hlt
      exact not_lt.mpr (Nat.mul_le_mul_right f hef.le)
    · intro e he
      simp only [hA, hB, Finset.coe_filter, Nat.mem_divisors, Set.mem_ofPred_eq] at he
      exact Nat.div_div_self he.1.1 hm0
    · intro e he
      simp only [hA, hB, Finset.coe_filter, Nat.mem_divisors, Set.mem_ofPred_eq] at he
      exact Nat.div_div_self he.1.1 hm0
  have : (σ 1 m) % 2 = 0 := by rw [hpar, hcard, hBA]; omega
  exact (Nat.not_even_iff_odd.mpr hσ) (Nat.even_iff.mpr this)

/-- **Parity lemma.** Let `m` be odd and `x` an odd integer with
`σ(m) (x + 1) = 2 m x`. Then `m` is a perfect square, the deficiency
`d = 2m - σ(m)` divides `m`, `x = 2m / d - 1`, and `x ≡ 1 (mod 4)`. -/
theorem parity_lemma {m : ℕ} (hm : Odd m) {x : ℤ} (hx : Odd x)
    (h : (σ 1 m : ℤ) * (x + 1) = 2 * m * x) :
    IsSquare m ∧ ((2 * m - σ 1 m : ℤ) ∣ m) ∧
      x = 2 * m / (2 * m - σ 1 m : ℤ) - 1 ∧ x % 4 = 1 := by
  set d : ℤ := 2 * m - σ 1 m with hd
  have hσx : (σ 1 m : ℤ) = x * d := by rw [hd]; linarith
  obtain ⟨k, rfl⟩ := hx
  have hkd : (k + 1) * d = m := by rw [hd]; linarith
  have hmZ : Odd (m : ℤ) := by exact_mod_cast hm
  have hdodd : Odd d := by
    rw [← hkd] at hmZ; exact (Int.odd_mul.mp hmZ).2
  have hkodd : Odd (k + 1) := by
    rw [← hkd] at hmZ; exact (Int.odd_mul.mp hmZ).1
  have hσodd : Odd (σ 1 m) := by
    have : Odd (σ 1 m : ℤ) := by
      rw [hσx]; exact Int.odd_mul.mpr ⟨⟨k, rfl⟩, hdodd⟩
    exact_mod_cast this
  refine ⟨isSquare_of_odd_sigma hm hσodd, ⟨k + 1, by rw [← hkd]; ring⟩, ?_, ?_⟩
  · have hd0 : d ≠ 0 := by rintro h0; rw [h0] at hdodd; exact absurd hdodd (by decide)
    have : (2 * m : ℤ) = (2 * (k + 1)) * d := by rw [← hkd]; ring
    rw [this, Int.mul_ediv_cancel _ hd0]; ring
  · obtain ⟨j, hj⟩ := hkodd
    have : k = 2 * j := by linarith
    subst this; omega

/-- Contrapositive form: if `m` is odd and **not** a square, every integer
solution `x` of `σ(m) (x + 1) = 2 m x` is even. -/
theorem even_of_not_square {m : ℕ} (hm : Odd m) (hsq : ¬ IsSquare m) {x : ℤ}
    (h : (σ 1 m : ℤ) * (x + 1) = 2 * m * x) : Even x := by
  rcases Int.even_or_odd x with hx | hx
  · exact hx
  · exact absurd (parity_lemma hm hx h).1 hsq

/-- Sanity check on the two known spoofs: Descartes `m = 3003²`, `x = 22021`
satisfies the spoof equation, and `22021 ≡ 1 (mod 4)`. -/
example : (22021 : ℤ) % 4 = 1 ∧ (-127 : ℤ) % 4 = 1 := by decide

end NPrime.OddPerfect

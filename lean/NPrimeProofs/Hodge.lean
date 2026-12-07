/-
# Hodge study H1: the coset lower bound `(p+1)! (m − p) / p`

Paper: docs/paper/hodge/main.tex, Proposition "law" (`prop:law`).
Study: docs/research/HODGE.md (result R2b), docs/research/CLAY_HODGE.md.

Setting: `p ≥ 5` prime, `m = p s`, every prime factor of `m` at least `p`
(`coprime_conditions` turns this into `gcd(s, 2) = gcd(s, p−1) = gcd(s, p+1) = 1`,
which is all the proof uses). For `x ≢ 0 (mod s)` the coset character is
`α_x = (x, x + s, …, x + (p−1)s, −p x)` in `(ℤ/m)^(p+1)`.

Formalised (all of the combinatorial content of the proposition):
* `alpha_sum`: the entries sum to `0` in `ℤ/m`;
* `alpha_ne_zero`, `alpha_injective`: the `p + 1` entries are non-zero and distinct;
* `alpha_no_pair`: no two entries sum to `0`, so `α_x` does not split into pairs;
* `alpha_hodge`: for every unit `t` of `ℤ/m`, `∑ ⟨t a_i⟩ = (p+1)/2 · m`, which is
  Shioda's Hodge condition `∑⟨t a_i⟩ = (k+1) m` with `n = p − 1 = 2k`;
* `card_lower_bound`: the ordered characters obtained from all `x ∈ (0, s)` and all
  orderings are pairwise different, so there are exactly `(p+1)! (s − 1)` of them,
  and `(p+1)! (s − 1) = (p+1)! (m − p) / p`.

Not formalised (cited background, outside the reach of Mathlib today): Shioda's
theorem that a character satisfying the Hodge condition spans a rational Hodge
class of the Fermat variety `X_m^(p−1)`, and Shioda–Ran's theorem that classes of
linear subspaces are exactly the pair-decomposable characters. The formal result
is the statement about characters; the step to Hodge classes uses those theorems.
-/
import Mathlib.Data.ZMod.Units
import Mathlib.Data.Fintype.Perm
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Tactic

namespace NPrime.Hodge

open Finset

/-- The coset character `α_x` as a function `Fin (p+1) → ℤ/(p s)`. -/
def alpha (p s x : ℕ) : Fin (p + 1) → ZMod (p * s) :=
  fun i => if (i : ℕ) < p then ((x + (i : ℕ) * s : ℕ) : ZMod (p * s))
    else -((p * x : ℕ) : ZMod (p * s))

/-- "Every prime factor of `m = p s` is at least `p`" gives the three coprimality
conditions used below. -/
theorem coprime_conditions {p s : ℕ} (hp : p.Prime) (hp5 : 5 ≤ p)
    (hs : ∀ q : ℕ, q.Prime → q ∣ s → p ≤ q) :
    Nat.Coprime s 2 ∧ Nat.Coprime s (p - 1) ∧ Nat.Coprime s (p + 1) := by
  refine ⟨?_, ?_, ?_⟩ <;> apply Nat.coprime_of_dvd <;> intro q hq hqs hqn
  · have := hs q hq hqs; have := Nat.le_of_dvd (by norm_num) hqn; omega
  · have := hs q hq hqs; have := Nat.le_of_dvd (by omega) hqn; omega
  · have h1 := hs q hq hqs; have h2 := Nat.le_of_dvd (by omega) hqn
    rcases (show q = p ∨ q = p + 1 by omega) with rfl | rfl
    · have : q ∣ 1 := (Nat.dvd_add_right (dvd_refl q)).mp hqn
      exact hq.one_lt.ne' (Nat.dvd_one.mp this)
    · -- p + 1 is even and larger than 2, so not prime
      have h2p : 2 ∣ p + 1 := by
        rcases hp.eq_one_or_self_of_dvd 2 (by
          rcases Nat.even_or_odd p with ⟨r, hr⟩ | ⟨r, hr⟩
          · exfalso
            have : 2 ∣ p := ⟨r, by omega⟩
            rcases hp.eq_one_or_self_of_dvd 2 this with h | h <;> omega
          · exact absurd hq (by
              rw [show p + 1 = 2 * (r + 1) by omega]
              exact Nat.not_prime_mul (by norm_num) (by omega))) with h | h <;> omega
      rcases hq.eq_one_or_self_of_dvd 2 h2p with h | h <;> omega

/-- A number coprime to `s` that kills `x` in `ℤ/s` forces `s ∣ x`. -/
theorem dvd_of_coprime_mul {s c x : ℕ} (hc : Nat.Coprime c s)
    (h : ((c * x : ℕ) : ZMod s) = 0) : s ∣ x := by
  rw [ZMod.natCast_eq_zero_iff] at h
  exact (Nat.Coprime.symm hc).dvd_of_dvd_mul_left h

section

variable {p s x : ℕ}

theorem alpha_lt {i : Fin (p + 1)} (hi : (i : ℕ) < p) :
    alpha p s x i = ((x + (i : ℕ) * s : ℕ) : ZMod (p * s)) := by
  simp [alpha, hi]

theorem alpha_last : alpha p s x (Fin.last p) = -((p * x : ℕ) : ZMod (p * s)) := by
  simp [alpha]

/-- Reduction mod `s` of an entry of the coset. -/
theorem cast_coset (i : ℕ) :
    (ZMod.castHom (dvd_mul_left s p) (ZMod s)) ((x + i * s : ℕ) : ZMod (p * s)) = (x : ZMod s) := by
  simp [ZMod.natCast_self]

/-- **The entries sum to zero.** -/
theorem alpha_sum (hp : Odd p) : ∑ i, alpha p s x i = 0 := by
  rw [Fin.sum_univ_castSucc, alpha_last]
  have h1 : ∑ i : Fin p, alpha p s x (Fin.castSucc i)
      = ∑ i ∈ range p, ((x + i * s : ℕ) : ZMod (p * s)) := by
    rw [← Fin.sum_univ_eq_sum_range]
    apply Finset.sum_congr rfl; intro i _; rw [alpha_lt (by simp)]; rfl
  rw [h1, ← Nat.cast_sum, Finset.sum_add_distrib, sum_const, card_range, smul_eq_mul,
    ← Finset.sum_mul]
  obtain ⟨h, rfl⟩ := hp
  have hg : ∑ i ∈ range (2 * h + 1), i = (2 * h + 1) * h := by
    have := Finset.sum_range_id_mul_two (2 * h + 1)
    simp only [Nat.add_sub_cancel] at this
    nlinarith
  rw [hg]
  have hz : (((2 * h + 1) * s : ℕ) : ZMod ((2 * h + 1) * s)) = 0 := ZMod.natCast_self _
  push_cast at hz ⊢
  linear_combination (h : ZMod ((2 * h + 1) * s)) * hz

/-- **Non-zero entries.** -/
theorem alpha_ne_zero (hp0 : 0 < p) (hx : ¬ s ∣ x) (i : Fin (p + 1)) : alpha p s x i ≠ 0 := by
  by_cases hi : (i : ℕ) < p
  · rw [alpha_lt hi]; intro h
    have := congrArg (ZMod.castHom (dvd_mul_left s p) (ZMod s)) h
    rw [cast_coset, map_zero, ZMod.natCast_eq_zero_iff] at this
    exact hx this
  · have : i = Fin.last p := Fin.ext (by have := i.isLt; simp; omega)
    rw [this, alpha_last, ne_eq, neg_eq_zero, ZMod.natCast_eq_zero_iff]
    intro h
    exact hx (Nat.dvd_of_mul_dvd_mul_left hp0 h)

/-- An entry of the coset is congruent to `x` mod `s`; the last entry to `−p x`. -/
theorem alpha_mod_s (i : Fin (p + 1)) :
    (ZMod.castHom (dvd_mul_left s p) (ZMod s)) (alpha p s x i) = (x : ZMod s) ∨
    (ZMod.castHom (dvd_mul_left s p) (ZMod s)) (alpha p s x i) = -((p * x : ℕ) : ZMod s) := by
  by_cases hi : (i : ℕ) < p
  · left; rw [alpha_lt hi, cast_coset]
  · right; simp [alpha, hi]

/-- **Distinct entries.** -/
theorem alpha_injective (hs : Nat.Coprime s (p + 1)) (hx : ¬ s ∣ x) :
    Function.Injective (alpha p s x) := by
  intro i j hij
  have hlast : ∀ k : Fin (p + 1), (k : ℕ) < p →
      alpha p s x k ≠ alpha p s x (Fin.last p) := by
    intro k hk h
    rw [alpha_lt hk, alpha_last] at h
    have := congrArg (ZMod.castHom (dvd_mul_left s p) (ZMod s)) h
    rw [cast_coset] at this
    simp only [map_neg, map_natCast] at this
    apply hx
    apply dvd_of_coprime_mul (Nat.Coprime.symm hs)
    push_cast at this ⊢; linear_combination this
  by_cases hi : (i : ℕ) < p <;> by_cases hj : (j : ℕ) < p
  · rw [alpha_lt hi, alpha_lt hj, ZMod.natCast_eq_natCast_iff] at hij
    have h1 := Nat.ModEq.add_left_cancel' x hij
    have hs0 : s ≠ 0 := by rintro rfl; rw [Nat.coprime_zero_left] at hs; omega
    have h2 : (i : ℕ) ≡ j [MOD p] := Nat.ModEq.mul_right_cancel' hs0 h1
    exact Fin.ext (by
      unfold Nat.ModEq at h2; rwa [Nat.mod_eq_of_lt hi, Nat.mod_eq_of_lt hj] at h2)
  · have : j = Fin.last p := Fin.ext (by have := j.isLt; simp; omega)
    subst this; exact absurd hij (hlast i hi)
  · have : i = Fin.last p := Fin.ext (by have := i.isLt; simp; omega)
    subst this; exact absurd hij.symm (hlast j hj)
  · exact Fin.ext (by have := i.isLt; have := j.isLt; omega)

/-- **No pair sums to zero**, so `α_x` does not split into pairs `a + b ≡ 0`. -/
theorem alpha_no_pair (hs2 : Nat.Coprime s 2) (hs1 : Nat.Coprime s (p - 1)) (hp : 1 ≤ p)
    (hx : ¬ s ∣ x) {i j : Fin (p + 1)} (hij : i ≠ j) : alpha p s x i + alpha p s x j ≠ 0 := by
  intro h
  have hc := congrArg (ZMod.castHom (dvd_mul_left s p) (ZMod s)) h
  rw [map_add, map_zero] at hc
  have key : ∀ k l : Fin (p + 1), (k : ℕ) < p → ¬ (l : ℕ) < p →
      (ZMod.castHom (dvd_mul_left s p) (ZMod s)) (alpha p s x k) +
      (ZMod.castHom (dvd_mul_left s p) (ZMod s)) (alpha p s x l) = 0 → False := by
    intro k l hk hl hkl
    have hlast : l = Fin.last p := Fin.ext (by have := l.isLt; simp; omega)
    rw [alpha_lt hk, cast_coset, hlast, alpha_last] at hkl
    simp only [map_neg, map_natCast] at hkl
    apply hx; apply dvd_of_coprime_mul (Nat.Coprime.symm hs1)
    rw [Nat.cast_mul, Nat.cast_sub hp]; push_cast at hkl ⊢
    linear_combination -hkl
  by_cases hi : (i : ℕ) < p <;> by_cases hj : (j : ℕ) < p
  · rw [alpha_lt hi, alpha_lt hj, cast_coset, cast_coset] at hc
    apply hx; apply dvd_of_coprime_mul (Nat.Coprime.symm hs2)
    push_cast; linear_combination hc
  · exact key i j hi hj hc
  · exact key j i hj hi (by rw [add_comm]; exact hc)
  · exact hij (Fin.ext (by have := i.isLt; have := j.isLt; omega))

/-- Summing a function of `(c + T i) mod p` over `i < p` permutes `range p`
when `T` is prime to `p`. -/
theorem sum_affine_perm {p T : ℕ} (hT : Nat.Coprime T p) (c : ℕ) (f : ℕ → ℕ) :
    ∑ i ∈ range p, f ((c + T * i) % p) = ∑ j ∈ range p, f j := by
  rcases Nat.eq_zero_or_pos p with rfl | hp0
  · simp
  have hinj : Set.InjOn (fun i => (c + T * i) % p) (range p) := by
    intro i hi j hj hij
    simp only [coe_range, Set.mem_Iio] at hi hj
    have h1 : c + T * i ≡ c + T * j [MOD p] := hij
    have h2 := Nat.ModEq.cancel_left_of_coprime (Nat.Coprime.symm hT)
      (Nat.ModEq.add_left_cancel' c h1)
    unfold Nat.ModEq at h2; rwa [Nat.mod_eq_of_lt hi, Nat.mod_eq_of_lt hj] at h2
  rw [← Finset.sum_image (f := f) hinj]
  congr 1
  apply Finset.eq_of_subset_of_card_le
  · intro j hj; simp only [mem_image, mem_range] at hj ⊢
    obtain ⟨i, -, rfl⟩ := hj; exact Nat.mod_lt _ hp0
  · rw [card_image_of_injOn hinj]

/-- **Hodge condition.** For every unit `t` of `ℤ/m`,
`∑ᵢ ⟨t aᵢ⟩ = (p + 1)/2 · m`, where `⟨y⟩ = y.val ∈ [0, m)`. -/
theorem alpha_hodge (hp : Odd p) (hs : Nat.Coprime s (p + 1)) (hx : ¬ s ∣ x)
    (t : (ZMod (p * s))ˣ) :
    ∑ i, ((t : ZMod (p * s)) * alpha p s x i).val = (p + 1) / 2 * (p * s) := by
  have hs0 : s ≠ 0 := by
    rintro rfl; rw [Nat.coprime_zero_left] at hs; obtain ⟨r, hr⟩ := hp; omega
  have hp0 : p ≠ 0 := by rintro rfl; exact absurd hp (by decide)
  have : NeZero (p * s) := ⟨Nat.mul_ne_zero hp0 hs0⟩
  set T := (t : ZMod (p * s)).val with hTdef
  have hTcop : Nat.Coprime T (p * s) := ZMod.val_coe_unit_coprime t
  have hTp : Nat.Coprime T p := Nat.Coprime.coprime_mul_right_right hTcop
  have hTs : Nat.Coprime T s := Nat.Coprime.coprime_mul_left_right hTcop
  have ht : (t : ZMod (p * s)) = (T : ZMod (p * s)) := (ZMod.natCast_zmod_val _).symm
  set y := T * x with hy
  have hr : y % s ≠ 0 := by
    intro h; apply hx
    have : s ∣ T * x := Nat.dvd_of_mod_eq_zero h
    exact (Nat.Coprime.symm hTs).dvd_of_dvd_mul_left this
  -- coset part
  have hcoset : ∀ i : ℕ, i < p →
      ((t : ZMod (p * s)) * ((x + i * s : ℕ) : ZMod (p * s))).val
        = y % s + s * ((y / s + T * i) % p) := by
    intro i _
    rw [ht, ← Nat.cast_mul, ZMod.val_natCast, mul_comm p s, Nat.mod_mul]
    have e : T * (x + i * s) = y + (T * i) * s := by rw [hy]; ring
    rw [e, Nat.add_mul_mod_self_right, Nat.add_mul_div_right _ _ (Nat.pos_of_ne_zero hs0)]
  -- last entry
  have hlastv : ((t : ZMod (p * s)) * -((p * x : ℕ) : ZMod (p * s))).val = p * s - p * (y % s) := by
    rw [ht, mul_neg, ← Nat.cast_mul, ZMod.neg_val, if_neg, ZMod.val_natCast]
    · congr 1
      rw [show T * (p * x) = p * y by rw [hy]; ring, Nat.mul_mod_mul_left]
    · rw [ZMod.natCast_eq_zero_iff, show T * (p * x) = p * y by rw [hy]; ring]
      intro h
      exact hr (Nat.mod_eq_zero_of_dvd (Nat.dvd_of_mul_dvd_mul_left (Nat.pos_of_ne_zero hp0) h))
  rw [Fin.sum_univ_castSucc]
  have hsum : ∑ i : Fin p, ((t : ZMod (p * s)) * alpha p s x (Fin.castSucc i)).val
      = ∑ i ∈ range p, (y % s + s * ((y / s + T * i) % p)) := by
    rw [← Fin.sum_univ_eq_sum_range (fun i => y % s + s * ((y / s + T * i) % p))]
    apply Finset.sum_congr rfl; intro i _
    rw [alpha_lt (by simp)]; exact hcoset i i.isLt
  rw [hsum, alpha_last, hlastv, Finset.sum_add_distrib, sum_const, card_range, smul_eq_mul,
    ← Finset.mul_sum, sum_affine_perm hTp (y / s) (fun j => j)]
  obtain ⟨h, rfl⟩ := hp
  have hg : ∑ i ∈ range (2 * h + 1), i = (2 * h + 1) * h := by
    have := Finset.sum_range_id_mul_two (2 * h + 1)
    simp only [Nat.add_sub_cancel] at this
    nlinarith
  rw [hg]
  have hrs : y % s < s := Nat.mod_lt _ (Nat.pos_of_ne_zero hs0)
  have hle : (2 * h + 1) * (y % s) ≤ (2 * h + 1) * s := Nat.mul_le_mul_left _ hrs.le
  rw [show (2 * h + 1 + 1) / 2 = h + 1 by omega]
  zify [hle]
  push_cast
  ring

end

/-- **The count.** For `p` odd with `gcd(s, 2(p−1)(p+1)) = 1`, the ordered
characters `α_x ∘ σ` (`0 < x < s`, `σ` a permutation of the `p + 1` positions)
are pairwise different: there are exactly `(p+1)! (s − 1)` of them. Each one is a
Hodge character with no pair summing to zero (the lemmas above, which are
invariant under reordering). -/
theorem card_lower_bound {p s : ℕ} (hp : Odd p) (hs2 : Nat.Coprime s 2)
    (hs1 : Nat.Coprime s (p - 1)) (hsp : Nat.Coprime s (p + 1)) :
    ((Finset.Ioo 0 s ×ˢ (univ : Finset (Equiv.Perm (Fin (p + 1))))).image
      (fun xσ => alpha p s xσ.1 ∘ xσ.2)).card = (p + 1).factorial * (s - 1) := by
  have hp1 : 1 ≤ p := by obtain ⟨h, rfl⟩ := hp; omega
  rw [card_image_of_injOn]
  · rw [card_product, Nat.card_Ioo, card_univ, Fintype.card_perm, Fintype.card_fin, mul_comm,
      Nat.sub_zero]
  · rintro ⟨x, σ⟩ hxσ ⟨y, τ⟩ hyτ heq
    simp only [coe_product, Set.mem_prod, coe_Ioo, Set.mem_Ioo, coe_univ, Set.mem_univ,
      and_true] at hxσ hyτ
    simp only at heq
    have hxs : ¬ s ∣ x := fun h => absurd (Nat.le_of_dvd hxσ.1 h) (by omega)
    have hys : ¬ s ∣ y := fun h => absurd (Nat.le_of_dvd hyτ.1 h) (by omega)
    have e1 : alpha p s x 0 = alpha p s y (τ (σ.symm 0)) := by
      have := congrFun heq (σ.symm 0); simpa using this
    have e2 : alpha p s y 0 = alpha p s x (σ (τ.symm 0)) := by
      have := congrFun heq (τ.symm 0); simpa using this.symm
    have hX : (ZMod.castHom (dvd_mul_left s p) (ZMod s)) (alpha p s y (τ (σ.symm 0)))
        = (x : ZMod s) := by
      rw [← e1, alpha_lt (by simp; omega)]
      simpa using cast_coset (p := p) (s := s) (x := x) 0
    have hY : (ZMod.castHom (dvd_mul_left s p) (ZMod s)) (alpha p s x (σ (τ.symm 0)))
        = (y : ZMod s) := by
      rw [← e2, alpha_lt (by simp; omega)]
      simpa using cast_coset (p := p) (s := s) (x := y) 0
    have hxy : (x : ZMod s) = y := by
      rcases alpha_mod_s (p := p) (s := s) (x := y) (τ (σ.symm 0)) with h1 | h1
      · rw [hX] at h1; exact h1
      rcases alpha_mod_s (p := p) (s := s) (x := x) (σ (τ.symm 0)) with h2 | h2
      · rw [hY] at h2; exact h2.symm
      -- x ≡ −p y and y ≡ −p x give (p−1)(p+1) x ≡ 0
      rw [hX] at h1; rw [hY] at h2
      exfalso
      apply hxs
      apply dvd_of_coprime_mul (c := (p - 1) * (p + 1))
        (Nat.coprime_mul_iff_left.mpr ⟨Nat.Coprime.symm hs1, Nat.Coprime.symm hsp⟩)
      rw [Nat.cast_mul, Nat.cast_mul, Nat.cast_sub hp1]
      push_cast at h1 h2 ⊢
      rw [h2] at h1
      linear_combination -h1
    have hxy' : x = y := by
      rw [ZMod.natCast_eq_natCast_iff] at hxy
      unfold Nat.ModEq at hxy
      rwa [Nat.mod_eq_of_lt hxσ.2, Nat.mod_eq_of_lt hyτ.2] at hxy
    subst hxy'
    have hinj := alpha_injective (p := p) hsp hxs
    have : σ = τ := by
      ext i
      have := congrFun heq i
      simp only [Function.comp] at this
      rw [hinj this]
    rw [this]


/-- Every ordered character counted in `card_lower_bound` is a Hodge character
(entries non-zero, sum zero, Shioda's condition for every unit `t`) with no pair of
entries summing to zero. -/
theorem image_props {p s : ℕ} (hp : Odd p) (hs2 : Nat.Coprime s 2)
    (hs1 : Nat.Coprime s (p - 1)) (hsp : Nat.Coprime s (p + 1)) :
    ∀ a ∈ (Finset.Ioo 0 s ×ˢ (univ : Finset (Equiv.Perm (Fin (p + 1))))).image
      (fun xσ => alpha p s xσ.1 ∘ xσ.2),
      (∀ i, a i ≠ 0) ∧ ∑ i, a i = 0 ∧
      (∀ t : (ZMod (p * s))ˣ, ∑ i, ((t : ZMod (p * s)) * a i).val = (p + 1) / 2 * (p * s)) ∧
      (∀ i j, i ≠ j → a i + a j ≠ 0) := by
  have hp1 : 1 ≤ p := by obtain ⟨h, rfl⟩ := hp; omega
  intro a ha
  simp only [mem_image, mem_product, mem_Ioo, mem_univ, and_true] at ha
  obtain ⟨⟨x, σ⟩, ⟨hx0, hxs⟩, rfl⟩ := ha
  have hx : ¬ s ∣ x := fun h => absurd (Nat.le_of_dvd hx0 h) (by omega)
  refine ⟨fun i => alpha_ne_zero (by omega) hx (σ i), ?_, fun t => ?_, fun i j hij => ?_⟩
  · simp only [Function.comp]
    rw [Equiv.sum_comp σ (alpha p s x)]; exact alpha_sum hp
  · simp only [Function.comp]
    rw [Equiv.sum_comp σ (fun i => ((t : ZMod (p * s)) * alpha p s x i).val)]
    exact alpha_hodge hp hsp hx t
  · exact alpha_no_pair hs2 hs1 hp1 hx (fun h => hij (σ.injective h))

/-- `(p+1)! (s − 1) = (p+1)! (m − p)/p` with `m = p s`; for `p = 5` this is `144 (m − 5)`
times `5`, i.e. `6! (m − 5)/5 = 144 (m − 5)`. -/
theorem count_formula (p s : ℕ) (hp : 0 < p) :
    (p + 1).factorial * (s - 1) = (p + 1).factorial * (p * s - p) / p := by
  rw [show p * s - p = p * (s - 1) by rw [Nat.mul_sub, mul_one],
    show (p + 1).factorial * (p * (s - 1)) = p * ((p + 1).factorial * (s - 1)) by ring,
    Nat.mul_div_cancel_left _ hp]

end NPrime.Hodge

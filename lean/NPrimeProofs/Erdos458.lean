/-
# Erdős Problem #458: the exponent-budget lemma

Paper: docs/paper/erdos/main.tex, Lemma "exponent budget".
Study: docs/research/ERDOS.md.

Let `p < p'` be consecutive primes with gap `g = p' - p`, and suppose `g < 2√p`
(stated here without square roots as `g² < 4p`). The lcm jump across the gap is
`J = ∏ q` over the prime powers `q^a` (`a ≥ 2`) strictly inside `(p, p')`, and
Erdős #458 fails at `p` exactly when `J ≥ p`.

Formalised here:
* `pow_gap_bound`: for `d ≥ 2`, the gap contains at most one perfect `d`-th power
  (part 1 of the lemma, first sentence);
* `exponents_distinct`, `exponents_coprime`: two different prime powers in the gap
  have different and coprime exponents (part 1, second sentence);
* `three_le_card`: if `p ≥ 11` and `J ≥ p`, the gap holds **at least three**
  prime powers (part 3, first claim) — the headline statement
  "a counterexample needs ≥ 3 prime powers in one prime gap".

The proof of `three_le_card` needs only that two prime powers in the gap have
different exponents, so it is a little stronger than the paper's (it does not
use coprimality). The numeric fact `(p + g)^5 ≤ p^6` used for `p ≥ 11` is the
paper's "log p / log(p + 2√p) > 5/6 at p = 11"; it is proved for `p ≥ 100` by
algebra and checked by the kernel for `11 ≤ p < 100`.

The reformulation `lcm(1..p'-1) = lcm(1..p) · J` is in `Erdos458Lcm.lean`.
Not formalised: the "`p ≥ 1000` ⇒ `{2,3} ⊆ S` or `|S| ≥ 5`" refinement (an enumeration).
-/
import Mathlib.Tactic
import Mathlib.Data.Nat.Prime.Basic

namespace NPrime.Erdos458

open Finset

/-- Bernoulli-type bound: `a^(n+1) + (n+1) a^n ≤ (a+1)^(n+1)`. -/
theorem bernoulli_nat (a n : ℕ) : a ^ (n + 1) + (n + 1) * a ^ n ≤ (a + 1) ^ (n + 1) := by
  induction n with
  | zero => simp
  | succ n ih =>
    have h1 : (a + 1) ^ (n + 2) = (a + 1) ^ (n + 1) * (a + 1) := pow_succ _ _
    have h2 : a ^ (n + 2) = a ^ (n + 1) * a := pow_succ _ _
    have h3 : a ^ (n + 1) = a ^ n * a := pow_succ _ _
    rw [h1, h2]
    nlinarith [Nat.zero_le (a ^ n), Nat.zero_le a]

/-- **Part 1.** If `g² < 4p` with `g = p' - p`, the open interval `(p, p')`
contains at most one perfect `d`-th power for each `d ≥ 2`. -/
theorem pow_gap_bound {p p' d a b : ℕ} (hd : 2 ≤ d) (hgap : (p' - p) ^ 2 < 4 * p)
    (ha : p < a ^ d) (hb : b ^ d < p') (hab : a < b) : False := by
  obtain ⟨n, rfl⟩ : ∃ n, d = n + 1 := ⟨d - 1, by omega⟩
  have hbern := bernoulli_nat a n
  have hmono : (a + 1) ^ (n + 1) ≤ b ^ (n + 1) := Nat.pow_le_pow_left hab _
  -- the gap is wider than (n+1) a^n
  have hg : (n + 1) * a ^ n < p' - p := by omega
  have hsq : ((n + 1) * a ^ n) ^ 2 < 4 * p := lt_of_le_of_lt (Nat.pow_le_pow_left hg.le 2) hgap
  -- but ((n+1) a^n)^2 ≥ 4 a^(2n) ≥ 4 a^(n+1) > 4p
  have ha1 : 1 ≤ a := by
    rcases Nat.eq_zero_or_pos a with h | h
    · subst h; simp at ha
    · exact h
  have h2n : a ^ (n + 1) ≤ a ^ (2 * n) := Nat.pow_le_pow_right ha1 (by omega)
  have hn2 : 2 ≤ n + 1 := hd
  have : 4 * a ^ (2 * n) ≤ ((n + 1) * a ^ n) ^ 2 := by
    rw [mul_pow, ← pow_mul, mul_comm n 2]
    exact Nat.mul_le_mul_right _ (by nlinarith)
  omega

/-- A prime power in the gap: `q` prime, exponent `a ≥ 2`, `p < q^a < p'`. -/
def InGap (p p' : ℕ) (x : ℕ × ℕ) : Prop :=
  x.1.Prime ∧ 2 ≤ x.2 ∧ p < x.1 ^ x.2 ∧ x.1 ^ x.2 < p'

/-- Two prime powers in the gap with a common factor `d ≥ 2` of their exponents
are equal (they are both `d`-th powers). -/
theorem eq_of_common_exponent {p p' : ℕ} (hgap : (p' - p) ^ 2 < 4 * p)
    {x y : ℕ × ℕ} (hx : InGap p p' x) (hy : InGap p p' y) {d : ℕ} (hd : 2 ≤ d)
    (hdx : d ∣ x.2) (hdy : d ∣ y.2) : x = y := by
  obtain ⟨hqp, hqa, hxl, hxu⟩ := hx
  obtain ⟨hrp, hrb, hyl, hyu⟩ := hy
  obtain ⟨u, hu⟩ := hdx
  obtain ⟨v, hv⟩ := hdy
  have ex : x.1 ^ x.2 = (x.1 ^ u) ^ d := by rw [hu, ← pow_mul, mul_comm]
  have ey : y.1 ^ y.2 = (y.1 ^ v) ^ d := by rw [hv, ← pow_mul, mul_comm]
  have hEq : x.1 ^ x.2 = y.1 ^ y.2 := by
    rcases lt_trichotomy (x.1 ^ u) (y.1 ^ v) with h | h | h
    · exact (pow_gap_bound hd hgap (ex ▸ hxl) (ey ▸ hyu) h).elim
    · rw [ex, ey, h]
    · exact (pow_gap_bound hd hgap (ey ▸ hyl) (ex ▸ hxu) h).elim
  have hx0 : x.2 ≠ 0 := by omega
  have hy0 : y.2 ≠ 0 := by omega
  -- unique factorisation: q^a = r^b with q, r prime forces q = r and a = b
  have hqr : x.1 = y.1 := by
    have : x.1 ∣ y.1 ^ y.2 := hEq ▸ dvd_pow_self _ hx0
    exact (Nat.prime_dvd_prime_iff_eq hqp hrp).mp (hqp.dvd_of_dvd_pow this)
  have hab : x.2 = y.2 := by
    rw [hqr] at hEq; exact Nat.pow_right_injective hrp.two_le hEq
  exact Prod.ext hqr hab

/-- **Part 1 (exponents).** Different prime powers in the gap have different exponents. -/
theorem exponents_distinct {p p' : ℕ} (hgap : (p' - p) ^ 2 < 4 * p)
    {x y : ℕ × ℕ} (hx : InGap p p' x) (hy : InGap p p' y) (hxy : x ≠ y) : x.2 ≠ y.2 := by
  intro h
  exact hxy (eq_of_common_exponent hgap hx hy hx.2.1 dvd_rfl (h ▸ dvd_rfl))

/-- **Part 1 (coprimality).** Different prime powers in the gap have coprime exponents. -/
theorem exponents_coprime {p p' : ℕ} (hgap : (p' - p) ^ 2 < 4 * p)
    {x y : ℕ × ℕ} (hx : InGap p p' x) (hy : InGap p p' y) (hxy : x ≠ y) :
    Nat.Coprime x.2 y.2 := by
  by_contra hc
  have hg : 2 ≤ Nat.gcd x.2 y.2 := by
    have : Nat.gcd x.2 y.2 ≠ 0 := Nat.gcd_ne_zero_left (by have := hx.2.1; omega)
    unfold Nat.Coprime at hc; omega
  exact hxy (eq_of_common_exponent hgap hx hy hg (Nat.gcd_dvd_left _ _) (Nat.gcd_dvd_right _ _))

/-- The numeric core: if `p ≥ 11` and `g² < 4p` then `(p + g)^5 ≤ p^6`
(equivalently `log p / log(p + g) ≥ 5/6`). -/
theorem five_sixths {p g : ℕ} (hp : 11 ≤ p) (hg : g ^ 2 < 4 * p) : (p + g) ^ 5 ≤ p ^ 6 := by
  rcases lt_or_ge p 100 with hsmall | hlarge
  · -- finite check, done by the kernel
    have hg20 : g < 20 := by nlinarith
    have key : ∀ p < 100, ∀ g < 20, 11 ≤ p → g ^ 2 < 4 * p → (p + g) ^ 5 ≤ p ^ 6 := by
      decide +kernel
    exact key p hsmall g hg20 hp hg
  · -- for p ≥ 100: 5g < p, so (p+g)^5 ≤ (6p/5)^5 and 6^5 ≤ 5^5 p
    have h5 : 5 * g < p := by nlinarith
    have h1 : (5 * (p + g)) ^ 5 ≤ (6 * p) ^ 5 := Nat.pow_le_pow_left (by omega) 5
    have h2 : (6 * p) ^ 5 ≤ 5 ^ 5 * p ^ 6 := by
      rw [mul_pow, show p ^ 6 = p ^ 5 * p by ring]
      have : 6 ^ 5 * p ^ 5 ≤ 5 ^ 5 * (p ^ 5 * 100) := by nlinarith [Nat.zero_le (p ^ 5)]
      nlinarith [Nat.zero_le (p ^ 5)]
    rw [mul_pow] at h1
    have : 5 ^ 5 * (p + g) ^ 5 ≤ 5 ^ 5 * p ^ 6 := le_trans h1 h2
    exact Nat.le_of_mul_le_mul_left this (by norm_num)

/-- **Part 3 (headline).** Let `p ≥ 11`, `p < p'` with `(p' - p)² < 4p`, and let
`T` be any finite set of prime powers lying strictly inside `(p, p')`. If the
product of their bases is at least `p` (a failure of Erdős #458 at `p` when `T`
is the set of all such prime powers), then `T` has at least three elements. -/
theorem three_le_card {p p' : ℕ} (hp : 11 ≤ p) (hpp' : p < p')
    (hgap : (p' - p) ^ 2 < 4 * p) (T : Finset (ℕ × ℕ)) (hT : ∀ x ∈ T, InGap p p' x)
    (hJ : p ≤ ∏ x ∈ T, x.1) : 3 ≤ T.card := by
  by_contra hlt
  push_neg at hlt
  have hg_lt : p' - p < p := by nlinarith
  -- every base satisfies q^2 < p'
  have hbase : ∀ x ∈ T, x.1 ^ 2 < p' := fun x hx =>
    lt_of_le_of_lt (Nat.pow_le_pow_right (hT x hx).1.pos (hT x hx).2.1) (hT x hx).2.2.2
  interval_cases hc : T.card
  · rw [Finset.card_eq_zero] at hc; subst hc; simp at hJ; omega
  · obtain ⟨x, rfl⟩ := Finset.card_eq_one.mp hc
    simp only [Finset.prod_singleton] at hJ
    -- q ≥ p would give q^2 ≥ p^2 > 2p > p'
    have h1 := hbase x (by simp)
    have h2 : p * p ≤ x.1 ^ 2 := by rw [sq]; exact Nat.mul_le_mul hJ hJ
    have h3 : p' < 2 * p := by omega
    nlinarith
  · obtain ⟨x, y, hxy, rfl⟩ := Finset.card_eq_two.mp hc
    rw [Finset.prod_pair hxy] at hJ
    have hx := hT x (by simp); have hy := hT y (by simp)
    have hne := exponents_distinct hgap hx hy hxy
    -- one exponent is 2 or more, the other 3 or more: (q r)^6 < p'^5
    have hJ6 : (x.1 * y.1) ^ 6 < p' ^ 5 := by
      have key : ∀ u v : ℕ × ℕ, InGap p p' u → InGap p p' v → 3 ≤ v.2 →
          (u.1 * v.1) ^ 6 < p' ^ 5 := by
        intro u v hu hv hv3
        have hu2 : u.1 ^ 2 < p' :=
          lt_of_le_of_lt (Nat.pow_le_pow_right hu.1.pos hu.2.1) hu.2.2.2
        have hv3' : v.1 ^ 3 < p' :=
          lt_of_le_of_lt (Nat.pow_le_pow_right hv.1.pos hv3) hv.2.2.2
        have e1 : u.1 ^ 6 < p' ^ 3 := by
          rw [show u.1 ^ 6 = (u.1 ^ 2) ^ 3 by ring]; exact Nat.pow_lt_pow_left hu2 (by norm_num)
        have e2 : v.1 ^ 6 < p' ^ 2 := by
          rw [show v.1 ^ 6 = (v.1 ^ 3) ^ 2 by ring]; exact Nat.pow_lt_pow_left hv3' (by norm_num)
        rw [mul_pow, show p' ^ 5 = p' ^ 3 * p' ^ 2 by ring]
        exact Nat.mul_lt_mul'' e1 e2
      rcases lt_or_gt_of_ne hne with h | h
      · exact key x y hx hy (by have := hx.2.1; omega)
      · rw [mul_comm]; exact key y x hy hx (by have := hy.2.1; omega)
    have h56 : p' ^ 5 ≤ p ^ 6 := by
      have := five_sixths (g := p' - p) hp hgap
      rwa [Nat.add_sub_cancel' hpp'.le] at this
    have : p ^ 6 ≤ (x.1 * y.1) ^ 6 := Nat.pow_le_pow_left hJ 6
    omega

end NPrime.Erdos458

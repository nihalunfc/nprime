/-
# Kaprekar: the orbit count φ(d)/(2λ(d)) for composite moduli

Paper: docs/paper/kaprekar/main.tex, Theorem "two" (general `B + 1`).
Study: docs/research/KAPREKAR.md (row K1).

`Kaprekar.lean` shows that one step of the two-digit routine acts on the digit
difference `j` as `T(j) = |m − 2j|` with `m = B + 1`, and that `T^k(j) ≡ ± 2^k j (mod m)`.
On the states of exact gcd `m/d` with `m` this is doubling on `(ℤ/d)^× / {±1}`.
This file proves the group-theoretic part of the count for every odd `d > 2`,
prime or not:

* `mem_pmOne`: the subgroup `{±1}` of `(ℤ/d)^×` is exactly `{1, −1}`;
* `card_quotient`: `(ℤ/d)^× / {±1}` has `φ(d)/2` elements (`2 · |Q| = φ(d)`);
* `two_pow_eq_one_iff`: in the quotient, `2^k = 1` iff `2^k ≡ ±1 (mod d)`;
* `lam_spec`: the order of `2` in the quotient is `λ(d)`, the least `k ≥ 1` with
  `2^k ≡ ±1 (mod d)`;
* `minimalPeriod_double`: every orbit of doubling on the quotient has exactly `λ(d)`
  elements;
* `orbit_count`: the orbits are the cosets of `⟨2⟩`, and
  `(number of orbits) · λ(d) · 2 = φ(d)`, i.e. there are `φ(d)/(2λ(d))` cycles.

Not formalised: the bijection between two-digit states of gcd `m/d` and the
quotient (it is the reduction `j ↦ (j·d/m) mod d`, checked numerically for every base
to 10⁴), the `e + 2` step bound, and the GRH density `3A/2` (Hooley's conditional
theorem).
-/
import Mathlib.GroupTheory.OrderOfElement
import Mathlib.GroupTheory.QuotientGroup.Basic
import Mathlib.GroupTheory.Coset.Card
import Mathlib.Data.ZMod.Units
import Mathlib.FieldTheory.Finite.Basic
import Mathlib.Tactic

namespace NPrime.KaprekarComposite

open Subgroup

variable (d : ℕ)

/-- The subgroup `{±1}` of `(ℤ/d)^×`. -/
def pmOne : Subgroup (ZMod d)ˣ := Subgroup.zpowers (-1)

theorem mem_pmOne (g : (ZMod d)ˣ) : g ∈ pmOne d ↔ g = 1 ∨ g = -1 := by
  unfold pmOne
  rw [Subgroup.mem_zpowers_iff]
  constructor
  · rintro ⟨k, rfl⟩
    rcases Int.even_or_odd k with ⟨r, hr⟩ | ⟨r, hr⟩
    · left; rw [hr, ← two_mul, zpow_mul]; simp
    · right; rw [hr, zpow_add, zpow_mul]; simp
  · rintro (rfl | rfl)
    · exact ⟨0, by simp⟩
    · exact ⟨1, by simp⟩

/-- In `ℤ/d` with `d > 2`, `−1 ≠ 1`. -/
theorem neg_one_ne_one {d : ℕ} (hd : 2 < d) : (-1 : (ZMod d)ˣ) ≠ 1 := by
  intro h
  have h' : ((-1 : (ZMod d)ˣ) : ZMod d) = ((1 : (ZMod d)ˣ) : ZMod d) := by rw [h]
  simp only [Units.val_neg, Units.val_one] at h'
  have h2 : ((2 : ℕ) : ZMod d) = 0 := by
    have : (2 : ZMod d) = 1 - (-1) := by ring
    rw [Nat.cast_ofNat, this, ← h']; ring
  rw [ZMod.natCast_zmod_eq_zero_iff_dvd] at h2
  have := Nat.le_of_dvd (by norm_num) h2
  omega

theorem card_pmOne {d : ℕ} (hd : 2 < d) : Nat.card (pmOne d) = 2 := by
  unfold pmOne
  rw [Nat.card_zpowers]
  apply orderOf_eq_prime
  · simp
  · exact neg_one_ne_one hd

/-- The quotient `Q = (ℤ/d)^× / {±1}`. -/
abbrev Q := (ZMod d)ˣ ⧸ pmOne d

/-- `2 · |Q| = φ(d)`. -/
theorem card_quotient {d : ℕ} (hd : 2 < d) : 2 * Nat.card (Q d) = d.totient := by
  haveI : NeZero d := ⟨by omega⟩
  have h := (pmOne d).card_mul_index
  rw [card_pmOne hd, Subgroup.index, Nat.card_eq_fintype_card (α := (ZMod d)ˣ),
    ZMod.card_units_eq_totient] at h
  exact h

variable {d}

/-- `2` as a unit of `ℤ/d` for odd `d`. -/
def two (hodd : Odd d) : (ZMod d)ˣ :=
  ZMod.unitOfCoprime 2 (Nat.Coprime.symm ((Nat.coprime_two_right_iff_odd).mpr hodd) |>.symm)

theorem two_val (hodd : Odd d) : ((two hodd : (ZMod d)ˣ) : ZMod d) = 2 := by
  simp [two]

/-- The image of `2` in `Q`. -/
def u (hodd : Odd d) : Q d := QuotientGroup.mk (two hodd)

/-- `±` criterion: `2^k = 1` in `Q` iff `2^k ≡ ±1 (mod d)`. -/
theorem two_pow_eq_one_iff (hodd : Odd d) (k : ℕ) :
    u hodd ^ k = 1 ↔ ((2 : ZMod d) ^ k = 1 ∨ (2 : ZMod d) ^ k = -1) := by
  unfold u
  rw [← QuotientGroup.mk_pow, QuotientGroup.eq_one_iff, mem_pmOne]
  constructor
  · rintro (h | h)
    · left
      have := congrArg (fun x : (ZMod d)ˣ => (x : ZMod d)) h
      simpa [two_val] using this
    · right
      have := congrArg (fun x : (ZMod d)ˣ => (x : ZMod d)) h
      simpa [two_val] using this
  · rintro (h | h)
    · left; ext; simp [two_val, h]
    · right; ext; simp [two_val, h]

/-- `±1`-power predicate in `ℤ/d`. -/
def PM (k : ℕ) : Prop := (2 : ZMod d) ^ k = 1 ∨ (2 : ZMod d) ^ k = -1

/-- **λ(d).** The order of `2` in `Q` is the least `k ≥ 1` with `2^k ≡ ±1 (mod d)`. -/
theorem lam_spec (hd : 2 < d) (hodd : Odd d) :
    0 < orderOf (u hodd) ∧ PM (d := d) (orderOf (u hodd)) ∧
    ∀ k, 0 < k → k < orderOf (u hodd) → ¬ PM (d := d) k := by
  haveI : NeZero d := ⟨by omega⟩
  refine ⟨orderOf_pos _, (two_pow_eq_one_iff hodd _).mp (pow_orderOf_eq_one _), ?_⟩
  intro k hk hlt hpm
  exact pow_ne_one_of_lt_orderOf hk.ne' hlt ((two_pow_eq_one_iff hodd k).mpr hpm)

/-- **Every cycle has length λ(d).** Doubling on `Q` returns to a point after exactly
`orderOf (u)` steps, whatever the point. -/
theorem minimalPeriod_double (hd : 2 < d) (hodd : Odd d) (q : Q d) :
    Function.minimalPeriod (fun x => u hodd * x) q = orderOf (u hodd) := by
  rw [orderOf]
  apply (Function.minimalPeriod_eq_minimalPeriod_iff).mpr
  intro n
  simp only [Function.IsPeriodicPt, Function.IsFixedPt, mul_left_iterate, mul_one]
  constructor
  · intro h; simpa using h
  · intro h; rw [h, one_mul]

/-- **The orbit count.** The cycles of doubling on `Q` are the cosets of `⟨2⟩`, each of
`λ(d)` elements, so `(number of cycles) · λ(d) · 2 = φ(d)`: there are `φ(d)/(2λ(d))`
cycles. -/
theorem orbit_count (hd : 2 < d) (hodd : Odd d) :
    (Subgroup.zpowers (u hodd)).index * orderOf (u hodd) * 2 = d.totient := by
  have h := (Subgroup.zpowers (u hodd)).card_mul_index
  rw [Nat.card_zpowers] at h
  rw [← card_quotient hd, ← h]
  ring

end NPrime.KaprekarComposite

/-
# Kaprekar: the two-digit routine and the primitive-root criterion

Paper: docs/paper/kaprekar/main.tex, Theorem "two" and Corollary "artin".
Study: docs/research/KAPREKAR.md (row K1).

Formalised:
* `kaprekar_step`: for digits `x > y` in base `B`, `(xB + y) − (yB + x) = j(B − 1)`
  with `j = x − y`, and `j(B − 1) = (j − 1)·B + (B − j)` with both digits in range,
  so the next digit difference is `|B + 1 − 2j|`: the routine acts on `j` by
  `T(j) = |m − 2j|`, `m = B + 1`.
* `step_mod`: `T(j) ≡ ± 2j (mod m)`, and iterating, `T^k(j) ≡ ± 2^k j (mod m)`.
* `pm_one_iff`: in `ℤ/p` (`p` prime), `2^k = ±1` iff `ord(2) ∣ 2k`; so `λ(p)`, the least
  `k ≥ 1` with `2^k ≡ ±1`, is `ord(2)` or `ord(2)/2`.
* `single_cycle_iff`: for an odd prime `p`, `λ(p) = (p − 1)/2` iff `2` or `−2` is a
  primitive root mod `p`. With Theorem "two" (one cycle of length `λ(p)` per
  `(p−1)/(2λ(p))`), this is the corollary: base `p − 1` has a single nonzero
  two-digit cycle iff `2` or `−2` is a primitive root mod `p`.

* `Tp_minimalPeriod`: for `B + 1 = p` prime, every odd state has cycle length exactly
  `λ(p)`, so the `(p−1)/2` odd states form `(p−1)/(2λ(p))` cycles.

Not formalised: the orbit count `φ(d)/(2λ(d))` for composite `B + 1` (every divisor `d`
of the odd part) (the conjugacy to doubling on `(ℤ/d)^×/{±1}`), the `e + 2` step bound, and
the GRH density `3A/2` (which rests on Hooley's conditional theorem).
-/
import Mathlib.GroupTheory.OrderOfElement
import Mathlib.FieldTheory.Finite.Basic
import Mathlib.Tactic

namespace NPrime.Kaprekar

/-- **One step of the two-digit routine.** For digits `B > x > y ≥ 0`, the
difference of the two arrangements is `j (B − 1)`, `j = x − y`, and its digits are
`j − 1` and `B − j`; their difference is `|B + 1 − 2j|`. -/
theorem kaprekar_step {B x y : ℕ} (hxB : x < B) (hyx : y < x) :
    (x * B + y) - (y * B + x) = (x - y) * (B - 1) ∧
    (x - y) * (B - 1) = ((x - y) - 1) * B + (B - (x - y)) ∧
    (x - y) - 1 < B ∧ B - (x - y) < B ∧
    Int.natAbs (((B - (x - y) : ℕ) : ℤ) - (((x - y) - 1 : ℕ) : ℤ))
      = Int.natAbs ((B + 1 : ℤ) - 2 * (x - y : ℕ)) := by
  obtain ⟨j, rfl⟩ : ∃ j, x = y + j := ⟨x - y, by omega⟩
  obtain ⟨c, rfl⟩ : ∃ c, B = y + j + 1 + c := ⟨B - (y + j) - 1, by omega⟩
  have hj : 1 ≤ j := by omega
  simp only [show y + j - y = j by omega]
  refine ⟨?_, ?_, by omega, by omega, ?_⟩
  · rw [Nat.sub_eq_of_eq_add]; rw [show y + j + 1 + c - 1 = y + j + c by omega]; ring
  · rw [show y + j + 1 + c - 1 = y + j + c by omega,
      show y + j + 1 + c - j = y + 1 + c by omega]
    obtain ⟨i, rfl⟩ : ∃ i, j = i + 1 := ⟨j - 1, by omega⟩
    rw [show i + 1 - 1 = i by omega]; ring
  · congr 1
    rw [Nat.cast_sub (by omega), Nat.cast_sub hj]; push_cast; ring

/-- The step `T(j) = |m − 2j|` is `± 2j` modulo `m`. -/
theorem step_mod (m j : ℕ) :
    ((Int.natAbs ((m : ℤ) - 2 * j) : ℕ) : ZMod m) = 2 * j ∨
    ((Int.natAbs ((m : ℤ) - 2 * j) : ℕ) : ZMod m) = -(2 * j) := by
  have e : ((Int.natAbs ((m : ℤ) - 2 * j) : ℕ) : ZMod m) = ((|(m : ℤ) - 2 * j| : ℤ) : ZMod m) := by
    rw [← Int.cast_natCast, Int.natCast_natAbs]
  rw [e]
  rcases abs_choice ((m : ℤ) - 2 * j) with h | h <;> rw [h] <;> push_cast <;>
    rw [ZMod.natCast_self]
  · right; ring
  · left; ring

/-- Iterating: `T^k(j) ≡ ± 2^k j (mod m)`. -/
theorem iterate_mod (m : ℕ) (j k : ℕ) :
    let T : ℕ → ℕ := fun j => Int.natAbs ((m : ℤ) - 2 * j)
    ((T^[k] j : ℕ) : ZMod m) = 2 ^ k * j ∨ ((T^[k] j : ℕ) : ZMod m) = -(2 ^ k * j) := by
  intro T
  induction k with
  | zero => left; simp
  | succ k ih =>
    rw [Function.iterate_succ_apply']
    rcases step_mod m (T^[k] j) with h | h <;> rcases ih with h' | h'
    · left; rw [h, h', pow_succ]; ring
    · right; rw [h, h', pow_succ]; ring
    · right; rw [h, h', pow_succ]; ring
    · left; rw [h, h', pow_succ]; ring

variable {p : ℕ} [hp : Fact p.Prime]

/-- `g^k = ±1`. -/
def PM (g : ZMod p) (k : ℕ) : Prop := g ^ k = 1 ∨ g ^ k = -1

/-- `g^k = ±1` iff `ord(g) ∣ 2k` (because `y² = 1` iff `y = ±1` in a field). -/
theorem pm_iff (g : ZMod p) (k : ℕ) : PM g k ↔ orderOf g ∣ 2 * k := by
  rw [PM, orderOf_dvd_iff_pow_eq_one, mul_comm, pow_mul, sq, mul_self_eq_one_iff]

/-- `(−g)^k = ±1` iff `g^k = ±1`. -/
theorem pm_neg (g : ZMod p) (k : ℕ) : PM (-g) k ↔ PM g k := by
  unfold PM
  rw [neg_pow]
  rcases neg_one_pow_eq_or (ZMod p) k with h | h <;> rw [h]
  · simp
  · constructor <;> rintro (h1 | h1)
    · right; linear_combination -h1
    · left; linear_combination -h1
    · right; linear_combination -h1
    · left; linear_combination -h1

/-- `l = λ(g)`: the least `l ≥ 1` with `g^l = ±1`. For `g = 2` this is the cycle
length of the two-digit routine in base `p − 1`. -/
def IsLam (g : ZMod p) (l : ℕ) : Prop :=
  0 < l ∧ PM g l ∧ ∀ k, 0 < k → k < l → ¬ PM g k

theorem isLam_neg (g : ZMod p) (l : ℕ) : IsLam (-g) l ↔ IsLam g l := by
  unfold IsLam; simp only [pm_neg]

theorem isLam_of_orderOf {g : ZMod p} {h : ℕ} (hh : 0 < h) (ho : orderOf g = 2 * h) :
    IsLam g h := by
  refine ⟨hh, (pm_iff g h).mpr (ho ▸ dvd_rfl), fun k hk hkh hpm => ?_⟩
  rw [pm_iff, ho] at hpm
  have := Nat.le_of_dvd hk (Nat.dvd_of_mul_dvd_mul_left two_pos hpm)
  omega

/-- **Primitive-root criterion.** For an odd prime `p` with `p − 1 = 2h`,
`λ(2) = h` (a single nonzero two-digit cycle in base `p − 1`) iff `2` or `−2`
is a primitive root mod `p`. -/
theorem single_cycle_iff (hp2 : p ≠ 2) {h : ℕ} (hh : p - 1 = 2 * h) :
    IsLam (2 : ZMod p) h ↔ orderOf (2 : ZMod p) = p - 1 ∨ orderOf (-2 : ZMod p) = p - 1 := by
  have hp3 : 3 ≤ p := by have := hp.out.two_le; omega
  have hh0 : 0 < h := by omega
  have h2 : (2 : ZMod p) ≠ 0 := by
    intro h0
    have : ((2 : ℕ) : ZMod p) = 0 := by exact_mod_cast h0
    rw [ZMod.natCast_eq_zero_iff] at this
    have := Nat.le_of_dvd (by norm_num) this; omega
  rw [hh]
  constructor
  · rintro ⟨-, hpm, hmin⟩
    set o := orderOf (2 : ZMod p) with ho
    have hodvd : o ∣ 2 * h := hh ▸ ZMod.orderOf_dvd_card_sub_one h2
    have hopos : 0 < o := Nat.pos_of_dvd_of_pos hodvd (by omega)
    -- o ≥ h, otherwise k = o contradicts minimality
    have hoh : h ≤ o := by
      by_contra hc; push_neg at hc
      exact hmin o hopos hc ((pm_iff _ _).mpr (dvd_mul_left o 2))
    obtain ⟨c, hc⟩ := hodvd
    have hc12 : c = 1 ∨ c = 2 := by
      have : c ≤ 2 := by
        by_contra hc'; push_neg at hc'; nlinarith
      have : c ≠ 0 := by rintro rfl; omega
      omega
    rcases hc12 with rfl | rfl
    · left; omega
    · right
      have hoh' : o = h := by omega
      -- h is odd: otherwise k = h/2 contradicts minimality
      have hodd : ¬ 2 ∣ h := by
        rintro ⟨r, hr⟩
        exact hmin r (by omega) (by omega) ((pm_iff _ _).mpr (by rw [← ho, hoh', hr]))
      have hneg1 : orderOf (-1 : ZMod p) = 2 := by
        rw [orderOf_neg_one, ZMod.ringChar_zmod_n, if_neg hp2]
      have hcop : Nat.Coprime (orderOf (-1 : ZMod p)) (orderOf (2 : ZMod p)) := by
        rw [hneg1, ← ho, hoh']
        exact (Nat.Prime.coprime_iff_not_dvd Nat.prime_two).mpr hodd
      rw [show (-2 : ZMod p) = -1 * 2 by ring,
        (Commute.all _ _).orderOf_mul_eq_mul_orderOf_of_coprime hcop, hneg1, ← ho, hoh']
  · rintro (ho | ho)
    · exact isLam_of_orderOf hh0 ho
    · exact (isLam_neg 2 h).mp (isLam_of_orderOf hh0 ho)


/-! ### Cycle length of every state for a prime `B + 1 = p`

The digit difference `j` of a two-digit state lives in `[1, p − 2]`; after one step
it is odd. On the odd states the routine is `T(j) = |p − 2j|`. -/

/-- The routine on digit differences, written without absolute values. -/
def Tp (p j : ℕ) : ℕ := if 2 * j ≤ p then p - 2 * j else 2 * j - p

/-- `T` maps odd states in `[1, p − 2]` to odd states in `[1, p − 2]`. -/
theorem Tp_mapsTo {p j : ℕ} (hp : p % 2 = 1) (hj : j % 2 = 1) (h1 : 1 ≤ j) (h2 : j + 2 ≤ p) :
    Tp p j % 2 = 1 ∧ 1 ≤ Tp p j ∧ Tp p j + 2 ≤ p := by
  unfold Tp; split_ifs <;> omega

theorem Tp_iterate_mapsTo {p j : ℕ} (hp : p % 2 = 1) (hj : j % 2 = 1) (h1 : 1 ≤ j)
    (h2 : j + 2 ≤ p) (k : ℕ) :
    (Tp p)^[k] j % 2 = 1 ∧ 1 ≤ (Tp p)^[k] j ∧ (Tp p)^[k] j + 2 ≤ p := by
  induction k with
  | zero => exact ⟨hj, h1, h2⟩
  | succ k ih =>
    rw [Function.iterate_succ_apply']; exact Tp_mapsTo hp ih.1 ih.2.1 ih.2.2

theorem Tp_iterate_mod (p j k : ℕ) :
    (((Tp p)^[k] j : ℕ) : ZMod p) = 2 ^ k * j ∨ (((Tp p)^[k] j : ℕ) : ZMod p) = -(2 ^ k * j) := by
  have step : ∀ i : ℕ, ((Tp p i : ℕ) : ZMod p) = 2 * i ∨ ((Tp p i : ℕ) : ZMod p) = -(2 * i) := by
    intro i; unfold Tp; split_ifs with h
    · right; rw [Nat.cast_sub h]; push_cast; rw [ZMod.natCast_self]; ring
    · left; rw [Nat.cast_sub (by omega)]; push_cast; rw [ZMod.natCast_self]; ring
  induction k with
  | zero => left; simp
  | succ k ih =>
    rw [Function.iterate_succ_apply']
    rcases step ((Tp p)^[k] j) with h | h <;> rcases ih with h' | h'
    · left; rw [h, h', pow_succ]; ring
    · right; rw [h, h', pow_succ]; ring
    · right; rw [h, h', pow_succ]; ring
    · left; rw [h, h', pow_succ]; ring

/-- **A state returns after `k` steps iff `2^k ≡ ±1 (mod p)`.** -/
theorem Tp_periodic_iff (hp2 : p ≠ 2) {j : ℕ} (hj : j % 2 = 1) (h1 : 1 ≤ j) (h2 : j + 2 ≤ p)
    (k : ℕ) : (Tp p)^[k] j = j ↔ PM (2 : ZMod p) k := by
  have hpodd : p % 2 = 1 := by
    rcases hp.out.eq_two_or_odd with h | h
    · exact absurd h hp2
    · exact h
  have hj0 : (j : ZMod p) ≠ 0 := by
    rw [ne_eq, ZMod.natCast_eq_zero_iff]; intro h; have := Nat.le_of_dvd (by omega) h; omega
  have hju : IsUnit (j : ZMod p) := isUnit_iff_ne_zero.mpr hj0
  obtain ⟨hyo, hy1, hy2⟩ := Tp_iterate_mapsTo hpodd hj h1 h2 k
  constructor
  · intro h
    rcases Tp_iterate_mod p j k with h' | h' <;> rw [h] at h'
    · left
      have e : (2 : ZMod p) ^ k * j = 1 * j := by rw [one_mul]; exact h'.symm
      exact hju.mul_right_cancel e
    · right
      have : (2 : ZMod p) ^ k * j = -1 * j := by rw [← neg_eq_iff_eq_neg.mpr h']; ring
      exact hju.mul_right_cancel this
  · intro hpm
    have hcong : (((Tp p)^[k] j : ℕ) : ZMod p) = j ∨ (((Tp p)^[k] j : ℕ) : ZMod p) = -j := by
      rcases Tp_iterate_mod p j k with h' | h' <;> rcases hpm with e | e <;> rw [h', e] <;> simp
    set y := (Tp p)^[k] j
    rcases hcong with h | h
    · rw [ZMod.natCast_eq_natCast_iff'] at h
      rwa [Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by omega)] at h
    · exfalso
      have : ((y + j : ℕ) : ZMod p) = 0 := by push_cast; rw [h]; ring
      rw [ZMod.natCast_eq_zero_iff] at this
      obtain ⟨c, hc⟩ := this
      have hc1 : c = 1 := by
        rcases Nat.lt_or_ge c 2 with hc2 | hc2
        · interval_cases c <;> omega
        · nlinarith
      subst hc1; omega

/-- **Every odd state has cycle length `λ(p)`.** Hence the `(p − 1)/2` odd states
split into `(p − 1)/(2 λ(p))` cycles of length `λ(p)` (the case `d = p` of the paper's
Theorem "two"), and there is a single cycle iff `λ(p) = (p − 1)/2`. -/
theorem Tp_minimalPeriod (hp2 : p ≠ 2) {l : ℕ} (hl : IsLam (2 : ZMod p) l) {j : ℕ}
    (hj : j % 2 = 1) (h1 : 1 ≤ j) (h2 : j + 2 ≤ p) :
    Function.minimalPeriod (Tp p) j = l := by
  obtain ⟨hl0, hlpm, hmin⟩ := hl
  have hper : Function.IsPeriodicPt (Tp p) l j := (Tp_periodic_iff hp2 hj h1 h2 l).mpr hlpm
  have hle := hper.minimalPeriod_le hl0
  have hpos : 0 < Function.minimalPeriod (Tp p) j :=
    Function.minimalPeriod_pos_of_mem_periodicPts ⟨l, hl0, hper⟩
  have hmp := (Tp_periodic_iff hp2 hj h1 h2 _).mp
    (Function.isPeriodicPt_minimalPeriod (Tp p) j)
  by_contra hne
  exact hmin _ hpos (lt_of_le_of_ne hle hne) hmp

end NPrime.Kaprekar

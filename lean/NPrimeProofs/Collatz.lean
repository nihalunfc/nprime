/-
# Collatz family: cycles exist only below `2^(L/a)`

Paper: docs/paper/collatz/main.tex, Theorem "cycle" and Corollary "two".
Study: docs/research/COLLATZ.md (rows F2, R0, R2).

The family `T_θ(n) = n/2` for even `n` and `T_θ(n) = ⌈θ n⌉` for odd `n` (θ > 1)
contains the shortcut Collatz map at `θ = 3/2`.

**Theorem.** Suppose `θ y ∉ ℤ` for every odd `y` (true for irrational `θ` and for
`θ = p/2^k`, `p` odd, `k ≥ 1`: see `noninteger_of_irrational`,
`noninteger_of_dyadic`). If `T_θ` has a cycle with `a ≥ 1` odd elements and
`L` even elements, then `θ^a < 2^L`, and every positive lower bound `m` on its odd
elements (in particular its smallest odd element) satisfies
`m · (2^(L/a) − θ) < 1`, i.e. `m < 1 / (2^(L/a) − θ)`, with `2^(L/a) − θ > 0`.

Consequence (`no_cycle_above`): for `θ ≥ 2^(L/a)` there is no cycle of type `(a, L)`
— the "no loop just above `2^(L/a)`" statement.

**Corollary (2-cycles).** For `1 < θ < 2` and odd `n ≥ 1`, `n → 2n → n` is a cycle iff
`n (2 − θ) < 1`.
-/
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.NumberTheory.Real.Irrational
import Mathlib.Tactic

namespace NPrime.Collatz

open Finset

/-- The map `T_θ`. -/
noncomputable def T (θ : ℝ) (n : ℕ) : ℕ := if n % 2 = 0 then n / 2 else ⌈θ * n⌉₊

theorem T_pos {θ : ℝ} (hθ : 0 < θ) {n : ℕ} (hn : 0 < n) : 0 < T θ n := by
  unfold T
  split_ifs with h
  · omega
  · exact Nat.ceil_pos.mpr (by positivity)

/-- Telescoping product of ratios of a nowhere-zero sequence. -/
theorem prod_ratio (f : ℕ → ℝ) (hf : ∀ i, f i ≠ 0) (k : ℕ) :
    ∏ i ∈ range k, f (i + 1) / f i = f k / f 0 := by
  induction k with
  | zero => simp [hf 0]
  | succ k ih =>
    rw [prod_range_succ, ih]
    field_simp [hf k, hf 0]

/-- `θ y ∉ ℤ` for odd `y` when `θ` is irrational. -/
theorem noninteger_of_irrational {θ : ℝ} (h : Irrational θ) :
    ∀ y : ℕ, y % 2 = 1 → ∀ z : ℤ, θ * y ≠ z := by
  intro y hy z
  exact (h.mul_natCast (by omega)).ne_int z

/-- `θ y ∉ ℤ` for odd `y` when `θ = p / 2^k` with `p` odd and `k ≥ 1`
(this covers `θ = 3/2`, the Collatz map, and all the exact rationals used in the runs). -/
theorem noninteger_of_dyadic {p : ℤ} {k : ℕ} (hp : Odd p) (hk : 1 ≤ k) :
    ∀ y : ℕ, y % 2 = 1 → ∀ z : ℤ, (p / 2 ^ k : ℝ) * y ≠ z := by
  intro y hy z hz
  have h2 : (2 : ℝ) ^ k ≠ 0 := by positivity
  have : (p * y : ℝ) = z * 2 ^ k := by
    field_simp at hz; linarith
  have hZ : p * (y : ℤ) = z * 2 ^ k := by exact_mod_cast this
  have hodd : Odd (p * (y : ℤ)) := Int.odd_mul.mpr ⟨hp, by
    rw [Int.odd_iff]; exact_mod_cast (by omega : (y : ℤ) % 2 = 1)⟩
  rw [hZ] at hodd
  obtain ⟨j, rfl⟩ : ∃ j, k = j + 1 := ⟨k - 1, by omega⟩
  rw [pow_succ, ← mul_assoc] at hodd
  exact (Int.not_even_iff_odd.mpr hodd) (even_two.mul_left _)

/-- **Cycle theorem.** -/
theorem cycle_bound {θ : ℝ} (hθ1 : 1 < θ)
    (hθ : ∀ y : ℕ, y % 2 = 1 → ∀ z : ℤ, θ * y ≠ z)
    {n k : ℕ} (hn : 0 < n) (hcyc : (T θ)^[k] n = n)
    (ha : 1 ≤ ((range k).filter (fun i => (T θ)^[i] n % 2 = 1)).card)
    {m : ℕ} (hm : 0 < m) (hmin : ∀ i < k, (T θ)^[i] n % 2 = 1 → m ≤ (T θ)^[i] n) :
    let a := ((range k).filter (fun i => (T θ)^[i] n % 2 = 1)).card
    let L := ((range k).filter (fun i => ¬ (T θ)^[i] n % 2 = 1)).card
    θ ^ a < 2 ^ L ∧ 0 < (2 : ℝ) ^ ((L : ℝ) / a) - θ ∧
      (m : ℝ) * ((2 : ℝ) ^ ((L : ℝ) / a) - θ) < 1 := by
  intro a L
  set orb : ℕ → ℕ := fun i => (T θ)^[i] n with horb
  have hθ0 : 0 < θ := by linarith
  have hpos : ∀ i, 0 < orb i := by
    intro i; induction i with
    | zero => simpa [horb] using hn
    | succ i ih =>
      simp only [horb, Function.iterate_succ_apply']; exact T_pos hθ0 ih
  have hstep : ∀ i, orb (i + 1) = T θ (orb i) := fun i => by
    simp only [horb, Function.iterate_succ_apply']
  set f : ℕ → ℝ := fun i => (orb i : ℝ)
  have hf : ∀ i, f i ≠ 0 := fun i => by simp only [f]; exact_mod_cast (hpos i).ne'
  have htot : ∏ i ∈ range k, f (i + 1) / f i = 1 := by
    rw [prod_ratio f hf k]; simp only [f, horb, hcyc]; exact div_self (hf 0)
  rw [← prod_filter_mul_prod_filter_not (range k) (fun i => orb i % 2 = 1)] at htot
  -- even steps contribute exactly 1/2
  have heven : ∏ i ∈ (range k).filter (fun i => ¬ orb i % 2 = 1), f (i + 1) / f i
      = (1 / 2 : ℝ) ^ L := by
    rw [prod_congr rfl (g := fun _ => (1 / 2 : ℝ)), prod_const]
    intro i hi
    simp only [mem_filter] at hi
    have he : orb i % 2 = 0 := by omega
    simp only [f, hstep i, T, he, ite_true]
    obtain ⟨j, hj⟩ : ∃ j, orb i = 2 * j := ⟨orb i / 2, by omega⟩
    rw [hj, Nat.mul_div_cancel_left j (by norm_num)]
    have : (j : ℝ) ≠ 0 := by have := hpos i; rw [hj] at this; exact_mod_cast (by omega : j ≠ 0)
    push_cast; field_simp
  -- odd steps: θ < ratio < θ + 1/m
  have hodd_bounds : ∀ i ∈ (range k).filter (fun i => orb i % 2 = 1),
      θ < f (i + 1) / f i ∧ f (i + 1) / f i < θ + 1 / m := by
    intro i hi
    simp only [mem_filter, mem_range] at hi
    have hy : 0 < (orb i : ℝ) := by exact_mod_cast hpos i
    have hT : (orb (i + 1) : ℝ) = (⌈θ * orb i⌉₊ : ℕ) := by
      rw [hstep i]; simp only [T, hi.2]; norm_num
    have hlt : θ * orb i < ⌈θ * orb i⌉₊ := by
      rcases (Nat.le_ceil (θ * orb i)).lt_or_eq with h | h
      · exact h
      · exact absurd h (by exact_mod_cast hθ (orb i) hi.2 (⌈θ * orb i⌉₊ : ℕ))
    have hup : (⌈θ * orb i⌉₊ : ℝ) < θ * orb i + 1 := Nat.ceil_lt_add_one (by positivity)
    have hmy : (m : ℝ) ≤ orb i := by exact_mod_cast hmin i hi.1 hi.2
    have hm0 : (0 : ℝ) < m := by exact_mod_cast hm
    simp only [f]
    rw [hT]
    constructor
    · rw [lt_div_iff₀ hy]; exact hlt
    · rw [div_lt_iff₀ hy]
      have : (1 / m : ℝ) * orb i ≥ 1 := by
        rw [div_mul_eq_mul_div, one_mul, ge_iff_le, le_div_iff₀ hm0, one_mul]; exact hmy
      nlinarith
  set P := ∏ i ∈ (range k).filter (fun i => orb i % 2 = 1), f (i + 1) / f i with hP
  have hne : ((range k).filter (fun i => orb i % 2 = 1)).Nonempty := by
    rw [← card_pos]; exact ha
  have hlow : θ ^ a < P := by
    have := prod_lt_prod_of_nonempty₀ (fun i _ => hθ0) (fun i hi => (hodd_bounds i hi).1) hne
    rw [prod_const] at this; exact this
  have hhigh : P < (θ + 1 / m) ^ a := by
    have := prod_lt_prod_of_nonempty₀ (fun i hi => lt_trans hθ0 (hodd_bounds i hi).1)
      (fun i hi => (hodd_bounds i hi).2) hne
    rw [prod_const] at this; exact this
  rw [heven] at htot
  have hP2 : P = 2 ^ L := by
    have e : P * (1 / 2 : ℝ) ^ L * 2 ^ L = P := by rw [mul_assoc, ← mul_pow]; norm_num
    rw [htot, one_mul] at e; exact e.symm
  have ha0 : (a : ℝ) ≠ 0 := by exact_mod_cast (by omega : a ≠ 0)
  have han : a ≠ 0 := by omega
  have hroot : (2 : ℝ) ^ ((L : ℝ) / a) = ((2 : ℝ) ^ L) ^ ((a : ℝ)⁻¹) := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul (by norm_num), div_eq_mul_inv]
  have hm0 : (0 : ℝ) < m := by exact_mod_cast hm
  have hlow2 : θ ^ a < (2 : ℝ) ^ L := by rw [← hP2]; exact hlow
  have hhigh2 : (2 : ℝ) ^ L < (θ + 1 / m) ^ a := by rw [← hP2]; exact hhigh
  have hainv : (0 : ℝ) < (a : ℝ)⁻¹ := inv_pos.mpr (by positivity)
  refine ⟨hlow2, ?_, ?_⟩
  · rw [hroot]
    have h1 := Real.rpow_lt_rpow (by positivity) hlow2 hainv
    rw [Real.pow_rpow_inv_natCast hθ0.le han] at h1
    linarith
  · rw [hroot]
    have h1 := Real.rpow_lt_rpow (by positivity) hhigh2 hainv
    rw [Real.pow_rpow_inv_natCast (by positivity) han] at h1
    have h2 : (m : ℝ) * (((2 : ℝ) ^ L) ^ ((a : ℝ)⁻¹) - θ) < m * (1 / m) :=
      mul_lt_mul_of_pos_left (by linarith) hm0
    rwa [mul_one_div_cancel hm0.ne'] at h2

/-- **No cycle just above `2^(L/a)`.** If `θ ≥ 2^(L/a)`, then `T_θ` has no cycle
with `a ≥ 1` odd and `L` even elements. -/
theorem no_cycle_above {θ : ℝ} (hθ1 : 1 < θ)
    (hθ : ∀ y : ℕ, y % 2 = 1 → ∀ z : ℤ, θ * y ≠ z)
    {n k : ℕ} (hn : 0 < n) (hcyc : (T θ)^[k] n = n)
    (ha : 1 ≤ ((range k).filter (fun i => (T θ)^[i] n % 2 = 1)).card)
    (habove : (2 : ℝ) ^ ((((range k).filter (fun i => ¬ (T θ)^[i] n % 2 = 1)).card : ℝ) /
        ((range k).filter (fun i => (T θ)^[i] n % 2 = 1)).card) ≤ θ) : False := by
  have := (cycle_bound hθ1 hθ hn hcyc ha (m := 1) one_pos
    (fun i _ hi => by
      have : 0 < (T θ)^[i] n := by
        clear hi; induction i with
        | zero => simpa using hn
        | succ i ih => rw [Function.iterate_succ_apply']; exact T_pos (by linarith) (ih (by omega))
      omega)).2.1
  linarith

/-- **Corollary (2-cycles).** For `1 < θ < 2` and odd `n ≥ 1`: `T_θ(n) = 2n` (so that
`n → 2n → n` is a cycle) iff `n (2 − θ) < 1`. -/
theorem two_cycle_iff {θ : ℝ} (hθ1 : 1 < θ) (hθ2 : θ < 2) {n : ℕ} (hn : 0 < n)
    (hodd : n % 2 = 1) : T θ n = 2 * n ↔ (n : ℝ) * (2 - θ) < 1 := by
  have h2n : T θ (2 * n) = n := by simp [T]
  simp only [T, hodd, show ¬ (1 = 0) by norm_num, ite_false]
  rw [Nat.ceil_eq_iff (by omega)]
  have hcast : ((2 * n - 1 : ℕ) : ℝ) = 2 * n - 1 := by
    rw [Nat.cast_sub (by omega)]; push_cast; ring
  rw [hcast]
  have hle : θ * n ≤ ((2 * n : ℕ) : ℝ) := by
    push_cast; have : (0 : ℝ) < n := by exact_mod_cast hn
    nlinarith
  constructor
  · rintro ⟨h, -⟩; linarith
  · intro h; exact ⟨by linarith, hle⟩

end NPrime.Collatz

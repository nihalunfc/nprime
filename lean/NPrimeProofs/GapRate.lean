/-
# The rate of approach to the prime-gap constant `D`: the checkable pieces

Paper: docs/paper/gap-entropy/main.tex (v1.1), Section "rate", Theorem `rate`.

The asymptotic expansion itself rests on a Mellin (Selberg–Delange) argument that Mathlib
cannot state yet. The elementary steps it uses are checked here:

* `div_mass`: under the geometric law `w(m) = (1-r) r^(m-1)` on `m ≥ 1`, the mass of the
  multiples of `d` is `(1-r) r^(d-1) / (1 - r^d)`, and it is at most `1/d` (`div_mass_le`).
* `local_one`, `local_ab`, `local_mean`: the local identities `a_p (1 - 1/p) = 1`,
  `b_p (1 + 1/(p-2)) = a_p`, `a_p/p + (1-1/p) b_p = 1`; the first one makes every odd prime's
  factor of `G_λ(0)` equal to `1`, which is why the constant term of `R(z) - ln(1/z)` is `-ln 2`.
* `r1_term_nonneg`: every prime's term `u + (1-u) ln(1-u)` in the constant `R₁` is `≥ 0`.
* `second_order`: the reduction `Δ₁ = Y/Z - ln Z = D + y - (1+D) z + O(z² + |y z|)` with an
  explicit constant, for `Z = 1 + z`, `Y = D + y`, `|z| ≤ 1/2`.
* `kerr_side`: in the all-integer normalisation the model lies below `κ` as soon as the
  even-gap shortfall exceeds the normalisation term.
-/
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic

namespace NPrime.GapRate

open Real

/-! ### Divisibility under the geometric law -/

/-- The mass of the multiples `m = d j` (`j ≥ 1`) under `w(m) = (1-r) r^(m-1)`. -/
theorem div_mass {r : ℝ} (h0 : 0 ≤ r) (h1 : r < 1) (d : ℕ) (hd : 1 ≤ d) :
    HasSum (fun j : ℕ => (1 - r) * r ^ (d * (j + 1) - 1))
      ((1 - r) * r ^ (d - 1) / (1 - r ^ d)) := by
  have hrd0 : 0 ≤ r ^ d := pow_nonneg h0 d
  have hrd1 : r ^ d < 1 := pow_lt_one₀ h0 h1 (by omega)
  have hg := hasSum_geometric_of_lt_one hrd0 hrd1
  have key : ∀ j : ℕ, (1 - r) * r ^ (d * (j + 1) - 1) = ((1 - r) * r ^ (d - 1)) * (r ^ d) ^ j := by
    intro j
    rw [mul_assoc, ← pow_mul, ← pow_add]
    congr 2
    have : d * (j + 1) = d * j + d := by ring
    omega
  simp_rw [key]
  have := hg.mul_left ((1 - r) * r ^ (d - 1))
  simpa [div_eq_mul_inv] using this

/-- `(1-r) r^(d-1) ≤ (1 - r^d)/d`, i.e. the mass of the multiples of `d` is at most `1/d`. -/
theorem div_mass_le {r : ℝ} (h0 : 0 ≤ r) (h1 : r < 1) (d : ℕ) (hd : 1 ≤ d) :
    (1 - r) * r ^ (d - 1) / (1 - r ^ d) ≤ 1 / d := by
  have hrd1 : r ^ d < 1 := pow_lt_one₀ h0 h1 (by omega)
  have hpos : 0 < 1 - r ^ d := by linarith
  have hdpos : (0 : ℝ) < d := by exact_mod_cast hd
  rw [div_le_div_iff₀ hpos hdpos]
  -- 1 - r^d = (1-r) Σ_{i<d} r^i ≥ (1-r) d r^(d-1)
  have hsum : 1 - r ^ d = (1 - r) * ∑ i ∈ Finset.range d, r ^ i := by
    have := geom_sum_mul r d
    linarith [this]
  have hterm : ∀ i ∈ Finset.range d, r ^ (d - 1) ≤ r ^ i := by
    intro i hi
    have : i ≤ d - 1 := by simp at hi; omega
    exact pow_le_pow_of_le_one h0 h1.le this
  have hlow : (d : ℝ) * r ^ (d - 1) ≤ ∑ i ∈ Finset.range d, r ^ i := by
    have := Finset.card_nsmul_le_sum (Finset.range d) (fun i => r ^ i) (r ^ (d - 1)) hterm
    simpa [nsmul_eq_mul] using this
  rw [hsum]
  have h1r : 0 ≤ 1 - r := by linarith
  nlinarith [mul_le_mul_of_nonneg_left hlow h1r]

/-! ### Local identities for an odd prime (any real `p > 2`) -/

/-- `a_p = p/(p-1)`. -/
noncomputable def a (p : ℝ) : ℝ := p / (p - 1)
/-- `b_p = p(p-2)/(p-1)^2`. -/
noncomputable def b (p : ℝ) : ℝ := p * (p - 2) / (p - 1) ^ 2

theorem local_one {p : ℝ} (hp : 2 < p) : a p * (1 - 1 / p) = 1 := by
  unfold a
  have h1 : p - 1 ≠ 0 := by linarith
  have h2 : p ≠ 0 := by linarith
  field_simp

theorem local_ab {p : ℝ} (hp : 2 < p) : b p * (1 + 1 / (p - 2)) = a p := by
  unfold a b
  have h1 : p - 1 ≠ 0 := by linarith
  have h2 : p - 2 ≠ 0 := by linarith
  field_simp
  ring

theorem local_mean {p : ℝ} (hp : 2 < p) : a p / p + (1 - 1 / p) * b p = 1 := by
  unfold a b
  have h1 : p - 1 ≠ 0 := by linarith
  have h2 : p ≠ 0 := by linarith
  field_simp
  ring

/-! ### The constant `R₁`: each prime term is non-negative -/

theorem r1_term_nonneg {u : ℝ} (h1 : u < 1) : 0 ≤ u + (1 - u) * Real.log (1 - u) := by
  have hpos : 0 < 1 - u := by linarith
  -- log x ≥ 1 - 1/x
  have hl : 1 - 1 / (1 - u) ≤ Real.log (1 - u) := by
    have := Real.one_sub_inv_le_log_of_pos hpos
    simpa [one_div] using this
  have : (1 - u) * (1 - 1 / (1 - u)) = -u := by field_simp; ring
  nlinarith [mul_le_mul_of_nonneg_left hl hpos.le]

/-! ### Second-order reduction of the deficit -/

/-- `|ln(1+z) - z| ≤ 2 z²` for `|z| ≤ 1/2`. -/
theorem log_one_add_sub_le {z : ℝ} (hz : |z| ≤ 1 / 2) : |Real.log (1 + z) - z| ≤ 2 * z ^ 2 := by
  have hz1 : 1 / 2 ≤ 1 + z := by have := neg_abs_le z; linarith
  have hpos : 0 < 1 + z := by linarith
  have hup : Real.log (1 + z) ≤ 1 + z - 1 := Real.log_le_sub_one_of_pos hpos
  have hlo : 1 - (1 + z)⁻¹ ≤ Real.log (1 + z) := Real.one_sub_inv_le_log_of_pos hpos
  -- 1 - 1/(1+z) - z = -z²/(1+z) ≥ -2 z²
  have e : 1 - (1 + z)⁻¹ - z = -(z ^ 2 / (1 + z)) := by field_simp; ring
  have hq : z ^ 2 / (1 + z) ≤ 2 * z ^ 2 := by
    rw [div_le_iff₀ hpos]; nlinarith [sq_nonneg z]
  rw [abs_le]; constructor <;> nlinarith [sq_nonneg z]

/-- With `Z = 1 + z`, `Y = D + y`, `|z| ≤ 1/2`:
`|Y/Z - ln Z - (D + y - (1+D) z)| ≤ 2 |D + y| z² + 2 z² + |y| |z|`. -/
theorem second_order {D y z : ℝ} (hz : |z| ≤ 1 / 2) :
    |(D + y) / (1 + z) - Real.log (1 + z) - (D + y - (1 + D) * z)| ≤
      2 * |D + y| * z ^ 2 + 2 * z ^ 2 + |y| * |z| := by
  have hz1 : 1 / 2 ≤ 1 + z := by have := neg_abs_le z; linarith
  have hne : 1 + z ≠ 0 := by linarith
  -- Y/Z - Y(1 - z) = Y z² / (1 + z)
  have e1 : (D + y) / (1 + z) - (D + y) * (1 - z) = (D + y) * z ^ 2 / (1 + z) := by
    field_simp; ring
  have h1 : |(D + y) * z ^ 2 / (1 + z)| ≤ 2 * |D + y| * z ^ 2 := by
    rw [abs_div, abs_mul, abs_of_nonneg (sq_nonneg z), abs_of_pos (by linarith : (0:ℝ) < 1 + z)]
    rw [div_le_iff₀ (by linarith)]
    have : 0 ≤ |D + y| * z ^ 2 := by positivity
    nlinarith
  have h2 := log_one_add_sub_le hz
  have e : (D + y) / (1 + z) - Real.log (1 + z) - (D + y - (1 + D) * z) =
      (D + y) * z ^ 2 / (1 + z) - (Real.log (1 + z) - z) - y * z := by
    rw [← e1]; ring
  rw [e]
  have hyz : |y * z| = |y| * |z| := abs_mul y z
  set A := (D + y) * z ^ 2 / (1 + z)
  set B := Real.log (1 + z) - z
  rw [abs_le]
  constructor <;>
    linarith [le_abs_self A, neg_abs_le A, le_abs_self B, neg_abs_le B, le_abs_self (y * z),
      neg_abs_le (y * z)]

/-! ### Kerr's normalisation -/

/-- `Δ_all - κ = -(D - Δ) + δ` with `δ` the normalisation term: if the even-gap shortfall
`D - Δ` exceeds `δ`, the all-integer deficit lies below `κ = D + ln 2`. -/
theorem kerr_side {D Δ δ : ℝ} (h : δ < D - Δ) : (Δ + Real.log 2 + δ) < D + Real.log 2 := by
  linarith


end NPrime.GapRate

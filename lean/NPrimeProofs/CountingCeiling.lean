/-
  Counting ceiling (study CP, "Prove the sharp counting ceiling"):
  machine-checked pieces of the partial proof of conjecture C2',
      N_T ≤ F0 + √(S / 4π).

  1. `two_sq_div_le_mul_log`: the edge inequality 2(a-b)²/(a+b) ≤ (a-b) log(a/b) for a, b > 0,
     which is the step behind the thermodynamic uncertainty relation for jump processes
     (pseudo-entropy bound); equality only when a = b.
  2. `ceiling_of_tur`: TUR glue. If the count obeys the Gaussian-class ceiling with the Péclet
     number Pe and Pe ≤ S, it obeys the ceiling with S.
  3. `ceiling_near_equilibrium`: if N ≤ N₀ + c S with N₀ ≤ F0 (equilibrium value under the constant)
     then the ceiling holds for every S ≤ 1/(4π c²).
  4. `ceiling_eventually`: if N_T ≤ a √T + b with a < √(σ/4π) (strict TUR) then the ceiling holds
     for every T ≥ T₀ = ((b - F0)/(√(σ/4π) - a))².
-/
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.SpecialFunctions.Pow.Real

open Real

namespace NPrime.CountingCeiling

/-- log r ≥ 2(r-1)/(r+1) for r > 1, from the artanh series of log. -/
theorem two_mul_div_le_log {r : ℝ} (hr : 1 < r) : 2 * (r - 1) / (r + 1) ≤ log r := by
  set a : ℝ := 1 / (r - 1) with ha
  have hr1 : 0 < r - 1 := by linarith
  have hapos : 0 < a := by rw [ha]; positivity
  have hs := hasSum_log_one_add_inv hapos
  have hinv : 1 + a⁻¹ = r := by rw [ha, one_div, inv_inv]; ring
  rw [hinv] at hs
  have hle := le_hasSum hs 0 (fun j _ => by positivity)
  have hne : r - 1 ≠ 0 := ne_of_gt hr1
  have hne2 : r + 1 ≠ 0 := by linarith
  have hq : 1 / (2 * a + 1) = (r - 1) / (r + 1) := by
    rw [ha]; field_simp; ring
  have h0 : (2 : ℝ) * (1 / (2 * ((0 : ℕ) : ℝ) + 1)) * (1 / (2 * a + 1)) ^ (2 * 0 + 1)
      = 2 * (r - 1) / (r + 1) := by
    rw [hq]; push_cast; ring
  linarith [h0 ▸ hle]

/-- The edge inequality behind the TUR: 2(a-b)²/(a+b) ≤ (a-b) log(a/b). -/
theorem two_sq_div_le_mul_log {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    2 * (a - b) ^ 2 / (a + b) ≤ (a - b) * log (a / b) := by
  rcases lt_trichotomy a b with h | h | h
  · -- swap roles: r = b/a > 1, log(a/b) = -log(b/a)
    have hr : 1 < b / a := by rw [lt_div_iff₀ ha]; linarith
    have key := two_mul_div_le_log hr
    have hlog : log (a / b) = - log (b / a) := by
      rw [← log_inv, inv_div]
    have e : 2 * (b / a - 1) / (b / a + 1) = 2 * (b - a) / (b + a) := by
      field_simp
    rw [e] at key
    rw [hlog]
    have hba : 0 < b - a := by linarith
    have : 2 * (a - b) ^ 2 / (a + b) = (b - a) * (2 * (b - a) / (b + a)) := by
      field_simp; ring
    rw [this]
    nlinarith [mul_le_mul_of_nonneg_left key hba.le]
  · subst h; simp
  · have hr : 1 < a / b := by rw [lt_div_iff₀ hb]; linarith
    have key := two_mul_div_le_log hr
    have e : 2 * (a / b - 1) / (a / b + 1) = 2 * (a - b) / (a + b) := by
      field_simp
    rw [e] at key
    have hab : 0 < a - b := by linarith
    have : 2 * (a - b) ^ 2 / (a + b) = (a - b) * (2 * (a - b) / (a + b)) := by
      field_simp
    rw [this]
    exact mul_le_mul_of_nonneg_left key hab.le

/-- TUR glue: the ceiling in the Péclet number implies the ceiling in S when Pe ≤ S. -/
theorem ceiling_of_tur {N F0 Pe S : ℝ} (_hPe : 0 ≤ Pe) (hT : Pe ≤ S)
    (h : N ≤ F0 + √(Pe / (4 * π))) : N ≤ F0 + √(S / (4 * π)) := by
  have : √(Pe / (4 * π)) ≤ √(S / (4 * π)) :=
    Real.sqrt_le_sqrt (div_le_div_of_nonneg_right hT (by positivity))
  linarith

/-- Near equilibrium: a count that grows at most linearly in S from an equilibrium value
    N₀ ≤ F0 obeys the ceiling for every S ≤ 1/(4π c²). -/
theorem ceiling_near_equilibrium {N N₀ F0 c S : ℝ} (_hc : 0 ≤ c) (hS : 0 ≤ S)
    (hN : N ≤ N₀ + c * S) (h0 : N₀ ≤ F0) (hsmall : 4 * π * c ^ 2 * S ≤ 1) :
    N ≤ F0 + √(S / (4 * π)) := by
  have hpi : 0 < 4 * π := by positivity
  -- c S ≤ √(S/4π)  ⟸  (cS)² ≤ S/4π  ⟸  4π c² S ≤ 1
  have hsq : (c * S) ^ 2 ≤ S / (4 * π) := by
    rw [le_div_iff₀ hpi]
    have : (c * S) ^ 2 * (4 * π) = S * (4 * π * c ^ 2 * S) := by ring
    rw [this]
    calc S * (4 * π * c ^ 2 * S) ≤ S * 1 := mul_le_mul_of_nonneg_left hsmall hS
      _ = S := mul_one S
  have hcs : c * S ≤ √(S / (4 * π)) := Real.le_sqrt_of_sq_le hsq
  linarith

/-- Large T: if N_T ≤ a√T + b with a < s := √(σ/4π) (strict TUR), the ceiling
    F0 + √(σT/4π) = F0 + s√T holds once (s - a)√T ≥ b - F0. -/
theorem ceiling_eventually {N a b s F0 T : ℝ} (_has : a < s)
    (hN : N ≤ a * √T + b) (hT : b - F0 ≤ (s - a) * √T) :
    N ≤ F0 + s * √T := by
  nlinarith

end NPrime.CountingCeiling

/-
# The classical record law `N_T → (N+1) e^{-h(p)/p}`

Paper: docs/paper/quantity-of-time/main.tex, Eq. (records), Supplement S2.

Each tick `k ≤ t` writes a record with probability `p`; the moment `t` is uniform on
`{0,…,N}`; the readout is the last written register (`recJoint`). Proved here, for
`0 < p < 1`:

* `margT_recJoint`: the law is a genuine joint law (each moment has total weight `1/M`);
* `log_NT_recJoint`: `ln N_T = ln M + (1/M) Σ_l G_l`, with `G_l = -Z_l H_l` the
  (negated, unnormalised) entropy of the posterior of `t` given `l`;
* `tendsto_NT_recJoint`: **`N_T / (N+1) → e^{-h(p)/p}`** as `N → ∞`.
-/
import NPrimeProofs.QuantityOfTime
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Analysis.Asymptotics.SpecificAsymptotics

namespace NPrime.QuantityOfTime

open Finset Real Filter Topology

section RecordLimit

variable {p : ℝ}

/-- Unnormalised record weight on `ℕ`: `recJoint N p t l = (N+1)⁻¹ * recW p t l`. -/
noncomputable def recW (p : ℝ) (t l : ℕ) : ℝ :=
  if l = 0 then (1 - p) ^ t else if l ≤ t then p * (1 - p) ^ (t - l) else 0

theorem recJoint_eq (N : ℕ) (p : ℝ) (t l : Fin (N + 1)) :
    recJoint N p t l = ((N : ℝ) + 1)⁻¹ * recW p t l := by
  simp only [recJoint, recW, Fin.val_eq_zero_iff]

theorem recW_nonneg (hp0 : 0 ≤ p) (hp1 : p ≤ 1) (t l : ℕ) : 0 ≤ recW p t l := by
  have : 0 ≤ 1 - p := by linarith
  unfold recW
  split_ifs <;> positivity

/-- Each moment's weights sum to `1`. -/
theorem sum_recW (p : ℝ) {N t : ℕ} (ht : t ≤ N) :
    ∑ l ∈ range (N + 1), recW p t l = 1 := by
  rw [sum_range_succ']
  have h0 : recW p t 0 = (1 - p) ^ t := by simp [recW]
  have hs : ∀ l, recW p t (l + 1) = if l < t then p * (1 - p) ^ (t - 1 - l) else 0 := by
    intro l
    simp only [recW, Nat.succ_ne_zero, if_false]
    by_cases hl : l < t
    · rw [if_pos (by omega), if_pos hl]
      congr 2; omega
    · rw [if_neg (by omega), if_neg hl]
  simp only [hs, h0]
  rw [← sum_range_add_sum_Ico _ ht]
  rw [sum_congr rfl (g := fun l => p * (1 - p) ^ (t - 1 - l))
      (fun l hl => if_pos (mem_range.mp hl))]
  rw [sum_eq_zero (s := Ico t N) (fun l hl => if_neg (by have := (mem_Ico.mp hl).1; omega))]
  rw [← mul_sum, sum_range_reflect (fun j => (1 - p) ^ j) t]
  have := geom_sum_mul_neg (1 - p) t
  rw [show 1 - (1 - p) = p by ring] at this
  rw [mul_comm, this]
  ring

theorem margT_recJoint (N : ℕ) (p : ℝ) (t : Fin (N + 1)) :
    margT (recJoint N p) t = ((N : ℝ) + 1)⁻¹ := by
  simp only [margT, recJoint_eq, ← mul_sum]
  rw [Fin.sum_univ_eq_sum_range (fun l => recW p t l), sum_recW p (Nat.lt_succ_iff.mp t.2),
    mul_one]

/-- Total weight of the readout value `l`. -/
noncomputable def recZ (N : ℕ) (p : ℝ) (l : ℕ) : ℝ := ∑ t ∈ range (N + 1), recW p t l

theorem margX_recJoint (N : ℕ) (p : ℝ) (l : Fin (N + 1)) :
    margX (recJoint N p) l = ((N : ℝ) + 1)⁻¹ * recZ N p l := by
  simp only [margX, recJoint_eq, ← mul_sum, recZ]
  rw [Fin.sum_univ_eq_sum_range (fun t => recW p t l)]

/-- The (negated, unnormalised) posterior entropy of `t` given `l`. -/
noncomputable def recG (N : ℕ) (p : ℝ) (l : ℕ) : ℝ :=
  (∑ t ∈ range (N + 1), recW p t l * log (recW p t l)) - recZ N p l * log (recZ N p l)

theorem log_NT_recJoint (N : ℕ) (hp0 : 0 ≤ p) (hp1 : p ≤ 1) :
    log (NT (recJoint N p)) =
      log ((N : ℝ) + 1) + ((N : ℝ) + 1)⁻¹ * ∑ l ∈ range (N + 1), recG N p l := by
  set M : ℝ := (N : ℝ) + 1 with hM
  have hM0 : 0 < M := by positivity
  rw [NT, log_exp, mutualInfo]
  have point : ∀ t l : Fin (N + 1),
      recJoint N p t l * log (recJoint N p t l /
        (margT (recJoint N p) t * margX (recJoint N p) l)) =
      M⁻¹ * (recW p t l * log M + recW p t l * log (recW p t l)
        - recW p t l * log (recZ N p l)) := by
    intro t l
    rw [margT_recJoint, margX_recJoint, recJoint_eq]
    rcases (recW_nonneg hp0 hp1 t l).eq_or_lt with h | h
    · rw [← h]; simp
    · have hZ : recW p t l ≤ recZ N p l := by
        unfold recZ
        exact single_le_sum (f := fun t => recW p t l)
          (fun i _ => recW_nonneg hp0 hp1 i l) (mem_range.mpr t.2)
      have hZ0 : 0 < recZ N p l := lt_of_lt_of_le h hZ
      have : M⁻¹ * recW p t l / (M⁻¹ * (M⁻¹ * recZ N p l)) =
          M * recW p t l / recZ N p l := by
        field_simp
      rw [← hM, this, log_div (by positivity) hZ0.ne', log_mul hM0.ne' h.ne']
      ring
  simp only [point, ← mul_sum, sum_add_distrib, sum_sub_distrib]
  rw [Fin.sum_univ_eq_sum_range (fun t => ∑ l : Fin (N + 1), recW p t l * log M)]
  rw [Fin.sum_univ_eq_sum_range (fun t => ∑ l : Fin (N + 1), recW p t l * log (recW p t l))]
  rw [Fin.sum_univ_eq_sum_range
    (fun t => ∑ l : Fin (N + 1), recW p t l * log (recZ N p l))]
  have e1 : ∀ t ∈ range (N + 1), ∑ l : Fin (N + 1), recW p t l * log M = log M := by
    intro t ht
    rw [← sum_mul, Fin.sum_univ_eq_sum_range (fun l => recW p t l),
      sum_recW p (Nat.lt_succ_iff.mp (mem_range.mp ht)), one_mul]
  rw [sum_congr rfl e1, sum_const, card_range, nsmul_eq_mul]
  simp only [fun t => Fin.sum_univ_eq_sum_range (fun l => recW p t l * log (recW p t l)),
    fun t => Fin.sum_univ_eq_sum_range (fun l => recW p t l * log (recZ N p l))]
  rw [sum_comm (f := fun t l => recW p t l * log (recW p t l)),
    sum_comm (f := fun t l => recW p t l * log (recZ N p l))]
  simp only [← sum_mul]
  unfold recG
  rw [sum_sub_distrib]
  simp only [recZ]
  field_simp
  simp only [hM]
  push_cast
  ring

/-! ### Reindexing the posterior entropies -/

/-- Partial sums for a posterior with `K` admissible moments. -/
noncomputable def gA (p : ℝ) (K : ℕ) : ℝ :=
  ∑ j ∈ range K, p * (1 - p) ^ j * log (p * (1 - p) ^ j)

noncomputable def gB (p : ℝ) (K : ℕ) : ℝ := ∑ j ∈ range K, p * (1 - p) ^ j

noncomputable def gK (p : ℝ) (K : ℕ) : ℝ := gA p K - gB p K * log (gB p K)

noncomputable def g0 (p : ℝ) (M : ℕ) : ℝ :=
  (∑ t ∈ range M, (1 - p) ^ t * log ((1 - p) ^ t)) -
    (∑ t ∈ range M, (1 - p) ^ t) * log (∑ t ∈ range M, (1 - p) ^ t)

theorem recG_zero (N : ℕ) : recG N p 0 = g0 p (N + 1) := by
  simp [recG, recZ, recW, g0]

theorem recG_succ (N l : ℕ) (hl : l < N) : recG N p (l + 1) = gK p (N - l) := by
  have shift : ∀ F : ℝ → ℝ, F 0 = 0 →
      ∑ t ∈ range (N + 1), F (recW p t (l + 1)) =
        ∑ j ∈ range (N - l), F (p * (1 - p) ^ j) := by
    intro F hF
    rw [← sum_range_add_sum_Ico _ (show l + 1 ≤ N + 1 by omega)]
    rw [sum_eq_zero (fun t ht => by
      have := mem_range.mp ht
      simp only [recW, Nat.succ_ne_zero, if_false, if_neg (show ¬ l + 1 ≤ t by omega), hF])]
    rw [zero_add, sum_Ico_eq_sum_range, show N + 1 - (l + 1) = N - l by omega]
    refine sum_congr rfl fun j _ => ?_
    simp only [recW, Nat.succ_ne_zero, if_false, if_pos (show l + 1 ≤ l + 1 + j by omega),
      show l + 1 + j - (l + 1) = j by omega]
  have hZ : recZ N p (l + 1) = gB p (N - l) := by
    have := shift id rfl
    simpa [recZ, gB] using this
  unfold recG gK gA
  rw [hZ, shift (fun w => w * log w) (by simp)]

theorem sum_recG (N : ℕ) :
    ∑ l ∈ range (N + 1), recG N p l = g0 p (N + 1) + ∑ i ∈ range N, gK p (i + 1) := by
  rw [sum_range_succ', recG_zero, add_comm]
  congr 1
  rw [← sum_range_reflect (fun i => gK p (i + 1)) N]
  refine sum_congr rfl fun l hl => ?_
  have := mem_range.mp hl
  rw [recG_succ N l this]
  congr 1; omega

/-! ### Limits -/

theorem tendsto_gK (hp0 : 0 < p) (hp1 : p < 1) :
    Tendsto (fun i : ℕ => gK p (i + 1)) atTop (𝓝 (-(binEntropy p / p))) := by
  have hr0 : 0 ≤ 1 - p := by linarith
  have hr1 : 1 - p < 1 := by linarith
  have hA : Tendsto (gA p) atTop (𝓝 (-(binEntropy p / p))) := by
    have := ((geometric_entropy hp0 hp1).neg).tendsto_sum_nat
    unfold gA
    simpa using this
  have hB : Tendsto (gB p) atTop (𝓝 1) := by
    have := ((hasSum_geometric_of_lt_one hr0 hr1).mul_left p).tendsto_sum_nat
    rw [show 1 - (1 - p) = p by ring, mul_inv_cancel₀ hp0.ne'] at this
    unfold gB
    exact this
  have hBl : Tendsto (fun K => gB p K * log (gB p K)) atTop (𝓝 0) := by
    have := (continuous_mul_log.tendsto 1).comp hB
    simp only [log_one, mul_zero] at this
    exact this
  have := (hA.sub hBl).comp (tendsto_add_atTop_nat 1)
  rw [sub_zero] at this
  exact this

theorem tendsto_g0_div (hp0 : 0 < p) (hp1 : p < 1) :
    Tendsto (fun N : ℕ => ((N : ℝ) + 1)⁻¹ * g0 p (N + 1)) atTop (𝓝 0) := by
  have hr0 : 0 < 1 - p := by linarith
  have hr1 : 1 - p < 1 := by linarith
  have hS : Tendsto (fun M => ∑ t ∈ range M, (1 - p) ^ t) atTop (𝓝 (1 - (1 - p))⁻¹) :=
    (hasSum_geometric_of_lt_one hr0.le hr1).tendsto_sum_nat
  have hT : Tendsto (fun M => ∑ t ∈ range M, (1 - p) ^ t * log ((1 - p) ^ t)) atTop
      (𝓝 (log (1 - p) * ((1 - p) / (1 - (1 - p)) ^ 2))) := by
    have := ((hasSum_coe_mul_geometric_of_norm_lt_one
      (show ‖1 - p‖ < 1 by rw [Real.norm_eq_abs, abs_of_pos hr0]; exact hr1)).mul_left
        (log (1 - p))).tendsto_sum_nat
    refine this.congr fun M => sum_congr rfl fun t _ => ?_
    rw [log_pow]; ring
  have hg : Tendsto (g0 p) atTop (𝓝 _) :=
    hT.sub (((continuous_mul_log.tendsto _)).comp hS)
  have h1 := hg.comp (tendsto_add_atTop_nat 1)
  have h2 : Tendsto (fun N : ℕ => ((N : ℝ) + 1)⁻¹) atTop (𝓝 0) := by
    exact tendsto_inv_atTop_zero.comp
      (tendsto_atTop_add_const_right _ 1 tendsto_natCast_atTop_atTop)
  simpa using h2.mul h1

/-- **Classical record law.** For `0 < p < 1`, the number of distinguishable instants of
the record clock satisfies `N_T / (N+1) → e^{-h(p)/p}`. -/
theorem tendsto_NT_recJoint (hp0 : 0 < p) (hp1 : p < 1) :
    Tendsto (fun N : ℕ => NT (recJoint N p) / ((N : ℝ) + 1)) atTop
      (𝓝 (exp (-(binEntropy p / p)))) := by
  have hC : Tendsto (fun N : ℕ => ((N : ℝ) + 1)⁻¹ * ∑ i ∈ range N, gK p (i + 1)) atTop
      (𝓝 (-(binEntropy p / p))) := by
    have hc := (tendsto_gK hp0 hp1).cesaro
    have hr := tendsto_natCast_div_add_atTop (1 : ℝ)
    have := hr.mul hc
    rw [one_mul] at this
    refine this.congr' ?_
    filter_upwards [eventually_ne_atTop 0] with N hN
    have : (N : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hN
    field_simp
  have hL : Tendsto (fun N : ℕ => log (NT (recJoint N p)) - log ((N : ℝ) + 1)) atTop
      (𝓝 (-(binEntropy p / p))) := by
    have := (tendsto_g0_div hp0 hp1).add hC
    rw [zero_add] at this
    refine this.congr fun N => ?_
    rw [log_NT_recJoint N hp0.le hp1.le, sum_recG]
    ring
  have := (continuous_exp.tendsto _).comp hL
  refine this.congr fun N => ?_
  simp only [Function.comp, exp_sub, NT, log_exp,
    exp_log (show (0 : ℝ) < (N : ℝ) + 1 by positivity)]

end RecordLimit

end NPrime.QuantityOfTime

/-
# Emergence onset as one nat: the exponential-family twin identity

Paper: docs/paper/quantity-of-time/main.tex, Supplement "The one-nat onset rule beyond the
Gaussian case" (onset_theorem.tex), Theorem T1. Study: nprime/onset_theorem.py.

A model whose control parameter `θ` couples linearly to a statistic `T` (Curie–Weiss with
`T = M²/2N`, Potts with `T = Σ n_a²/2N`, any Gibbs measure with a coupling or a temperature)
has, on a finite state space, the law `P_θ(x) = exp(h x + θ T x) / Z(θ)`. Formalised here:

* `log_P_sub`: the log-likelihood ratio of two members is `(a − b) T x − ln Z a + ln Z b`;
* `kl_expfam`: `KL(P_a ‖ P_b) = (a − b) E_a T − ln Z a + ln Z b` (exact, every size);
* `jeffreys_expfam`: `KL(P_a ‖ P_b) + KL(P_b ‖ P_a) = (a − b)(E_a T − E_b T)` — the twin
  relative entropy is the parameter gap times the gap in the mean statistic;
* `kl_nonneg`: Gibbs' inequality for strictly positive laws;
* `mean_monotone`: hence `(a − b)(E_a T − E_b T) ≥ 0`, so the twin signal never decreases;
* `scaling_onset`: if the twin divergence depends on `N` and `ε` only through
  `x = ε N^{1/ν}`, the size at which it reaches its threshold value `x₁` is `N* = (x₁/ε)^ν`
  exactly, i.e. `ε N*^{1/ν} = x₁` (the onset exponent is the finite-size exponent `ν`).
-/
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic

namespace NPrime.OnsetOneNat

open Finset Real

variable {α : Type*} [Fintype α] [Nonempty α]

/-- Partition function of the exponential family `exp(h x + θ T x)`. -/
noncomputable def Z (h T : α → ℝ) (θ : ℝ) : ℝ := ∑ x, Real.exp (h x + θ * T x)

/-- The law `P_θ`. -/
noncomputable def P (h T : α → ℝ) (θ : ℝ) (x : α) : ℝ := Real.exp (h x + θ * T x) / Z h T θ

/-- Mean of the statistic under `P_θ`. -/
noncomputable def mean (h T : α → ℝ) (θ : ℝ) : ℝ := ∑ x, P h T θ x * T x

/-- Relative entropy (in nats) of two laws on a finite set. -/
noncomputable def kl (p q : α → ℝ) : ℝ := ∑ x, p x * (Real.log (p x) - Real.log (q x))

theorem Z_pos (h T : α → ℝ) (θ : ℝ) : 0 < Z h T θ := by
  unfold Z
  exact Finset.sum_pos (fun x _ => Real.exp_pos _) Finset.univ_nonempty

theorem P_pos (h T : α → ℝ) (θ : ℝ) (x : α) : 0 < P h T θ x :=
  div_pos (Real.exp_pos _) (Z_pos h T θ)

theorem sum_P (h T : α → ℝ) (θ : ℝ) : ∑ x, P h T θ x = 1 := by
  unfold P
  rw [← Finset.sum_div]
  exact div_self (Z_pos h T θ).ne'

theorem log_P (h T : α → ℝ) (θ : ℝ) (x : α) :
    Real.log (P h T θ x) = h x + θ * T x - Real.log (Z h T θ) := by
  unfold P
  rw [Real.log_div (Real.exp_pos _).ne' (Z_pos h T θ).ne', Real.log_exp]

theorem log_P_sub (h T : α → ℝ) (a b : ℝ) (x : α) :
    Real.log (P h T a x) - Real.log (P h T b x)
      = (a - b) * T x - Real.log (Z h T a) + Real.log (Z h T b) := by
  rw [log_P, log_P]; ring

/-- Relative entropy inside an exponential family. -/
theorem kl_expfam (h T : α → ℝ) (a b : ℝ) :
    kl (P h T a) (P h T b)
      = (a - b) * mean h T a - Real.log (Z h T a) + Real.log (Z h T b) := by
  unfold kl mean
  simp_rw [log_P_sub]
  have hs := sum_P h T a
  calc ∑ x, P h T a x * ((a - b) * T x - Real.log (Z h T a) + Real.log (Z h T b))
      = (a - b) * ∑ x, P h T a x * T x
          + (-Real.log (Z h T a) + Real.log (Z h T b)) * ∑ x, P h T a x := by
        rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl (fun x _ => ?_)
        ring
    _ = _ := by rw [hs]; ring

/-- The twin identity: symmetrised relative entropy = parameter gap × gap in the mean. -/
theorem jeffreys_expfam (h T : α → ℝ) (a b : ℝ) :
    kl (P h T a) (P h T b) + kl (P h T b) (P h T a)
      = (a - b) * (mean h T a - mean h T b) := by
  rw [kl_expfam, kl_expfam]; ring

omit [Nonempty α] in
/-- Gibbs' inequality for strictly positive laws with the same total mass 1. -/
theorem kl_nonneg (p q : α → ℝ) (hp : ∀ x, 0 < p x) (hq : ∀ x, 0 < q x)
    (sp : ∑ x, p x = 1) (sq : ∑ x, q x = 1) : 0 ≤ kl p q := by
  unfold kl
  have key : ∀ x, p x - q x ≤ p x * (Real.log (p x) - Real.log (q x)) := by
    intro x
    have h1 : Real.log (q x / p x) ≤ q x / p x - 1 :=
      Real.log_le_sub_one_of_pos (div_pos (hq x) (hp x))
    rw [Real.log_div (hq x).ne' (hp x).ne'] at h1
    have h2 : p x * (Real.log (q x) - Real.log (p x)) ≤ p x * (q x / p x - 1) :=
      mul_le_mul_of_nonneg_left h1 (hp x).le
    have h3 : p x * (q x / p x - 1) = q x - p x := by
      have hpx : p x ≠ 0 := (hp x).ne'
      field_simp
    linarith
  have := Finset.sum_le_sum (fun x (_ : x ∈ Finset.univ) => key x)
  rw [Finset.sum_sub_distrib, sp, sq] at this
  linarith

/-- The twin signal never decreases: `(a − b)(E_a T − E_b T) ≥ 0`. -/
theorem mean_monotone (h T : α → ℝ) (a b : ℝ) :
    0 ≤ (a - b) * (mean h T a - mean h T b) := by
  rw [← jeffreys_expfam]
  exact add_nonneg
    (kl_nonneg _ _ (P_pos h T a) (P_pos h T b) (sum_P h T a) (sum_P h T b))
    (kl_nonneg _ _ (P_pos h T b) (P_pos h T a) (sum_P h T b) (sum_P h T a))

/-- Scaling onset: with `x = ε N^{1/ν}`, the size `N* = (x₁/ε)^ν` sits exactly at `x = x₁`. -/
theorem scaling_onset (x₁ ε ν : ℝ) (hx : 0 < x₁) (he : 0 < ε) (hν : 0 < ν) :
    ε * ((x₁ / ε) ^ ν) ^ (1 / ν) = x₁ := by
  rw [← Real.rpow_mul (div_pos hx he).le, mul_one_div_cancel hν.ne', Real.rpow_one]
  field_simp

end NPrime.OnsetOneNat

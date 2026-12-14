/-
# Entropy pays for time: the relaxation price and the arrow floor

Paper: docs/paper/quantity-of-time (Q1), section "Two currencies"; study TS
(docs/research/TIME_THEORY.md, nprime/time_stress.py).

For a history read at moments `t` (uniform over `m` moments) with laws `p t` of the readout,
`ln N_T = (1/m) Σ_t D(p_t ‖ p̄)` (mean novelty, Eq. (novelty) of the paper). Formalised here,
for finite laws:

* `gibbs`: `D(p ‖ q) ≥ 0`.
* `log_sum`: the log-sum inequality `Σ p log(p/q) ≥ (Σ p) log(Σ p / Σ q)`.
* `mean_novelty_le` (**relaxation price**): `(1/m) Σ_t D(p_t ‖ p̄) ≤ (1/m) Σ_t D(p_t ‖ π)` for
  every reference law `π`; the gap is exactly `D(p̄ ‖ π)` (`compensation`).
* `kl_step_le` (data processing for one Markov step that keeps `π`):
  `D(pK ‖ π) ≤ D(p ‖ π)`; with `kl_iter_le`, `D(p_t ‖ π) ≤ D(p_0 ‖ π)` along the chain.
* `lnNT_le_initial` : for a Markov chain with stationary law `π`, the time information of any
  stretch of its history is at most `D(p_0 ‖ π)`, the non-adiabatic entropy the system
  still has to produce (Esposito and Van den Broeck 2010; for detailed balance,
  `(F - F_eq)/k_B T`). A short corollary of known facts; the reading is that housekeeping
  entropy production does not appear: it buys no instants.
* `arrow_floor` : a test that calls a film "forward" with probability `a` on forward films and
  `1 - a` on reversed films needs `D(P ‖ P∘reverse) ≥ (2a - 1) log(a/(1 - a))`; at `a = 0.9`
  this is `0.8 log 9 ≈ 1.758` nats, for every process. This bound is due to Roldán, Neri,
  Dörpinghaus, Meyr and Jülicher, Phys. Rev. Lett. 115, 250602 (2015); here it is machine-checked.
-/
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

namespace NPrime.EntropyTime

open Finset Real

variable {ι : Type*} [Fintype ι]

/-- Kullback–Leibler divergence in nats of finite laws (`0 · log _ = 0` by `zero_mul`). -/
noncomputable def kl (p q : ι → ℝ) : ℝ := ∑ i, p i * log (p i / q i)

/-- The basic pointwise bound behind everything: `p log(p/q) ≥ p - q` for `p ≥ 0, q > 0`. -/
theorem term_ge (p q : ℝ) (hp : 0 ≤ p) (hq : 0 < q) : p - q ≤ p * log (p / q) := by
  rcases hp.lt_or_eq with hp | hp
  · have h := Real.log_le_sub_one_of_pos (div_pos hq hp)
    have h2 : log (q / p) = - log (p / q) := by
      rw [← Real.log_inv, inv_div]
    rw [h2] at h
    have h3 : p * (q / p - 1) = q - p := by field_simp
    nlinarith [mul_le_mul_of_nonneg_left h hp.le]
  · subst hp; simp [hq.le]

/-- **Gibbs' inequality.** -/
theorem gibbs (p q : ι → ℝ) (hp : ∀ i, 0 ≤ p i) (hq : ∀ i, 0 < q i)
    (hsum : ∑ i, q i ≤ ∑ i, p i) : 0 ≤ kl p q := by
  have : ∑ i, (p i - q i) ≤ kl p q := Finset.sum_le_sum fun i _ => term_ge _ _ (hp i) (hq i)
  rw [Finset.sum_sub_distrib] at this
  linarith

/-- Pointwise bound with a scale `c > 0`, allowing `q = 0` where `p = 0`. -/
theorem term_ge_scaled (p q c : ℝ) (hp : 0 ≤ p) (hq : 0 ≤ q) (hpq : 0 < p → 0 < q) (hc : 0 < c) :
    p - q * c ≤ p * log (p / q) - p * log c := by
  rcases hp.lt_or_eq with hp' | hp'
  · have hq' := hpq hp'
    have h := term_ge p (q * c) hp (mul_pos hq' hc)
    have : log (p / (q * c)) = log (p / q) - log c := by
      rw [← div_div, Real.log_div (div_pos hp' hq').ne' hc.ne']
    rw [this] at h; linarith
  · subst hp'; simp; positivity

/-- **Log-sum inequality** on a finite set. -/
theorem log_sum {κ : Type*} (s : Finset κ) (p q : κ → ℝ) (hp : ∀ i ∈ s, 0 ≤ p i)
    (hq : ∀ i ∈ s, 0 ≤ q i) (hpq : ∀ i ∈ s, 0 < p i → 0 < q i)
    (hP : 0 < ∑ i ∈ s, p i) (hQ : 0 < ∑ i ∈ s, q i) :
    (∑ i ∈ s, p i) * log ((∑ i ∈ s, p i) / (∑ i ∈ s, q i)) ≤ ∑ i ∈ s, p i * log (p i / q i) := by
  set P := ∑ i ∈ s, p i
  set Q := ∑ i ∈ s, q i
  have hc : 0 < P / Q := div_pos hP hQ
  have h : ∑ i ∈ s, (p i - q i * (P / Q)) ≤ ∑ i ∈ s, (p i * log (p i / q i) - p i * log (P / Q)) :=
    Finset.sum_le_sum fun i hi => term_ge_scaled _ _ _ (hp i hi) (hq i hi) (hpq i hi) hc
  rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul, ← Finset.sum_mul] at h
  have hQP : Q * (P / Q) = P := by field_simp
  linarith

section Relaxation

variable {m : ℕ}

/-- The averaged history law `p̄`. -/
noncomputable def pbar (p : Fin m → ι → ℝ) (i : ι) : ℝ := (∑ t, p t i) / m

/-- **Compensation identity**: `Σ_t D(p_t ‖ π) = Σ_t D(p_t ‖ p̄) + m · D(p̄ ‖ π)`. -/
theorem compensation (p : Fin m → ι → ℝ) (π : ι → ℝ) (hp : ∀ t i, 0 ≤ p t i) (hπ : ∀ i, 0 < π i)
    (hm : 0 < m) :
    ∑ t, kl (p t) π = ∑ t, kl (p t) (pbar p) + m * kl (pbar p) π := by
  have hmR : (0 : ℝ) < m := by exact_mod_cast hm
  -- termwise: p log(p/π) = p log(p/p̄) + p log(p̄/π)
  have key : ∀ t i, p t i * log (p t i / π i) =
      p t i * log (p t i / pbar p i) + p t i * log (pbar p i / π i) := by
    intro t i
    rcases (hp t i).lt_or_eq with h | h
    · have hb : 0 < pbar p i := by
        unfold pbar
        apply div_pos _ hmR
        exact lt_of_lt_of_le h (Finset.single_le_sum (fun s _ => hp s i) (Finset.mem_univ t))
      rw [← mul_add, ← Real.log_mul (div_pos h hb).ne' (div_pos hb (hπ i)).ne']
      congr 2; field_simp
    · rw [← h]; simp
  simp only [kl]
  rw [Finset.sum_congr rfl fun t _ => Finset.sum_congr rfl fun i _ => key t i]
  simp only [Finset.sum_add_distrib]
  congr 1
  rw [Finset.sum_comm, Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← Finset.sum_mul]
  unfold pbar; field_simp

/-- **Relaxation price.** The mean novelty of the moments (`ln N_T` for a uniform moment) is at
most their mean divergence from any reference law with full support. -/
theorem mean_novelty_le (p : Fin m → ι → ℝ) (π : ι → ℝ) (hp : ∀ t i, 0 ≤ p t i)
    (hπ : ∀ i, 0 < π i) (hsum : ∀ t, ∑ i, p t i = 1) (hπs : ∑ i, π i = 1) (hm : 0 < m) :
    ∑ t, kl (p t) (pbar p) ≤ ∑ t, kl (p t) π := by
  rw [compensation p π hp hπ hm]
  have hmR : (0 : ℝ) < m := by exact_mod_cast hm
  have hb : ∑ i, pbar p i = 1 := by
    unfold pbar
    simp only [div_eq_mul_inv]
    rw [← Finset.sum_mul, Finset.sum_comm]
    simp [hsum]; field_simp
  have : 0 ≤ kl (pbar p) π :=
    gibbs _ _ (fun i => div_nonneg (Finset.sum_nonneg fun t _ => hp t i) hmR.le) hπ
      (by rw [hb, hπs])
  nlinarith

end Relaxation

section Markov

/-- One step of a Markov chain: `(pK)_j = Σ_i p_i K_ij`. -/
noncomputable def step (K : ι → ι → ℝ) (p : ι → ℝ) (j : ι) : ℝ := ∑ i, p i * K i j

/-- **Data processing for a Markov step that keeps `π`**: `D(pK ‖ π) ≤ D(p ‖ π)`. -/
theorem kl_step_le (K : ι → ι → ℝ) (p π : ι → ℝ) (hK : ∀ i j, 0 ≤ K i j)
    (hrow : ∀ i, ∑ j, K i j = 1) (hp : ∀ i, 0 ≤ p i) (hπ : ∀ i, 0 < π i)
    (hstat : step K π = π) : kl (step K p) π ≤ kl p π := by
  -- D(p‖π) = Σ_j Σ_i (p_i K_ij) log((p_i K_ij)/(π_i K_ij))
  have expand : kl p π = ∑ j, ∑ i, p i * K i j * log (p i * K i j / (π i * K i j)) := by
    unfold kl
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => ?_
    have : ∀ j, p i * K i j * log (p i * K i j / (π i * K i j)) =
        K i j * (p i * log (p i / π i)) := by
      intro j
      rcases (hK i j).lt_or_eq with h | h
      · rw [mul_div_mul_right _ _ h.ne']; ring
      · rw [← h]; simp
    rw [Finset.sum_congr rfl fun j _ => this j, ← Finset.sum_mul, hrow, one_mul]
  rw [expand]
  unfold kl
  refine Finset.sum_le_sum fun j _ => ?_
  have hQ : 0 < ∑ i, π i * K i j := by
    have := congrFun hstat j; unfold step at this; rw [this]; exact hπ j
  rcases (Finset.sum_nonneg (fun i (_ : i ∈ univ) => mul_nonneg (hp i) (hK i j))).lt_or_eq
    with hP | hP
  · have := log_sum univ (fun i => p i * K i j) (fun i => π i * K i j)
      (fun i _ => mul_nonneg (hp i) (hK i j)) (fun i _ => mul_nonneg (hπ i).le (hK i j))
      (fun i _ h => by
        rcases (hK i j).lt_or_eq with hk | hk
        · exact mul_pos (hπ i) hk
        · rw [← hk, mul_zero] at h; exact absurd h (lt_irrefl 0)) hP hQ
    have hs : ∑ i, π i * K i j = π j := by
      have := congrFun hstat j; unfold step at this; exact this
    simpa [step, hs] using this
  · have h0 : step K p j = 0 := by unfold step; exact hP.symm
    rw [h0, zero_mul]
    refine Finset.sum_nonneg fun i _ => ?_
    have hz : p i * K i j = 0 := by
      have := (Finset.sum_eq_zero_iff_of_nonneg
        (fun i (_ : i ∈ univ) => mul_nonneg (hp i) (hK i j))).1 hP.symm i (mem_univ i)
      exact this
    rw [hz]; simp

/-- The law after `t` steps. -/
noncomputable def law (K : ι → ι → ℝ) (p0 : ι → ℝ) : ℕ → ι → ℝ
  | 0 => p0
  | t + 1 => step K (law K p0 t)

theorem law_nonneg (K : ι → ι → ℝ) (p0 : ι → ℝ) (hK : ∀ i j, 0 ≤ K i j) (hp : ∀ i, 0 ≤ p0 i) :
    ∀ t i, 0 ≤ law K p0 t i
  | 0, i => hp i
  | t + 1, i => Finset.sum_nonneg fun k _ => mul_nonneg (law_nonneg K p0 hK hp t k) (hK k i)

theorem law_sum (K : ι → ι → ℝ) (p0 : ι → ℝ) (hrow : ∀ i, ∑ j, K i j = 1)
    (hs : ∑ i, p0 i = 1) : ∀ t, ∑ i, law K p0 t i = 1
  | 0 => hs
  | t + 1 => by
    simp only [law, step]
    rw [Finset.sum_comm]
    simp [← Finset.mul_sum, hrow, law_sum K p0 hrow hs t]

/-- `D(p_t ‖ π)` never increases along the chain. -/
theorem kl_iter_le (K : ι → ι → ℝ) (p0 π : ι → ℝ) (hK : ∀ i j, 0 ≤ K i j)
    (hrow : ∀ i, ∑ j, K i j = 1) (hp : ∀ i, 0 ≤ p0 i) (hπ : ∀ i, 0 < π i)
    (hstat : step K π = π) : ∀ t, kl (law K p0 t) π ≤ kl p0 π
  | 0 => le_rfl
  | t + 1 => le_trans (kl_step_le K _ π hK hrow (law_nonneg K p0 hK hp t) hπ hstat)
      (kl_iter_le K p0 π hK hrow hp hπ hstat t)

/-- **Time costs non-adiabatic entropy.** For a Markov chain with full-support stationary law
`π`, read at the moments `s, s+1, …, s+m-1` (uniform), the time information
`ln N_T = (1/m) Σ_t D(p_t ‖ p̄)` is at most `D(p_0 ‖ π)`. -/
theorem lnNT_le_initial (K : ι → ι → ℝ) (p0 π : ι → ℝ) (hK : ∀ i j, 0 ≤ K i j)
    (hrow : ∀ i, ∑ j, K i j = 1) (hp : ∀ i, 0 ≤ p0 i) (hs : ∑ i, p0 i = 1) (hπ : ∀ i, 0 < π i)
    (hπs : ∑ i, π i = 1) (hstat : step K π = π) (s m : ℕ) (hm : 0 < m) :
    (∑ t : Fin m, kl (law K p0 (s + (t : ℕ))) (pbar (fun t : Fin m => law K p0 (s + (t : ℕ))))) / m ≤
      kl p0 π := by
  have hmR : (0 : ℝ) < m := by exact_mod_cast hm
  rw [div_le_iff₀ hmR]
  calc _ ≤ ∑ t : Fin m, kl (law K p0 (s + (t : ℕ))) π :=
        mean_novelty_le _ π (fun t i => law_nonneg K p0 hK hp _ i) hπ
          (fun t => law_sum K p0 hrow hs _) hπs hm
    _ ≤ ∑ _t : Fin m, kl p0 π :=
        Finset.sum_le_sum fun t _ => kl_iter_le K p0 π hK hrow hp hπ hstat _
    _ = kl p0 π * m := by simp [mul_comm]

end Markov

section Arrow

/-- Binary divergence `d(a ‖ b)`. -/
noncomputable def bkl (a b : ℝ) : ℝ := a * log (a / b) + (1 - a) * log ((1 - a) / (1 - b))

/-- **Data processing onto a yes/no decision.** If a test accepts with probability `a = P(A)`
under `P` and `b = Q(A)` under `Q`, then `D(P ‖ Q) ≥ d(a ‖ b)`. -/
theorem kl_ge_bkl {κ : Type*} [Fintype κ] [DecidableEq κ] (P Q : κ → ℝ) (A : Finset κ) (hP : ∀ i, 0 ≤ P i)
    (hQ : ∀ i, 0 < Q i) (hPs : ∑ i, P i = 1) (hQs : ∑ i, Q i = 1)
    (ha0 : 0 < ∑ i ∈ A, P i) (ha1 : ∑ i ∈ A, P i < 1)
    (hb0 : 0 < ∑ i ∈ A, Q i) (hb1 : ∑ i ∈ A, Q i < 1) :
    bkl (∑ i ∈ A, P i) (∑ i ∈ A, Q i) ≤ kl P Q := by
  have split : ∀ f : κ → ℝ, ∑ i, f i = ∑ i ∈ A, f i + ∑ i ∈ Aᶜ, f i := fun f =>
    (Finset.sum_add_sum_compl A f).symm
  have hPc : ∑ i ∈ Aᶜ, P i = 1 - ∑ i ∈ A, P i := by linarith [split P]
  have hQc : ∑ i ∈ Aᶜ, Q i = 1 - ∑ i ∈ A, Q i := by linarith [split Q]
  have h1 := log_sum A P Q (fun i _ => hP i) (fun i _ => (hQ i).le) (fun i _ _ => hQ i) ha0 hb0
  have h2 := log_sum Aᶜ P Q (fun i _ => hP i) (fun i _ => (hQ i).le) (fun i _ _ => hQ i)
    (by rw [hPc]; linarith) (by rw [hQc]; linarith)
  rw [hPc, hQc] at h2
  unfold bkl kl
  rw [split fun i => P i * log (P i / Q i)]
  linarith

/-- **Arrow floor.** If reversal maps the forward law `P` to `Q` and a decision accepts "forward"
with probability `a` on forward films and `1 - a` on reversed ones, then
`D(P ‖ Q) ≥ (2a - 1) log(a / (1 - a))`. -/
theorem arrow_floor {κ : Type*} [Fintype κ] [DecidableEq κ] (P Q : κ → ℝ) (A : Finset κ) (hP : ∀ i, 0 ≤ P i)
    (hQ : ∀ i, 0 < Q i) (hPs : ∑ i, P i = 1) (hQs : ∑ i, Q i = 1) (a : ℝ)
    (ha : ∑ i ∈ A, P i = a) (hb : ∑ i ∈ A, Q i = 1 - a) (a0 : 0 < a) (a1 : a < 1) :
    (2 * a - 1) * log (a / (1 - a)) ≤ kl P Q := by
  have := kl_ge_bkl P Q A hP hQ hPs hQs (by rw [ha]; exact a0) (by rw [ha]; exact a1)
    (by rw [hb]; linarith) (by rw [hb]; linarith)
  rw [ha, hb] at this
  have e : bkl a (1 - a) = (2 * a - 1) * log (a / (1 - a)) := by
    unfold bkl
    have : (1 - a) / (1 - (1 - a)) = (a / (1 - a))⁻¹ := by
      rw [inv_div]; congr 1; ring
    rw [this, Real.log_inv]; ring
  linarith

end Arrow

end NPrime.EntropyTime

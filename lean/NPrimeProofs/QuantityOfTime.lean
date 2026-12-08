/-
# Quantity of time: the count of distinguishable instants

Paper: docs/paper/quantity-of-time/main.tex (flagship Q1) and the companion note
docs/paper/quantity-predictions/main.tex.

The quantity of time is `N_T = exp I(t; X_t)` with `t` uniform over the ticks of a history.
For a deterministic read-out `X_t = f t` the conditional entropy vanishes, so
`I(t; X_t) = H(X_t)`, the entropy of the push-forward of the uniform law. Formalised here:

* `NT_le_card_image`, `NT_le_card` (law L0): a read-out with at most `d` values
  tells at most `d` instants apart, however long the history;
* `NT_of_injective` and `record_clock_count` (law L2 at full strength, `p = 1`):
  a clock that writes a record at every tick tells all `n + 1` instants apart;
* `entropic_time_is_record_count`: for the entropic-time cavity, the record count satisfies
  `N_T − 1 = S / (k ln x)` with `S = k ln W = k n ln x`;
* `counter_le_ceiling` (law L1): if a current obeys `J²/D ≤ σ/k` (TUR) then its
  square-root count `√(J² T / 4πD)` is below `√(σ T / 4πk)`;
* `resonator_ratio`: for a thermally limited resonator clock, `(ω²/D_φ)/σ = 4 Q²`,
  i.e. it beats the counter ceiling by exactly `2Q`;
* `quantum_record_lower` (law L2, quantum, Rényi-2 form): the Page–Wootters record
  Gram sum obeys `Σ_{k,l ≤ N} q^{|k−l|} ≤ (N+1)(1+q)/(1−q)`, so the collision count
  `(N+1)² / Σ q^{|k−l|}` is at least `(N+1)(1−q)/(1+q) = (N+1)p/(2−p)`;
* `hubble_over_planck`: Planck times per de Sitter Hubble time `= √(S_dS/π)`.
-/
import Mathlib.Analysis.SpecialFunctions.Log.NegMulLog
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Analysis.Convex.Jensen
import NPrimeProofs.EntropicTime

namespace NPrime.QuantityOfTime

open Finset Real

variable {β : Type*} [DecidableEq β]

/-- Law of the read-out `f t` when `t` is uniform on `Fin m`. -/
noncomputable def pushProb {m : ℕ} (f : Fin m → β) (b : β) : ℝ :=
  ((univ.filter (fun t => f t = b)).card : ℝ) / m

/-- Entropy of the read-out (in nats). For a deterministic read-out this is `I(t; X_t)`. -/
noncomputable def readoutEntropy {m : ℕ} (f : Fin m → β) : ℝ :=
  ∑ b ∈ univ.image f, negMulLog (pushProb f b)

/-- Number of distinguishable instants, `N_T = exp I(t; X_t)`. -/
noncomputable def NT {m : ℕ} (f : Fin m → β) : ℝ := exp (readoutEntropy f)

lemma sum_pushProb {m : ℕ} (hm : 0 < m) (f : Fin m → β) :
    ∑ b ∈ univ.image f, pushProb f b = 1 := by
  unfold pushProb
  rw [← sum_div]
  have h : ∑ b ∈ univ.image f, ((univ.filter (fun t => f t = b)).card : ℝ) = m := by
    have := card_eq_sum_card_image f (univ : Finset (Fin m))
    rw [card_univ, Fintype.card_fin] at this
    exact_mod_cast this.symm
  rw [h]
  field_simp

lemma pushProb_nonneg {m : ℕ} (f : Fin m → β) (b : β) : 0 ≤ pushProb f b := by
  unfold pushProb; positivity

/-- **Law L0.** A read-out tells at most as many instants apart as it has values. -/
theorem NT_le_card_image {m : ℕ} (hm : 0 < m) (f : Fin m → β) :
    NT f ≤ (univ.image f).card := by
  set s := univ.image f
  have hs : 0 < s.card := by
    rw [Finset.card_pos]; exact ⟨f ⟨0, hm⟩, mem_image_of_mem f (mem_univ _)⟩
  have hsR : (0 : ℝ) < s.card := by exact_mod_cast hs
  -- Jensen with equal weights 1/|s|
  have hJ := Real.concaveOn_negMulLog.le_map_sum (t := s) (w := fun _ => (1 : ℝ) / s.card)
    (p := pushProb f) (fun _ _ => by positivity)
    (by rw [sum_const, nsmul_eq_mul]; field_simp)
    (fun b _ => Set.mem_Ici.mpr (pushProb_nonneg f b))
  simp only [smul_eq_mul] at hJ
  rw [← mul_sum, ← mul_sum, sum_pushProb hm f, mul_one] at hJ
  have hH : readoutEntropy f ≤ log s.card := by
    have h2 : negMulLog (1 / (s.card : ℝ)) = (1 / s.card) * log s.card := by
      rw [negMulLog, one_div, log_inv]; ring
    rw [h2] at hJ
    exact le_of_mul_le_mul_left hJ (by positivity)
  unfold NT
  calc exp (readoutEntropy f) ≤ exp (log s.card) := exp_le_exp.mpr hH
    _ = s.card := exp_log hsR

/-- **Law L0, finite memory.** A read-out with values in a type of size `d` has `N_T ≤ d`,
for every length `m` of history. -/
theorem NT_le_card [Fintype β] {m : ℕ} (hm : 0 < m) (f : Fin m → β) :
    NT f ≤ Fintype.card β :=
  (NT_le_card_image hm f).trans (by exact_mod_cast card_le_univ _)

/-- **Records at full strength.** An injective read-out tells all `m` instants apart. -/
theorem NT_of_injective {m : ℕ} (hm : 0 < m) {f : Fin m → β} (hf : Function.Injective f) :
    NT f = m := by
  have hp : ∀ b ∈ univ.image f, pushProb f b = 1 / m := by
    intro b hb
    obtain ⟨t, -, rfl⟩ := mem_image.mp hb
    unfold pushProb
    have : univ.filter (fun s => f s = f t) = {t} := by
      ext s; simp [hf.eq_iff]
    rw [this, card_singleton]; simp
  unfold NT readoutEntropy
  rw [sum_congr rfl (fun b hb => by rw [hp b hb]), sum_const, card_image_of_injective _ hf,
    card_univ, Fintype.card_fin, nsmul_eq_mul, negMulLog, one_div, log_inv]
  have hmR : (0 : ℝ) < m := by exact_mod_cast hm
  rw [show (m : ℝ) * (-(m : ℝ)⁻¹ * -log m) = log m by field_simp]
  exact exp_log hmR

/-- **Record clock.** Reading the record of a history of length `n` up to tick `t`
(`h.take t`, `t = 0..n`) distinguishes all `n + 1` instants. -/
theorem record_clock_count {α : Type*} [DecidableEq α] (h : List α) (n : ℕ)
    (hn : h.length = n) : NT (fun t : Fin (n + 1) => h.take t) = n + 1 := by
  have hinj : Function.Injective (fun t : Fin (n + 1) => h.take t) := by
    intro s t hst
    have := congrArg List.length hst
    simp only [List.length_take, hn] at this
    ext
    rw [min_eq_left (Nat.lt_succ_iff.mp s.2), min_eq_left (Nat.lt_succ_iff.mp t.2)] at this
    exact this
  rw [NT_of_injective (Nat.succ_pos n) hinj]; push_cast; ring

/-- **The entropic-time law is the record count.** In the cavity with `x + 1` places,
the record clock of any history of `n` jumps satisfies `N_T − 1 = S / (k ln x)`, where
`S = k ln W` is the Boltzmann entropy of the `W = x^n` histories. -/
theorem entropic_time_is_record_count (k : ℝ) (hk : k ≠ 0) (x n : ℕ) (hx : 2 ≤ x)
    (s : Fin (x + 1)) (h : List (Fin (x + 1)))
    (hh : h ∈ EntropicTime.histories x n s) :
    NT (fun t : Fin (n + 1) => h.take t) - 1 =
      k * Real.log ((EntropicTime.histories x n s).card) / (k * Real.log x) := by
  rw [record_clock_count h n (EntropicTime.mem_histories_length hh),
    EntropicTime.boltzmann_entropy]
  have hlx : Real.log x ≠ 0 := by
    have : (1 : ℝ) < x := by exact_mod_cast hx
    exact (Real.log_pos this).ne'
  field_simp; ring

/-- **Law L1, counter ceiling.** If the current obeys the thermodynamic uncertainty
relation `J²/D ≤ σ/k`, the counter's count `√(J² T/4πD)` is at most `√(σ T/4πk)`.
(The same algebra gives the kinetic ceiling with `σ/k` replaced by twice the activity rate.) -/
theorem counter_le_ceiling (J D σ k T : ℝ) (hD : 0 < D) (hk : 0 < k) (hT : 0 ≤ T)
    (tur : J ^ 2 / D ≤ σ / k) :
    sqrt (J ^ 2 * T / (4 * π * D)) ≤ sqrt (σ * T / (4 * π * k)) := by
  apply sqrt_le_sqrt
  have e1 : J ^ 2 * T / (4 * π * D) = (J ^ 2 / D) * (T / (4 * π)) := by
    ring
  have e2 : σ * T / (4 * π * k) = (σ / k) * (T / (4 * π)) := by
    ring
  rw [e1, e2]
  exact mul_le_mul_of_nonneg_right tur (by positivity)

/-- **Resonator clocks.** A self-sustained resonator of frequency `ω`, damping `γ = ω/Q`,
stored energy `E` and thermal energy `θ = k_B T` has phase diffusion `D_φ = γθ/(4E)` and
entropy production rate `σ = γE/θ` (in units of `k_B`). Then `(ω²/D_φ)/σ = 4 (ω/γ)² = 4Q²`,
so its count exceeds the counter ceiling `√(Σ/4π)` by exactly `2Q`. -/
theorem resonator_ratio (ω γ E θ : ℝ) (hγ : 0 < γ) (hE : 0 < E) (hθ : 0 < θ) :
    (ω ^ 2 / (γ * θ / (4 * E))) / (γ * E / θ) = 4 * (ω / γ) ^ 2 := by
  field_simp <;> ring

lemma sum_geom_le {q : ℝ} (hq0 : 0 ≤ q) (hq1 : q < 1) (s : Finset ℕ) :
    ∑ d ∈ s, q ^ d ≤ 1 / (1 - q) := by
  rw [one_div, ← tsum_geometric_of_lt_one hq0 hq1]
  exact (summable_geometric_of_lt_one hq0 hq1).sum_le_tsum s (fun i _ => pow_nonneg hq0 i)

/-- One row of the Page–Wootters record Gram sum is at most `(1+q)/(1−q)`. -/
lemma row_le {q : ℝ} (hq0 : 0 ≤ q) (hq1 : q < 1) (N k : ℕ) :
    ∑ l ∈ range (N + 1), q ^ ((k - l) + (l - k)) ≤ (1 + q) / (1 - q) := by
  rw [← sum_filter_add_sum_filter_not (range (N + 1)) (fun l => l ≤ k)]
  have h1 : ∑ l ∈ (range (N + 1)).filter (fun l => l ≤ k), q ^ ((k - l) + (l - k))
      ≤ 1 / (1 - q) := by
    have : ∑ l ∈ (range (N + 1)).filter (fun l => l ≤ k), q ^ ((k - l) + (l - k))
        = ∑ d ∈ ((range (N + 1)).filter (fun l => l ≤ k)).image (fun l => k - l), q ^ d := by
      rw [sum_image]
      · apply sum_congr rfl
        intro l hl
        rw [mem_filter] at hl
        rw [Nat.sub_eq_zero_of_le hl.2, add_zero]
      · intro a ha b hb hab
        simp only [coe_filter, Set.mem_setOf_eq, mem_range] at ha hb
        simp only at hab
        omega
    rw [this]; exact sum_geom_le hq0 hq1 _
  have h2 : ∑ l ∈ (range (N + 1)).filter (fun l => ¬ l ≤ k), q ^ ((k - l) + (l - k))
      ≤ q / (1 - q) := by
    have : ∑ l ∈ (range (N + 1)).filter (fun l => ¬ l ≤ k), q ^ ((k - l) + (l - k))
        = q * ∑ d ∈ ((range (N + 1)).filter (fun l => ¬ l ≤ k)).image (fun l => l - k - 1),
            q ^ d := by
      rw [sum_image, mul_sum]
      · apply sum_congr rfl
        intro l hl
        rw [mem_filter] at hl
        have : (k - l) + (l - k) = (l - k - 1) + 1 := by omega
        rw [this, pow_succ, mul_comm]
      · intro a ha b hb hab
        simp only [coe_filter, Set.mem_setOf_eq, mem_range] at ha hb
        simp only at hab
        omega
    rw [this, div_eq_mul_one_div]
    exact mul_le_mul_of_nonneg_left (sum_geom_le hq0 hq1 _) hq0
  calc _ ≤ 1 / (1 - q) + q / (1 - q) := add_le_add h1 h2
    _ = (1 + q) / (1 - q) := by rw [← add_div]

/-- **Quantum records, Rényi-2 form.** For record strength `p = 1 − q`, the Page–Wootters
Gram sum obeys `Σ_{k,l ≤ N} q^{|k−l|} ≤ (N+1)(1+q)/(1−q)`. -/
theorem gram_sum_le {q : ℝ} (hq0 : 0 ≤ q) (hq1 : q < 1) (N : ℕ) :
    ∑ k ∈ range (N + 1), ∑ l ∈ range (N + 1), q ^ ((k - l) + (l - k))
      ≤ (N + 1) * ((1 + q) / (1 - q)) := by
  calc _ ≤ ∑ _k ∈ range (N + 1), (1 + q) / (1 - q) := sum_le_sum (fun k _ => row_le hq0 hq1 N k)
    _ = _ := by rw [sum_const, card_range, nsmul_eq_mul]; push_cast; ring

/-- **Quantum record count is linear in `N`.** The collision (Rényi-2) count
`(N+1)² / Σ q^{|k−l|}` of the clock is at least `(N+1)(1−q)/(1+q)`; with `p = 1 − q`
this is `(N+1)p/(2−p)`. Since the von Neumann count `e^E` is at least the Rényi-2 count,
`e^E` grows at least linearly in the number of ticks for every record strength `p > 0`. -/
theorem quantum_record_lower {q : ℝ} (hq0 : 0 ≤ q) (hq1 : q < 1) (N : ℕ) :
    (N + 1) * ((1 - q) / (1 + q)) ≤
      ((N : ℝ) + 1) ^ 2 / ∑ k ∈ range (N + 1), ∑ l ∈ range (N + 1), q ^ ((k - l) + (l - k)) := by
  have hpos : 0 < ∑ k ∈ range (N + 1), ∑ l ∈ range (N + 1), q ^ ((k - l) + (l - k)) := by
    apply sum_pos _ ⟨0, mem_range.mpr (Nat.succ_pos N)⟩
    intro k _
    apply sum_pos' (fun l _ => pow_nonneg hq0 _)
    exact ⟨k, mem_range.mpr (by simp at *; omega), by simp⟩
  rw [le_div_iff₀ hpos]
  have hN : (0 : ℝ) < N + 1 := by positivity
  have h1q : 0 < 1 - q := by linarith
  have h1q' : 0 < 1 + q := by linarith
  calc (N + 1) * ((1 - q) / (1 + q)) * ∑ k ∈ range (N + 1), ∑ l ∈ range (N + 1),
        q ^ ((k - l) + (l - k))
      ≤ (N + 1) * ((1 - q) / (1 + q)) * ((N + 1) * ((1 + q) / (1 - q))) := by
        apply mul_le_mul_of_nonneg_left (gram_sum_le hq0 hq1 N)
        positivity
    _ = ((N : ℝ) + 1) ^ 2 := by field_simp

/-- **Cosmological remark.** With `H = c √(Λ/3)`, `t_P = L_P / c` and the Gibbons–Hawking
entropy `S = 3π / (Λ L_P²)`, the number of Planck times in a Hubble time is `√(S/π)`. -/
theorem hubble_over_planck (c Λ L : ℝ) (hc : 0 < c) (hΛ : 0 < Λ) (hL : 0 < L) :
    (1 / (c * sqrt (Λ / 3))) / (L / c) = sqrt ((3 * π / (Λ * L ^ 2)) / π) := by
  have hπ : π ≠ 0 := pi_ne_zero
  have h1 : (3 * π / (Λ * L ^ 2)) / π = 3 / (Λ * L ^ 2) := by field_simp
  rw [h1]
  have hs : 0 < sqrt (Λ / 3) := sqrt_pos.mpr (by positivity)
  rw [show (1 / (c * sqrt (Λ / 3))) / (L / c) = 1 / (L * sqrt (Λ / 3)) by
    field_simp]
  rw [eq_comm, sqrt_eq_iff_mul_self_eq (by positivity) (by positivity)]
  have hsq : sqrt (Λ / 3) * sqrt (Λ / 3) = Λ / 3 := mul_self_sqrt (by positivity)
  field_simp
  nlinarith [hsq]

end NPrime.QuantityOfTime

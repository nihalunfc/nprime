/-
# The quantity of time from mutual information: cavity, record limit and prime clock

Paper: docs/paper/quantity-of-time/main.tex (flagship paper Q1), Eqs. (NT), (records),
(etime), (primeclock) and Supplement S2.

The quantity of time of a history is `N_T = exp I(t; X_t)`, with `t` a uniformly chosen
moment and `X_t` what the system holds at that moment. Formalised here, for finite
histories:

* `mutualInfo`, `NT`: Shannon mutual information (in nats) of a finite joint law, and
  `N_T = exp I`.
* `mutualInfo_detJoint`: for a uniform moment and a deterministic readout, `I` is the
  entropy of the readout's cells, `ln M - (1/M) Σ g ln g` (cells of sizes `g`).
* `one_le_NT_det`, `NT_det_le_card`, `NT_det_le_card_values`: `1 ≤ N_T ≤ #instants` and
  `N_T ≤ d` if the readout takes at most `d` values (law L0, first part).
* `NT_comp_le`: reading less never tells more instants apart: `N_T(g ∘ f) ≤ N_T(f)`
  (the classical, deterministic case of the data-processing bound that Holevo's
  theorem extends to quantum measurements).
* `NT_det_injective`: if every instant leaves a different record, `N_T = #instants`.
* Cavity (`cavity_NT`, `entropic_time_eq_record_count`): in the cavity with `x + 1`
  places the record after `t` changes is the list of the first `t` places; so after `n`
  changes `N_T = n + 1` and `N_T - 1 = S / (k ln x)` with `S = k ln W`, `W = x^n`.
* Records (`recJoint`, `recJoint_one`, `recJoint_posterior`, `geometric_entropy`): the
  record clock with write probability `p`; at `p = 1` it is the deterministic clock with
  `N_T = N + 1`; given the last written register `l`, the moment `t` has weight
  `(1-p)^(t-l)`; the entropy of the limiting geometric posterior is exactly `h(p)/p`,
  the constant in `N_T → (N+1) e^{-h(p)/p}`.
* Primes (`prime_clock`, `primeCounting_eq_iff`, `prime_cell_card`): the integers read
  through `π` are a deterministic record clock; exactly
  `ln N_T = ln(N-2) - (1/(N-2)) Σ_cells g ln g`, and the cell of a prime `p` whose next
  prime is `q ≤ N` is the gap `[p, q)`, of size `q - p`.
-/
import Mathlib.Analysis.SpecialFunctions.Log.NegMulLog
import Mathlib.Analysis.SpecialFunctions.BinaryEntropy
import Mathlib.Analysis.SpecificLimits.Normed
import Mathlib.Analysis.Convex.Jensen
import Mathlib.NumberTheory.PrimeCounting
import NPrimeProofs.EntropicTime

namespace NPrime.TimeCount

open Finset Real

section General

variable {α β γ : Type*} [Fintype α] [Fintype β] [Fintype γ]

/-- Marginal law of the moment. -/
noncomputable def margT (P : α → β → ℝ) (a : α) : ℝ := ∑ b, P a b

/-- Marginal law of the readout. -/
noncomputable def margX (P : α → β → ℝ) (b : β) : ℝ := ∑ a, P a b

/-- Shannon mutual information, in nats, of a finite joint law `P(t, x)`
(terms with `P = 0` contribute `0`). -/
noncomputable def mutualInfo (P : α → β → ℝ) : ℝ :=
  ∑ a, ∑ b, P a b * log (P a b / (margT P a * margX P b))

/-- **Quantity of time**: the number of distinguishable instants, `N_T = e^{I(t;X_t)}`. -/
noncomputable def NT (P : α → β → ℝ) : ℝ := exp (mutualInfo P)

variable [DecidableEq β] [DecidableEq γ]

/-- Uniform moment `t`, deterministic readout `X_t = f t`. -/
noncomputable def detJoint (f : α → β) (a : α) (b : β) : ℝ :=
  if f a = b then ((Fintype.card α : ℝ))⁻¹ else 0

/-- The cell of a readout value: the instants that show it. -/
def cell (f : α → β) (b : β) : ℕ := (univ.filter (fun a => f a = b)).card

theorem margT_detJoint (f : α → β) (a : α) :
    margT (detJoint f) a = ((Fintype.card α : ℝ))⁻¹ := by
  simp [margT, detJoint]

theorem margX_detJoint (f : α → β) (b : β) :
    margX (detJoint f) b = (cell f b : ℝ) * ((Fintype.card α : ℝ))⁻¹ := by
  simp only [margX, detJoint, cell]
  rw [← Finset.sum_filter, sum_const, nsmul_eq_mul]

theorem one_le_cell (f : α → β) (a : α) : 1 ≤ cell f (f a) :=
  Finset.card_pos.mpr ⟨a, by simp⟩

theorem cell_le_card (f : α → β) (b : β) : cell f b ≤ Fintype.card α :=
  card_filter_le _ _

/-- Each instant contributes `ln(M / g)`, with `g` the size of its cell. -/
theorem mutualInfo_detJoint_eq_sum (f : α → β) :
    mutualInfo (detJoint f) =
      ((Fintype.card α : ℝ))⁻¹ * ∑ a, log ((Fintype.card α : ℝ) / cell f (f a)) := by
  rw [mutualInfo, mul_sum]
  refine sum_congr rfl fun a _ => ?_
  rw [sum_eq_single (f a)]
  · have hc : (0 : ℝ) < cell f (f a) := by exact_mod_cast one_le_cell f a
    have hm : (0 : ℝ) < Fintype.card α := by
      exact_mod_cast Fintype.card_pos_iff.mpr ⟨a⟩
    rw [margT_detJoint, margX_detJoint]
    simp only [detJoint, ite_true]
    congr 1
    congr 1
    field_simp
  · intro b _ hb
    simp [detJoint, Ne.symm hb]
  · simp

/-- **Deterministic clock.** With a uniform moment and a deterministic readout,
`I = ln M - (1/M) Σ_cells g ln g`. -/
theorem mutualInfo_detJoint [Nonempty α] (f : α → β) :
    mutualInfo (detJoint f) = log (Fintype.card α) -
      ((Fintype.card α : ℝ))⁻¹ * ∑ b, (cell f b : ℝ) * log (cell f b) := by
  have hm : (0 : ℝ) < Fintype.card α := by exact_mod_cast Fintype.card_pos
  rw [mutualInfo_detJoint_eq_sum]
  have key : ∑ a, log ((Fintype.card α : ℝ) / cell f (f a)) =
      (Fintype.card α : ℝ) * log (Fintype.card α) -
        ∑ b, (cell f b : ℝ) * log (cell f b) := by
    have h1 : ∀ a, log ((Fintype.card α : ℝ) / cell f (f a)) =
        log (Fintype.card α) - log (cell f (f a)) := by
      intro a
      have hc : (0 : ℝ) < cell f (f a) := by exact_mod_cast one_le_cell f a
      rw [log_div hm.ne' hc.ne']
    simp only [h1, sum_sub_distrib, sum_const, card_univ, nsmul_eq_mul]
    congr 1
    rw [← sum_fiberwise univ f (fun a => log (cell f (f a) : ℝ))]
    refine sum_congr rfl fun b _ => ?_
    rw [sum_congr rfl (g := fun _ => log (cell f b : ℝ))]
    · rw [sum_const, nsmul_eq_mul]; rfl
    · intro a ha
      rw [(mem_filter.mp ha).2]
  rw [key]
  field_simp

/-- `N_T ≥ 1`. -/
theorem one_le_NT_det (f : α → β) : 1 ≤ NT (detJoint f) := by
  rw [NT, mutualInfo_detJoint_eq_sum]
  apply one_le_exp
  apply mul_nonneg (inv_nonneg.mpr (Nat.cast_nonneg _))
  refine sum_nonneg fun a _ => log_nonneg ?_
  have hc : (0 : ℝ) < cell f (f a) := by exact_mod_cast one_le_cell f a
  rw [le_div_iff₀ hc, one_mul]
  exact_mod_cast cell_le_card f (f a)

/-- `N_T` never exceeds the number of instants. -/
theorem NT_det_le_card [Nonempty α] (f : α → β) : NT (detJoint f) ≤ Fintype.card α := by
  have hm : (0 : ℝ) < Fintype.card α := by exact_mod_cast Fintype.card_pos
  rw [NT, ← exp_log hm]
  apply exp_le_exp.mpr
  rw [mutualInfo_detJoint_eq_sum]
  calc ((Fintype.card α : ℝ))⁻¹ * ∑ a, log ((Fintype.card α : ℝ) / cell f (f a))
      ≤ ((Fintype.card α : ℝ))⁻¹ * ∑ _a : α, log (Fintype.card α : ℝ) := by
        apply mul_le_mul_of_nonneg_left _ (inv_nonneg.mpr hm.le)
        refine sum_le_sum fun a _ => ?_
        have hc : (1 : ℝ) ≤ cell f (f a) := by exact_mod_cast one_le_cell f a
        apply log_le_log (div_pos hm (by linarith))
        exact div_le_self hm.le hc
    _ = log (Fintype.card α) := by
        rw [sum_const, card_univ, nsmul_eq_mul]; field_simp

/-- **Law L0 (memory bound).** A readout with at most `d` values tells at most `d`
instants apart: `N_T ≤ d`. -/
theorem NT_det_le_card_values [Nonempty α] (f : α → β) :
    NT (detJoint f) ≤ Fintype.card β := by
  have hm : (0 : ℝ) < Fintype.card α := by exact_mod_cast Fintype.card_pos
  have : Nonempty β := ⟨f (Classical.arbitrary α)⟩
  have hd : (0 : ℝ) < Fintype.card β := by exact_mod_cast Fintype.card_pos
  -- Jensen for `x ln x` with equal weights `1/d` on the `d` cells.
  have hJ := (convexOn_mul_log).map_sum_le (t := (univ : Finset β))
    (w := fun _ => ((Fintype.card β : ℝ))⁻¹) (p := fun b => (cell f b : ℝ))
    (fun _ _ => inv_nonneg.mpr hd.le)
    (by rw [sum_const, card_univ, nsmul_eq_mul]; field_simp)
    (fun b _ => Set.mem_Ici.mpr (Nat.cast_nonneg _))
  have hsum : ∑ b, (cell f b : ℝ) = Fintype.card α := by
    have := card_eq_sum_card_fiberwise (f := f) (s := univ) (t := univ)
      (fun _ _ => mem_univ _)
    simp only [card_univ] at this
    rw [this]; push_cast; rfl
  simp only [smul_eq_mul] at hJ
  rw [← mul_sum, ← mul_sum, hsum] at hJ
  -- hJ : (M/d) ln (M/d) ≤ (1/d) Σ g ln g
  rw [NT, mutualInfo_detJoint, ← exp_log hd]
  apply exp_le_exp.mpr
  have h2 : (Fintype.card α : ℝ) * log ((Fintype.card β : ℝ)⁻¹ * Fintype.card α) ≤
      ∑ b, (cell f b : ℝ) * log (cell f b) := by
    calc (Fintype.card α : ℝ) * log ((Fintype.card β : ℝ)⁻¹ * Fintype.card α)
        = (Fintype.card β : ℝ) * ((Fintype.card β : ℝ)⁻¹ * Fintype.card α *
            log ((Fintype.card β : ℝ)⁻¹ * Fintype.card α)) := by
          rw [← mul_assoc, ← mul_assoc, mul_inv_cancel₀ hd.ne', one_mul]
      _ ≤ (Fintype.card β : ℝ) * ((Fintype.card β : ℝ)⁻¹ *
            ∑ b, (cell f b : ℝ) * log (cell f b)) := mul_le_mul_of_nonneg_left hJ hd.le
      _ = ∑ b, (cell f b : ℝ) * log (cell f b) := by
          rw [← mul_assoc, mul_inv_cancel₀ hd.ne', one_mul]
  rw [log_mul (inv_ne_zero hd.ne') hm.ne', log_inv] at h2
  have h3 : log (Fintype.card α) - log (Fintype.card β) ≤
      ((Fintype.card α : ℝ))⁻¹ * ∑ b, (cell f b : ℝ) * log (cell f b) := by
    rw [le_inv_mul_iff₀ hm]; linarith
  linarith

/-- **Reading less never tells more.** For any coarse-graining `g` of the readout,
`N_T(g ∘ f) ≤ N_T(f)`. -/
theorem NT_comp_le (f : α → β) (g : β → γ) : NT (detJoint (g ∘ f)) ≤ NT (detJoint f) := by
  rw [NT, NT, exp_le_exp, mutualInfo_detJoint_eq_sum, mutualInfo_detJoint_eq_sum]
  rcases isEmpty_or_nonempty α with hα | hα
  · simp
  have hm : (0 : ℝ) < Fintype.card α := by exact_mod_cast Fintype.card_pos
  apply mul_le_mul_of_nonneg_left _ (inv_nonneg.mpr hm.le)
  refine sum_le_sum fun a _ => ?_
  have hc : (0 : ℝ) < cell f (f a) := by exact_mod_cast one_le_cell f a
  have hc' : (0 : ℝ) < cell (g ∘ f) ((g ∘ f) a) := by exact_mod_cast one_le_cell (g ∘ f) a
  apply log_le_log (div_pos hm hc')
  apply div_le_div_of_nonneg_left hm.le hc
  have : cell f (f a) ≤ cell (g ∘ f) ((g ∘ f) a) := by
    apply card_le_card
    intro a' ha'
    simp only [mem_filter, mem_univ, true_and, Function.comp] at ha' ⊢
    rw [ha']
  exact_mod_cast this

/-- **Every instant recorded.** If the readout is injective, `N_T` is the number of
instants. -/
theorem NT_det_injective [Nonempty α] (f : α → β) (hf : Function.Injective f) :
    NT (detJoint f) = Fintype.card α := by
  have hm : (0 : ℝ) < Fintype.card α := by exact_mod_cast Fintype.card_pos
  rw [NT, mutualInfo_detJoint_eq_sum]
  have : ∀ a, cell f (f a) = 1 := by
    intro a
    rw [cell, card_eq_one]
    refine ⟨a, ?_⟩
    ext a'
    simp only [mem_filter, mem_univ, true_and, mem_singleton]
    exact ⟨fun h => hf h, fun h => h ▸ rfl⟩
  simp only [this, Nat.cast_one, div_one, sum_const, card_univ, nsmul_eq_mul]
  rw [← mul_assoc, inv_mul_cancel₀ hm.ne', one_mul, exp_log hm]

end General

/-! ## The entropic-time cavity -/

section Cavity

open NPrime.EntropicTime

/-- The record the cavity holds after `t` changes: the first `t` places of its history
`h` (as a value among the prefixes of `h`). -/
def cavityRecord {x n : ℕ} (h : List (Fin (x + 1))) (t : Fin (n + 1)) :
    {l // l ∈ (univ : Finset (Fin (n + 1))).image (fun t : Fin (n + 1) => h.take (t : ℕ))} :=
  ⟨h.take (t : ℕ), mem_image_of_mem _ (mem_univ t)⟩

theorem cavityRecord_injective {x n : ℕ} (h : List (Fin (x + 1))) (hl : h.length = n) :
    Function.Injective (cavityRecord (n := n) h) := by
  intro t t' htt
  have := congrArg (fun r => r.1.length) htt
  simp only [cavityRecord, List.length_take, hl] at this
  have ht : (t : ℕ) ≤ n := Nat.lt_succ_iff.mp t.2
  have ht' : (t' : ℕ) ≤ n := Nat.lt_succ_iff.mp t'.2
  rw [min_eq_left ht, min_eq_left ht'] at this
  exact Fin.ext this

/-- **Cavity clock.** After `n` changes the cavity distinguishes exactly `n + 1`
instants. -/
theorem cavity_NT {x n : ℕ} {s : Fin (x + 1)} {h : List (Fin (x + 1))}
    (hh : h ∈ histories x n s) : NT (detJoint (cavityRecord (n := n) h)) = n + 1 := by
  rw [NT_det_injective _ (cavityRecord_injective h (mem_histories_length hh))]
  simp

/-- **The entropic-time law is the record count.** With `S = k ln W` the entropy of
the `W = x^n` histories, `N_T - 1 = S / (k ln x)`. -/
theorem entropic_time_eq_record_count {x n : ℕ} (k : ℝ) (hk : k ≠ 0) (hx : 2 ≤ x)
    {s : Fin (x + 1)} {h : List (Fin (x + 1))} (hh : h ∈ histories x n s) :
    NT (detJoint (cavityRecord (n := n) h)) - 1 =
      k * log ((histories x n s).card) / (k * log x) := by
  have hlx : log (x : ℝ) ≠ 0 := by
    have : (1 : ℝ) < x := by exact_mod_cast hx
    exact (log_pos this).ne'
  rw [cavity_NT hh, boltzmann_entropy]
  field_simp
  ring

end Cavity

/-! ## Record clocks with write probability `p` -/

section Records

/-- Joint law of the moment `t ∈ {0,…,N}` and the last written register `l`
(`l = 0`: none written) when each tick `k ≤ t` writes a record with probability `p`. -/
noncomputable def recJoint (N : ℕ) (p : ℝ) (t l : Fin (N + 1)) : ℝ :=
  ((N : ℝ) + 1)⁻¹ *
    (if (l : ℕ) = 0 then (1 - p) ^ (t : ℕ)
      else if (l : ℕ) ≤ t then p * (1 - p) ^ ((t : ℕ) - l) else 0)

/-- **Full-strength records (`p = 1`).** Every tick is recorded: the record clock is the
deterministic clock `l = t`. -/
theorem recJoint_one (N : ℕ) : recJoint N 1 = detJoint id := by
  funext t l
  simp only [recJoint, detJoint, id, Fintype.card_fin, sub_self, one_mul]
  push_cast
  by_cases h0 : (l : ℕ) = 0
  · simp only [h0, ite_true]
    by_cases ht : (t : ℕ) = 0
    · have : t = l := Fin.ext (by omega)
      subst this
      simp [ht]
    · have : t ≠ l := fun e => ht (by rw [e]; exact h0)
      simp [zero_pow ht, this]
  · simp only [h0, ite_false]
    by_cases hlt : (l : ℕ) ≤ t
    · simp only [hlt, ite_true]
      by_cases he : (t : ℕ) = l
      · have : t = l := Fin.ext he
        simp [this]
      · have : t ≠ l := fun e => he (by rw [e])
        have : (t : ℕ) - l ≠ 0 := by omega
        simp [zero_pow this, *]
    · have : t ≠ l := fun e => hlt (by rw [e])
      simp [hlt, this]

/-- With every tick recorded the clock tells all `N + 1` instants apart. -/
theorem NT_recJoint_one (N : ℕ) : NT (recJoint N 1) = N + 1 := by
  rw [recJoint_one, NT_det_injective _ Function.injective_id]
  simp

/-- **Posterior given the last record.** If the last written register is `l ≥ 1`, the
moment `t` has weight `(1-p)^(t-l)` on `{l,…,N}`: a truncated geometric law. -/
theorem recJoint_posterior (N : ℕ) (p : ℝ) (t l : Fin (N + 1)) (hl : (l : ℕ) ≠ 0)
    (hlt : (l : ℕ) ≤ t) :
    recJoint N p t l = ((N : ℝ) + 1)⁻¹ * p * (1 - p) ^ ((t : ℕ) - l) := by
  simp [recJoint, hl, hlt, mul_assoc]

/-- **The record constant.** The geometric posterior `p(1-p)^j` has entropy exactly
`h(p)/p` nats, which gives `N_T → (N+1) e^{-h(p)/p}`. -/
theorem geometric_entropy {p : ℝ} (hp0 : 0 < p) (hp1 : p < 1) :
    HasSum (fun j : ℕ => -(p * (1 - p) ^ j * log (p * (1 - p) ^ j)))
      (binEntropy p / p) := by
  set r := 1 - p with hr
  have hr0 : 0 < r := by rw [hr]; linarith
  have hr1 : r < 1 := by rw [hr]; linarith
  have hA := (hasSum_geometric_of_lt_one hr0.le hr1).mul_left (-(p * log p))
  have hB := (hasSum_coe_mul_geometric_of_norm_lt_one
    (show ‖r‖ < 1 by rw [Real.norm_eq_abs, abs_of_pos hr0]; exact hr1)).mul_left
      (-(p * log r))
  have hsum := hA.add hB
  convert hsum using 1
  · funext j
    rw [log_mul hp0.ne' (pow_pos hr0 j).ne', log_pow]
    ring
  · have h1r : 1 - r = p := by rw [hr]; ring
    rw [h1r, binEntropy, log_inv, log_inv, ← hr]
    field_simp

end Records

/-! ## The primes as a deterministic record clock -/

section Primes

open Nat

theorem primeCounting_succ (n : ℕ) :
    primeCounting (n + 1) = primeCounting n + if (n + 1).Prime then 1 else 0 := by
  simp only [primeCounting, primeCounting', count_succ]

theorem primeCounting_lt (N : ℕ) (t : ℕ) (ht : t < N) : primeCounting t < N + 1 := by
  have : primeCounting t ≤ t + 1 := by
    simp only [primeCounting, primeCounting']; exact count_le _
  omega

/-- The prime clock on the moments `t ∈ [2, N)`: the readout is `π(t)`. -/
def primeReadout (N : ℕ) (t : Finset.Ico 2 N) : Fin (N + 1) :=
  ⟨primeCounting t, primeCounting_lt N t (Finset.mem_Ico.mp t.2).2⟩

/-- **Prime clock, exact identity.** With `t` uniform on the `N - 2` integers of
`[2, N)` and the primes up to `t` as records,
`ln N_T = ln(N-2) - (1/(N-2)) Σ_cells g ln g`. -/
theorem prime_clock (N : ℕ) (hN : 3 ≤ N) :
    Real.log (NT (detJoint (primeReadout N))) = Real.log ((N : ℝ) - 2) -
      ((N : ℝ) - 2)⁻¹ * ∑ b, (cell (primeReadout N) b : ℝ) *
        Real.log (cell (primeReadout N) b) := by
  have hne : Nonempty (Finset.Ico 2 N) := ⟨⟨2, Finset.mem_Ico.mpr ⟨le_rfl, by omega⟩⟩⟩
  have hc : (Fintype.card (Finset.Ico 2 N) : ℝ) = (N : ℝ) - 2 := by
    rw [Fintype.card_coe, Nat.card_Ico]; push_cast [show 2 ≤ N by omega]; ring
  rw [NT, log_exp, mutualInfo_detJoint, hc]

/-- Between consecutive primes `π` is constant, and it changes at each prime. -/
theorem primeCounting_eq_iff {p q : ℕ} (hp : p.Prime) (hq : q.Prime) (hpq : p < q)
    (hgap : ∀ r, p < r → r < q → ¬ r.Prime) (t : ℕ) :
    primeCounting t = primeCounting p ↔ p ≤ t ∧ t < q := by
  have flat : ∀ d, p + d < q → primeCounting (p + d) = primeCounting p := by
    intro d
    induction d with
    | zero => intro _; rfl
    | succ d ih =>
      intro hd
      rw [← add_assoc, primeCounting_succ, ih (by omega),
        if_neg (hgap (p + d + 1) (by omega) (by omega))]
      rfl
  have jump : ∀ m, m.Prime → primeCounting m = primeCounting (m - 1) + 1 := by
    intro m hm
    obtain ⟨k, rfl⟩ : ∃ k, m = k + 1 := ⟨m - 1, by have := hm.two_le; omega⟩
    rw [primeCounting_succ, if_pos hm]; rfl
  constructor
  · intro h
    by_contra hc
    rcases not_and_or.mp hc with h1 | h1
    · have : primeCounting t ≤ primeCounting (p - 1) := monotone_primeCounting (by omega)
      have := jump p hp
      omega
    · have h2 : primeCounting q ≤ primeCounting t := monotone_primeCounting (by omega)
      have h3 : primeCounting p ≤ primeCounting (q - 1) := monotone_primeCounting (by omega)
      have := jump q hq
      omega
  · rintro ⟨h1, h2⟩
    obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le h1
    exact flat d h2

/-- **Cells are prime gaps.** The cell of a prime `p ≥ 2` whose next prime is `q ≤ N`
is the gap `[p, q)`, of size `g = q - p`. -/
theorem prime_cell_card (N : ℕ) {p q : ℕ} (hp : p.Prime) (hq : q.Prime) (hpq : p < q)
    (hgap : ∀ r, p < r → r < q → ¬ r.Prime) (hqN : q ≤ N) :
    cell (primeReadout N) ⟨primeCounting p, primeCounting_lt N p (by omega)⟩ = q - p := by
  rw [cell, ← Nat.card_Ico p q]
  have hp2 := hp.two_le
  apply Finset.card_bij (fun (t : Finset.Ico 2 N) _ => (t : ℕ))
  · intro t ht
    simp only [mem_filter, mem_univ, true_and, primeReadout, Fin.mk.injEq] at ht
    exact Finset.mem_Ico.mpr ((primeCounting_eq_iff hp hq hpq hgap t).mp ht)
  · intro a _ b _ h; exact Subtype.ext h
  · intro t ht
    have ht' := Finset.mem_Ico.mp ht
    refine ⟨⟨t, Finset.mem_Ico.mpr ⟨by omega, by omega⟩⟩, ?_, rfl⟩
    simp only [mem_filter, mem_univ, true_and, primeReadout, Fin.mk.injEq]
    exact (primeCounting_eq_iff hp hq hpq hgap t).mpr ht'

end Primes

end NPrime.TimeCount

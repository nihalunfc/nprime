/-
# Entropic time: the history-count identity `S = k n ln x`

Paper: docs/paper/entropic-time/main.tex, Eq. (SCn).
Study: docs/research/ENTROPIC_TIME.md, docs/research/TIME_ENTROPY.md.

A particle sits in a closed cavity with `x + 1` places and at each tick jumps to one
of the **other** `x` places. Formalised here:

* `card_histories`: from any starting place there are exactly `x^n` jump histories
  of length `n` (the combinatorial content of `W = x^n`);
* `boltzmann_entropy`: `k ln W = k n ln x` (`S = C n` with `C = k ln x`);
* `shannon_entropy_uniform`: the Shannon (Gibbs) entropy `−k Σ P ln P` of the
  uniform distribution on the `x^n` histories is also `k n ln x`.
-/
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic

namespace NPrime.EntropicTime

open Finset

/-- All jump histories of length `n` starting from place `s` in a cavity with
`x + 1` places: each entry is the next place, which differs from the current one. -/
def histories (x : ℕ) : ℕ → Fin (x + 1) → Finset (List (Fin (x + 1)))
  | 0, _ => {[]}
  | n + 1, s => (univ.filter (· ≠ s)).biUnion (fun t => (histories x n t).image (t :: ·))

/-- Every history is a list of length `n` whose consecutive places differ. -/
theorem mem_histories_length {x n : ℕ} {s : Fin (x + 1)} {h : List (Fin (x + 1))}
    (hh : h ∈ histories x n s) : h.length = n := by
  induction n generalizing s h with
  | zero => simp [histories] at hh; simp [hh]
  | succ n ih =>
    simp only [histories, mem_biUnion, mem_filter, mem_univ, true_and, mem_image] at hh
    obtain ⟨t, -, l, hl, rfl⟩ := hh
    simp [ih hl]

/-- **`W = x^n`**: there are exactly `x^n` histories of `n` jumps. -/
theorem card_histories (x n : ℕ) (s : Fin (x + 1)) : (histories x n s).card = x ^ n := by
  induction n generalizing s with
  | zero => simp [histories]
  | succ n ih =>
    simp only [histories]
    rw [card_biUnion]
    · rw [sum_congr rfl (g := fun _ => x ^ n)]
      · rw [sum_const, smul_eq_mul, pow_succ, mul_comm]
        congr 1
        rw [filter_ne' univ s, card_erase_of_mem (mem_univ s), card_univ, Fintype.card_fin]
        simp
      · intro t _
        rw [card_image_of_injective _ (List.cons_injective), ih]
    · intro t _ u _ htu
      rw [Function.onFun, disjoint_left]
      intro l hl hl'
      simp only [mem_image] at hl hl'
      obtain ⟨a, -, rfl⟩ := hl
      obtain ⟨b, -, hb⟩ := hl'
      exact htu (List.cons_eq_cons.mp hb).1.symm

/-- **Boltzmann form.** `S = k ln W = k n ln x`. -/
theorem boltzmann_entropy (k : ℝ) (x n : ℕ) (s : Fin (x + 1)) :
    k * Real.log ((histories x n s).card) = k * n * Real.log x := by
  rw [card_histories]; push_cast; rw [Real.log_pow]; ring

/-- **Shannon form.** The uniform distribution on the histories has entropy
`−k Σ P ln P = k n ln x`. -/
theorem shannon_entropy_uniform (k : ℝ) (x n : ℕ) (hx : 0 < x) (s : Fin (x + 1)) :
    -k * ∑ _h ∈ histories x n s,
        (1 / (x : ℝ) ^ n) * Real.log (1 / (x : ℝ) ^ n) = k * n * Real.log x := by
  rw [sum_const, card_histories, nsmul_eq_mul]
  have hx' : (x : ℝ) ^ n ≠ 0 := by positivity
  push_cast
  rw [one_div, Real.log_inv, Real.log_pow]
  field_simp

end NPrime.EntropicTime

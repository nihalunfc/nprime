/-
# Chakravala v1.3: the counting core of the palindrome proof

Paper: docs/paper/chakravala/main.tex, Theorem "Middle of the cycle" (v1.3 proof).

The v1.3 proof has three inputs:
1. the classical palindrome of the continued fraction of `√d`: the partial quotients
   `a₁ … a_{R−1}` read the same backwards (Lagrange/Legendre; not in Mathlib);
2. the paper's Proposition "sing": the chakravala is the nearest-square
   singularisation of the continued fraction, and the number of indices it removes
   from a maximal run of ones depends only on the run's length (some function `f`);
3. for the primes in question the middle quotient `a_{R/2}` is not `1`.

From these the proof is pure counting, and that counting is formalised here, for an
arbitrary removal rule `f`:

* `S_append_cons`: a quotient `c ≠ 1` cuts the list, so removals add up across it;
* `S_reverse`: the removal count of a list equals that of its reverse;
* `S_palindrome`: for `L ++ c :: reverse L` with `c ≠ 1`, the count is `2 · S(L)`:
  exactly half of the removed indices lie on each side of the centre;
* `chakravala_length_even`: so `S` is even, and if `R` is even then `C = R − S` is even.

Inputs 1 and 2 enter as the shape of the list and the function `f`; they are cited,
not formalised.
-/
import Mathlib.Tactic

namespace NPrime.ChakravalaPalindrome

/-- Removal count. `S f r l`: scan `l` with a current run of `r` ones; each maximal run
of ones of length `n` contributes `f n` (a run of length `0` between two non-ones
contributes `f 0`, which may be taken `= 0`). -/
def S (f : ℕ → ℕ) : ℕ → List ℕ → ℕ
  | r, [] => f r
  | r, a :: l => if a = 1 then S f (r + 1) l else f r + S f 0 l

theorem S_append_cons (f : ℕ → ℕ) {c : ℕ} (hc : c ≠ 1) (M : List ℕ) :
    ∀ (L : List ℕ) (r : ℕ), S f r (L ++ c :: M) = S f r L + S f 0 M := by
  intro L
  induction L with
  | nil => intro r; simp [S, hc]
  | cons a L ih =>
    intro r
    by_cases ha : a = 1
    · simp [S, ha, ih]
    · simp [S, ha, ih, add_assoc]

theorem S_replicate (f : ℕ → ℕ) (n : ℕ) :
    ∀ r, S f r (List.replicate n 1) = f (r + n) := by
  induction n with
  | zero => intro r; simp [S]
  | succ n ih => intro r; simp [List.replicate_succ, S, ih]; ring_nf

/-- The removal count does not depend on the reading direction. -/
theorem S_reverse (f : ℕ → ℕ) : ∀ l : List ℕ, S f 0 l.reverse = S f 0 l := by
  intro l
  induction' h : l.length using Nat.strong_induction_on with n ih generalizing l
  by_cases hall : ∀ x ∈ l, x = 1
  · have : l = List.replicate l.length 1 := List.eq_replicate_iff.mpr ⟨rfl, hall⟩
    rw [this, List.reverse_replicate]
  · push Not at hall
    obtain ⟨c, hcl, hc⟩ := hall
    obtain ⟨s, t, rfl⟩ := List.append_of_mem hcl
    have hs : s.length < n := by
      rw [← h]; simp only [List.length_append, List.length_cons]; omega
    have ht : t.length < n := by
      rw [← h]; simp only [List.length_append, List.length_cons]; omega
    rw [List.reverse_append, List.reverse_cons, List.append_assoc, List.singleton_append,
      S_append_cons f hc, S_append_cons f hc, ih _ hs s rfl, ih _ ht t rfl, add_comm]

/-- **Halves.** For a palindrome `L ++ c :: reverse L` whose middle quotient is not `1`,
the chakravala removes exactly as many indices on each side of the centre. -/
theorem S_palindrome (f : ℕ → ℕ) {c : ℕ} (hc : c ≠ 1) (L : List ℕ) :
    S f 0 (L ++ c :: L.reverse) = 2 * S f 0 L := by
  rw [S_append_cons f hc, S_reverse]; ring

/-- **Parity.** `S` is even, and with `R` even the chakravala length `C = R − S` is even,
so the centre `R/2 − 1` is a kept index and the cycle has a middle element. -/
theorem chakravala_length_even (f : ℕ → ℕ) {c : ℕ} (hc : c ≠ 1) (L : List ℕ) {R : ℕ}
    (hR : Even R) : Even (S f 0 (L ++ c :: L.reverse)) ∧
      Even (R - S f 0 (L ++ c :: L.reverse)) := by
  rw [S_palindrome f hc]
  refine ⟨even_two_mul _, ?_⟩
  obtain ⟨a, rfl⟩ := hR
  exact ⟨a - S f 0 L, by omega⟩

end NPrime.ChakravalaPalindrome

# Collatz as an emergent system

N Prime study C, 7 December 2026. Nihal Vellaramkallingal Sulaiman, Independent Researcher.
Code: `nprime collatz --out DIR` (`nprime/collatz.py`, figures `nprime/collatz_figs.py`). Full run about
5 minutes on 4 cores; `--quick` about 10 seconds (in CI). Numbers:
[`docs/results/collatz/summary.json`](../results/collatz/summary.json) (verdicts) and
[`raw.json`](../results/collatz/raw.json) (everything; rebuild figures with `nprime collatz --raw raw.json`).
Tests were fixed in advance: [`COLLATZ_PREREG.md`](COLLATZ_PREREG.md) (three timestamped commits, before each run).

**No proof of the Collatz conjecture is attempted or claimed.** The conjecture is verified to 2^71
(Barina 2025) and Tao (2019) proved that almost all orbits attain almost bounded values. This study
treats the map as a dynamical system with a control knob, and asks where its behaviour changes.

## The knob: one family that contains 3x+1, 5x+1 and 7x+1

For odd n, (3n+1)/2 = ⌈3n/2⌉. So the shortcut Collatz map is the member θ = 3/2 of

    T_θ(n) = n/2 if n is even,   ⌈θ·n⌉ if n is odd.

θ = 5/2 is the 5x+1 map, θ = 7/2 the 7x+1 map. All runs use θ = p/q exactly (q = 4096 or 2^20,
p odd), so every step is integer arithmetic. The standard random-walk heuristic (Lagarias–Weiss 1992,
Kontorovich–Lagarias 2009) turns log T_θ^k(n) into a walk with steps +ln θ or −ln 2, each with
probability ½: drift μ(θ) = ½ ln(θ/2), which changes sign at **θ_c = 2**.

![Orbits of 27 under four multipliers](../figures/collatz/k01_orbits.jpg)

## Results

| Test | Result | Verdict | Label |
|---|---|---|---|
| C1 mean steps to 1, every n < 10⁹ | slope 6.966 per unit ln n vs 2/ln(4/3) = 6.952 (+0.2%) | pass | Model, known |
| C2 spread | variance/ln n = 94.4 vs 101.4 (−7%), rising toward it with n | pass | Model, known |
| C3 parity entropy, whole orbits | 0.954 bit/step at k = 12 | **fail** | Measured |
| C3′ parity entropy above 976,562 | 0.9967 bit/step at k = 12 | pass | Measured |
| C4 what the low binary digits know | R²(k) linear, slope 0.00791 vs model 0.00735 (+8%) | pass | Model (new check) |
| F1 steps to come down, θ in (1, 1.9] | median error −0.7%; 79% of 127 values within 5% (needed 90%) | **fail** | Model, finite-size |
| F2 2-cycles n → 2n → n | exactly the odd n < 1/(2−θ), at all 140 θ | pass | Proven (elementary) |
| F3 escape above θ_c | P(orbit from n ever comes down) ≈ c·n^−r(θ), r the Lundberg root; 90% of 41 θ within 15%; 5x+1: 0.354 vs 0.349; 7x+1: 0.623 vs 0.626 | pass | Model; at θ = 5/2, 1 − r = η₅ of Kontorovich–Lagarias |
| R0 cycle bound | 1,378 cycles, 0 violations of θ^a < 2^L and m < 1/(2^(L/a) − θ) | pass | Proven (elementary) |
| R1 cycle resonances | count of (a, L)-cycles ∝ δ^−1 below 2^(L/a): slopes −0.99, −1.09, −0.80, −1.04, −0.90 | pass (4 of 5) | Measured, candidate-new |
| R2 just above 2^(L/a) | 0 cycles of that type | pass | Proven (by R0) |
| R3 loop law, 17 resonances below 2 (12 new, fixed in advance) | slopes −0.94 to −1.12, all 17 within 15% of −1 | pass | Measured |
| R4 loop law, 4 resonances above 2 | slopes −0.96 to −1.00, 4 of 4 | pass | Measured |
| R5 bound and one-sidedness, addendum C | 144,589 loops, 0 violations, 0 loops just above any resonance | pass | Proven (code check) |
| G1 traffic through node m ∝ N/m, single nodes | slope −0.71 | **fail** | Measured |
| G1′ same, bin averages | slope −1.053 (needed within 5%) | **fail (marginal)** | Measured |
| G3 highway tail exponent κ = 2 | 1.65 on m in [10³, 10⁵] | **fail** | Model; follow-up drifts to 1.95–2.1 at m ~ 10⁵–10⁶ |
| P1 do primes fly differently? | primes minus odd composites, size- and residue-matched: +0.005 steps (z = 0.8) | null, as expected | Measured |
| A1 cycles of 3x+b, b < 1000 | prime b: 4.6 cycles, composite b: 12.0; primitive cycles: 3.6 vs 3.8 | explained (divisors) | Measured |

### 1. The known part, verified at scale (C1, C2)

Every n below 10⁹ was run to 1 (13.5 s with a memo table). The mean number of shortcut steps grows as
6.966 ln n against the model's 2/ln(4/3) = 6.952, and the spread is a bell curve whose variance per
unit ln n (94.4) creeps up toward the first-passage value (½ ln 3)²/|μ|³ = 101.4. The longest orbit
below 10⁹ starts at 670,617,279 (616 shortcut steps, the known record). This part is not new; it
checks the code against Borovkov–Pfeifer and Kontorovich–Lagarias.

![Steps to reach 1](../figures/collatz/k02_stopping.jpg)

### 2. One model predicts the whole family, on both sides of θ = 2 (F1, F3)

Below θ = 2 orbits come down, and the steps needed per factor e of the start follow 2/ln(2/θ),
diverging at θ_c like 1/|θ − 2| (critical slowing down). Above θ = 2 most orbits escape, and the
share that ever comes back to the small numbers falls as a power of the start, n^−r, where r solves
½θ^−r + ½·2^r = 1 (the Cramér–Lundberg root of the walk). For 5x+1 this gives 1 − r = 0.6505,
which is exactly the exponent η₅ that Kontorovich and Lagarias derived for 5x+1 by a different route
(the inverse-tree branching walk); the family view extends it to every θ > 2 and the measurements
confirm it across the range. F1 failed its own 90% bar: the errors sit at two resonant multipliers (1.188, 1.413, see section 3) and at θ > 1.59, growing toward 2,
where 2 million starts are not enough (the orbits get long) and resonant cycles (section 3) stop some
orbits early.

A consequence of the model, not separately tested: just above the threshold, r ≈ 2ε/(ln 4)², so the
size at which escape becomes typical grows like exp(c/ε), an essential singularity rather than the
power law N\* ~ ε^−ν̄ of the emergence study (/n-prime/emergence/).

![The family: model vs measurement](../figures/collatz/k03_family.jpg)

![Escape above the threshold](../figures/collatz/k04_fall.jpg)

### 3. Where cycles are born: resonances at 2^(L/a) (F2, F4, R0–R2) — flagged

The full run showed that cycles are rare (0 to 3 non-trivial cycles for most θ) except at a few
multipliers: 66 at θ = 1.41284, 18 at 1.2585, 11 at 1.1882, 8 at 1.5813. These sit just below
√2, ∛2, 2^(1/4) and 2^(2/3). The reason is elementary. A cycle with a odd steps and L halvings
multiplies by θ at each odd step plus a rounding gain, and halves L times, so

    θ^a < 2^L        and        smallest odd member  m < 1 / (2^(L/a) − θ).

So every number 2^(L/a) is a birth point for one family of cycles: none exist just above it, and
below it their allowed size grows as 1/δ, δ = 2^(L/a) − θ. The 2-cycle law n < 1/(2 − θ) (F2) is the
case a = L = 1, and for θ = 3/2 the same inequality is the classical cycle constraint used in the
3x+1 literature (Steiner 1977, Eliahou 1993, Simons–de Weger 2005). The new measurement (R1, fixed
in advance after the discovery) is that the number of cycles actually present also grows like 1/δ,
for five different resonances (slopes −0.80 to −1.09), with a constant C(a, L) that falls with a.
Picture: a dense set of thresholds, each with a one-sided divergence, like the tongues of a circle map.
Label: measured; the 1/δ count law is candidate-new (not found in a quick literature search) and
unproven beyond the upper bound.

![Cycles against θ](../figures/collatz/k05_cycles.jpg)

![Resonance law](../figures/collatz/k09_resonance.jpg)

**More tests (addendum C, fixed before measuring).** All 17 resonances 2^(L/a) with 1 ≤ L < a ≤ 7 (12 never
measured before) and four above the tipping point (2^(4/3), 2^(3/2), 2^(5/3), 4), each at δ from 10⁻⁵ to
10⁻² on both sides, with every start below 10⁶. Because the theorem puts every such loop's smallest odd member
below 1/δ, these counts are complete, not samples. All 21 fitted exponents lie between 0.94 and 1.12 (pass bar:
within 15% of 1 for 80% of pairs; met 21 of 21), including the four above θ = 2, where most orbits escape:
loops are still born at the resonances there. 144,589 loops were classified, none breaks the bound, and none
appears just above a resonance. The constant C(a, L) = count × δ falls quickly with the loop length a
(0.5 for a = 1, about 0.09 for a = 2, 0.0006 to 0.005 for a = 7) and, for fixed a, grows with L. Its form is open.

![21 resonances](../figures/collatz/k10_resonances.jpg)

### 4. Entropy and information (C3, C4)

The odd/even pattern of 3x+1 orbits is a fair coin while the orbit is large (0.9967 bit/step for
blocks of 12, odd share 0.4998). Over whole orbits the entropy drops to 0.954 bit/step: the deficit is
the final funnel, where all orbits merge into a few shared paths (…, 40, 20, 10, 5, 8, 4, 2, 1). The
pre-registered whole-orbit test therefore failed, and the bulk test passed. Knowing the lowest k binary
digits of n explains a share of the variance of the step count that grows linearly in k with slope
0.0079 (model k·|μ|/ln n gives 0.0073), because Terras's theorem makes the first k parities a function
of n mod 2^k.

![Entropy and information](../figures/collatz/k06_information.jpg)

### 5. The tree as a network (G1–G3)

Run backwards, 3x+1 is a tree: every m has the parent 2m, and m ≡ 2 (mod 3) also has (2m − 1)/3.
The traffic S(m), the number of starts n < 10⁸ whose orbit passes through m, is exactly proportional
to N (the shares stay fixed from N = 10⁶ to 10⁸). Its average over all m is 6.95 N/m, the same
constant as C1 (a sum rule), and m ≡ 2 (mod 3) nodes carry twice the traffic of m ≡ 1 nodes
(13.6 vs 6.84), as the two-type branching walk predicts (post hoc). Single nodes scatter wildly:
"highways" such as 5, 13, 40 and 17 carry 94%, 48%, 46% and 46% of all orbits. The pre-registered
tail exponent κ = 2 (from 2^−κ + ⅓(3/2)^κ = 1) was **not** met on the planned range (1.65); a
follow-up after the failure shows the Hill estimate drifting to 1.95–2.1 at m ~ 10⁵–10⁶, so the
prediction may hold asymptotically, but that is a post-hoc reading.

![Traffic through the tree](../figures/collatz/k07_tree.jpg)

### 6. Things that gave nothing (useful negatives)

- **Primes are ordinary.** After removing the size trend and matching residues mod 2^12, primes take
  +0.005 ± 0.007 steps more than odd composites. Primality is invisible to the map.
- **3x+b loops.** Prime b have far fewer cycles than composite b (4.6 vs 12.0), but the whole excess
  is inherited: a cycle of 3x+d scaled by b/d is a cycle of 3x+b for every divisor d. Counting only
  primitive cycles, prime and composite b are the same (3.6 vs 3.8). The outlier b = 499 (53 cycles,
  52 primitive, mostly of length 16 or 32) is explained by 13·499 = 2^16 − 3^10 (Lagarias 1990).
- **No escapes** from any 3x+b orbit with b < 1000 and start < 10⁶ (bound 10^15).

![3x+b](../figures/collatz/k08_affine.jpg)

## What is new, what is known

Known and reproduced: C1, C2 (Lagarias–Weiss, Borovkov–Pfeifer, Kontorovich–Lagarias); F3 at θ = 5/2
(η₅); the cycle inequality at θ = 3/2; the 3x+b inheritance and b = 499 (Lagarias 1990).
Candidate-new (checked only by quick searches, so may exist): the continuous family T_θ with the
Lundberg law across all θ > 2; the resonance picture of cycle births at 2^(L/a) with the 1/δ count law;
the R²(k) information line; the traffic sum rule, factor-2 class split and highway tail of the tree.

## References

Barina D. (2025) Improved verification limit for the convergence of the Collatz conjecture. J. Supercomputing.
Borovkov K., Pfeifer D. (2000) Estimates for the Syracuse problem via a probabilistic model. Theory Probab. Appl. 45.
Eliahou S. (1993) The 3x+1 problem: new lower bounds on nontrivial cycle lengths. Discrete Math. 118.
Kontorovich A., Lagarias J. C. (2009) Stochastic models for the 3x+1 and 5x+1 problems. arXiv:0910.1944.
Lagarias J. C. (1985) The 3x+1 problem and its generalizations. Amer. Math. Monthly 92.
Lagarias J. C. (1990) The set of rational cycles for the 3x+1 problem. Acta Arith. 56.
Lagarias J. C., Weiss A. (1992) The 3x+1 problem: two stochastic models. Ann. Appl. Probab. 2.
Simons J., de Weger B. (2005) Theoretical and computational bounds for m-cycles of the 3n+1 problem. Acta Arith. 117.
Steiner R. (1977) A theorem on the Syracuse problem. Proc. 7th Manitoba Conf.
Tao T. (2022) Almost all orbits of the Collatz map attain almost bounded values. Forum Math. Pi 10 (arXiv:1909.03562).
Terras R. (1976) A stopping time problem on the positive integers. Acta Arith. 30.
Vasilyev O. (2026) Up or down by half: a family of Collatz-type maps. arXiv:2611.10311.
Inselmann M. (2024) Almost all orbits of an analogue of the Collatz map on the reals attain bounded values. arXiv:2401.17241.

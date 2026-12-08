# Study C1: P vs NP seen through phase transitions

**Nihal Vellaramkallingal Sulaiman, Independent Researcher.** First draft, 7 December 2026.
Code: [`nprime/satphase.py`](../../nprime/satphase.py), [`nprime/satfactor.py`](../../nprime/satfactor.py),
driver [`nprime/satphase_run.py`](../../nprime/satphase_run.py). Run `nprime satphase --out satphase/`
(about 90 s on 4 cores; `--quick` about 30 s). All numbers: [`docs/results/C1_satphase.json`](../results/C1_satphase.json).
Figures: [`docs/figures/satphase/`](../figures/satphase/). **v1.1** (7 Dec 2026) corrects four points from an
internal re-verification: the 3-XORSAT window is a genuine N^(−1/2) power law (v1.0 used too coarse an α-grid and
wrongly reported "no power law"); the finite-size exponents differ by family, so the transition's sharpness is not
class-independent; the 3-XORSAT local-search stall is the whitening transition (below α_d), not an overlap-gap
barrier; and the factoring baseline is π(√N) with the coNP witness stated precisely. See `docs/reviews/`.

This is the second entry in the project's Clay Millennium track, after the baseline SAT study on the
[Clay problems page](https://nihalsulaiman.com/n-prime/clay/) (which reproduced the 3-SAT threshold and a
ν ≈ 1.5 small-size exponent, and showed SAT-encoded primality proofs doubling every two bits). That page is
the starting point; this one goes deeper into the *geometry* of the solution space, adds a problem known to be
in **P** as a control (3-XORSAT), and measures **factoring written as SAT** head to head against trial
division. It also joins hands with the project's [why primes resist a formula](https://nihalsulaiman.com/n-prime/resist/)
page: the hardness that encryption rests on is factoring, and here we watch a general solver hit that wall.

**What this study does and does not claim.** P vs NP is a question about the *worst case*: is there any
polynomial-time algorithm for an NP-complete problem? Nothing measured here can answer that. Random instances
are the **average case** (Levin 1986; Bogdanov–Trevisan 2006), and three proof barriers — relativization
(Baker–Gill–Solovay 1975), natural proofs (Razborov–Rudich 1997) and algebrization (Aaronson–Wigderson 2009) —
rule out most of the tools one would reach for. So the honest aim is narrow and the result is in part a
**documented negative**: these methods expose a sharp, measurable structure in random problems, and that
structure explains *why instances get hard*, without touching the worst-case question.

Labels used throughout: **Proven** (a published theorem), **Exact** (computed here with no error over the
stated range), **Empirical** (measured on a finite sample), **Open** (nobody knows), **Conjecture** (widely
believed, unproven).

## 1. The setup: four problems, one knob

A random *k*-SAT formula on *N* Boolean variables is built from *M* clauses, each an OR of *k* variables
(or their negations) chosen at random. The one knob is the **clause density** α = M / N. As α rises, the
formula goes from almost always satisfiable to almost never. Four families share the knob but sit in different
complexity classes:

| Family | Example question | Complexity | Decider used here |
|---|---|---|---|
| 2-SAT | two literals per clause | **in P** (linear time) | implication-graph SCC |
| 3-SAT | three literals per clause | **NP-complete** | MiniSat (CDCL) + exact enumeration |
| 3-XORSAT | each clause is a parity (XOR) equation | **in P** | Gaussian elimination over GF(2) |
| FACTOR | N = P·Q as a circuit in CNF | **in NP ∩ coNP** | MiniSat (CDCL) vs trial division |

Every decider was checked against brute-force enumeration on tens of thousands of small instances before any
measurement (tests in [`tests/test_satphase.py`](../../tests/test_satphase.py)); the 2-SAT SCC decider and the
GF(2) rank decider agree with full enumeration in 100% of cases, and the multiplier CNF's solution always
multiplies back to N.

## 2. The transition is sharp, and its complexity class does not set the sharpness (figure s01)

![P(satisfiable) against clause density for 2-SAT, 3-SAT and 3-XORSAT; all three fall from 1 to 0 across a narrow band, with the proven and cavity thresholds marked as dotted lines](../figures/satphase/s01_transition.png)

All three families show the same qualitative picture: a plateau at P(sat) = 1, a sharp drop, a plateau at 0.
The drop sits at the known thresholds — 2-SAT at α = 1 (**Proven**, Chvátal–Reed 1992), 3-XORSAT at
α ≈ 0.918 (**Proven**, Dubois–Mandler 2002), 3-SAT at α ≈ 4.267 (**Conjecture** from the cavity method,
Mertens–Mézard–Zecchina 2006; the satisfiability conjecture is **Proven** for large *k* by Ding–Sly–Sun 2022).
All three transitions are sharp. That a problem is in P (2-SAT, 3-XORSAT) or NP-complete (3-SAT) does not
make the *curve at a fixed size* visibly sharper or blurrier. But this is only a remark about the eye: the
*rate* at which the transition sharpens with N differs by family, and Section 3 shows it is governed by
distinct, class-dependent exponents. The sharp transition is universal; the finite-size exponent that
measures it is not.

## 3. Finite-size scaling: the 2-SAT window closes like N^(−1/3) (figure s02)

![left: 2-SAT P(sat) curves for N from 2,000 to 128,000, sharpening into a step at alpha=1; right: window width against N on a log-log plot for 2-SAT (slope near -1/3) and 3-XORSAT (slope near -1/2)](../figures/satphase/s02_window.png)

A finite formula never switches perfectly sharply. The **scaling window** is the α-range over which P(sat)
falls from 0.75 to 0.25. It closes as a power of the size, W(N) ∼ N^(−1/ν). One caveat makes or breaks the
measurement: the α-grid must be *finer than the window*, or W(N) saturates at the grid step and the fitted
exponent is spurious. Measuring W on a fine grid (step 0.01 for 2-SAT, 0.005 for 3-XORSAT) gives two genuine,
*different* power laws:

> **2-SAT: 1/ν = 0.30** (r² = 0.92, ν ≈ 3) — the **Proven** value 1/3 of Bollobás, Borgs, Chayes, Kim &
> Wilson (2001).
> **3-XORSAT: 1/ν = 0.61** (r² = 0.999, ν ≈ 2) — the **Proven** Θ(N^(−1/2)) window of random *k*-XORSAT
> (Ayre–Coja-Oghlan and refs; cf. arXiv:1610.07431); the measured slope sits slightly above 1/2 from
> small-N corrections, but the power law is unmistakable.

Both are reproductions of rigorously known exponents (**Empirical**, matching **Proven**). The 2-SAT exponent 3
is shared with the birth of the giant component in a random graph — 2-SAT *is* a percolation-type transition in
disguise. The 3-XORSAT exponent 2 is different, and its transition is discontinuous (one-step replica-symmetry-
breaking): **a discontinuous transition still has a power-law window, just a different one.** (An earlier version
of this study reported "no power law" for 3-XORSAT; that was an artifact of too coarse an α-grid, now corrected.)
The two distinct exponents are also the honest refutation of any claim that the transition's sharpness is the
same across complexity classes — it is not; the finite-size exponents differ.

## 4. The solution space freezes and shatters before the threshold (figures s03, s04)

Exact enumeration of *every* satisfying assignment (feasible to N = 18) lets us watch the solution space itself,
not just whether it is empty. These quantities are **exact at N = 18** but are **finite-size proxies** for the
asymptotic (large-N) backbone, clustering and complexity transitions, which sit at specific densities only in the
limit; at N = 18 the thresholds are smeared. We read the *trends*, not sharp onset values.

![two panels: backbone fraction rising toward 1 as alpha grows for both 3-SAT and 3-XORSAT; and the mean number of solution clusters, high at low alpha and collapsing toward 1 near the threshold](../figures/satphase/s03_geometry.png)

![solution entropy per variable falling from near ln2 toward zero at the threshold for both families, with the annealed first-moment bounds drawn as dashed curves](../figures/satphase/s04_entropy.png)

Three things happen together as α climbs toward the threshold (all **Exact** at N = 18):

- **The backbone freezes.** The *backbone* is the set of variables forced to the same value in every solution.
  For 3-SAT it grows from ≈ 3% of variables at α = 3.0 to ≈ 54% at α = 4.2 and ≈ 89% at α = 6.0. The variables
  lose their freedom well before the formula becomes unsatisfiable. (Backbone discontinuities are the subject of
  Monasson et al., *Nature* 1999.)
- **The solutions shatter into clusters.** Counting clusters as groups of solutions reachable from one another by
  single-variable flips, 3-XORSAT starts with ≈ 73 clusters at α = 0.5 (its solutions are cosets of a linear
  subspace) and collapses to one by the threshold; 3-SAT shatters more gently. Clustering is the geometric
  signature the cavity method predicts (Krzakała et al., PNAS 2007).
- **The entropy drains to zero.** The solution count per variable (log₂ #solutions / N) falls from ≈ 0.41 at
  α = 3.0 to ≈ 0.16 at α = 4.2, tracking under the annealed first-moment bound ln2 + α·ln(7/8); for 3-XORSAT it
  hugs the exact (1−α)·ln2 line.

The picture is consistent across all three measures: an instance is already **structurally hard** — few, frozen,
scattered solutions — some distance below the point where it becomes unsatisfiable. This is the "where does
hardness live" question answered in solution-space terms.

## 5. Easy–hard–easy, and the cost explodes at the threshold (figures s05, s06)

![median CDCL conflicts against alpha for N=60 to 180, each curve a peak centred on alpha=4.267 on a log scale](../figures/satphase/s05_cost.png)

![median conflicts at the hard peak against N on a log-2 scale, points on a straight line showing exponential growth](../figures/satphase/s06_rate.png)

Running a complete modern solver (MiniSat, a CDCL solver) over the density range reproduces the classic
**easy–hard–easy** pattern (Mitchell–Selman–Levesque 1992): cheap when α is small (many solutions, found fast),
cheap when α is large (contradiction found fast), and a sharp cost peak right at the threshold. The peak sits at
α ≈ 4.2–4.27 for every size tested. At that peak the median conflict count grows **exponentially** in N:

> conflicts at the hard peak ∼ 2^(ω·N) with **ω ≈ 0.055 per variable** (r² = 0.998, N = 60–180).

So the best general-purpose method we have shows no hint of a polynomial law on the hardest random instances —
its cost doubles roughly every 18 variables. The rate is in the same regime as the analytic DPLL rate of
Cocco–Monasson (2004), who report ω ≈ 0.09 at α = 4.3 for a simpler algorithm; CDCL's learned clauses buy a
smaller constant but not a different shape. **This is an empirical statement about one algorithm on random
instances, not a lower bound and not a statement about P vs NP.**

## 6. A problem in P where the natural heuristic still fails (figure s07)

![two panels: 3-SAT focused-walk flips per variable rising steeply toward the threshold on a log scale; and 3-XORSAT, where local search solves below alpha about 0.6 then drops to zero success while Gaussian elimination solves everything](../figures/satphase/s07_localsearch.png)

This is the sharpest lesson of the study, and it cuts against the naive reading of the cost curves. 3-XORSAT is
**in P**: Gaussian elimination over GF(2) solves every instance exactly, here in **1–8 milliseconds** even at
the threshold. But the *natural local-search heuristic* — flip the variable in a violated clause that breaks the
fewest others — tells a completely different story. On planted (always-satisfiable) 3-XORSAT it solves instances
easily below α ≈ 0.6 (0.35–5.6 flips per variable), then **fails outright** at α = 0.7 and above: it solves
**0 of 10** instances within a budget of 1,200·N flips, on instances that elimination cracks instantly.
The stall sets in **below** the clustering threshold α_d ≈ 0.818, so it is not caused by the solution set
splitting into well-separated clusters there. It is the *local-search* (whitening / uncovered) transition of
Semerjian–Monasson (2003), which for this focused walk lies lower: simple heuristics on XORSAT lose their guide
before the geometry shatters. (An earlier version of this study attributed the stall to clustering / the
overlap-gap property at α_d; that was unsupported, because the stall precedes α_d, and is corrected here.)

The moral stands: **"hard for a heuristic" and "hard in principle" are different things.** A problem in P can
stop a natural heuristic cold, long before anything about the problem is intractable. For comparison, on 3-SAT
the same focused walk shows the expected steep (but
still successful) rise in cost toward the threshold — 1.1 flips per variable at α = 3.0 climbing to ≈ 84 at
α = 3.9. Local search on 3-SAT is believed (Conjecture) to work in linear time up to past α ≈ 4.2
(Seitz–Alava–Orponen 2005), but no fast method is known at the threshold itself.

## 7. Factoring as SAT: no shortcut past √N (figure s08)

![median CDCL conflicts to factor a balanced semiprime against its bit length, on a log-2 scale, lying on a line of slope 0.46 just under a dashed trial-division reference of slope 0.5](../figures/satphase/s08_factoring.png)

Public-key cryptography rests on the hardness of **factoring**, not on primes lacking a formula (the point of the
[resist](https://nihalsulaiman.com/n-prime/resist/) page). We encode N = P·Q as a ripple-carry multiplier
circuit in CNF (Tseitin clauses, both factors forced > 1), hand it to MiniSat, and measure the conflicts needed
to recover the factors of a balanced semiprime as a function of its bit length. The result is a clean power law:

> CDCL conflicts to factor ∼ 2^(0.46·bits) = **N^0.46** (r² = 0.992, 16–40 bits).

Trial division by primes tries π(√N) primes up to the smaller factor — about √N / (½ ln N) of them, so its
*local* exponent over this bit range is a little below 0.5 (≈ 0.45), not exactly 0.5. The CDCL exponent 0.46 and
trial division's are **statistically indistinguishable**, and so are the absolute counts:

| bits | CDCL conflicts (median) | primes tried by trial division, π(√N) |
|---|---|---|
| 24 | 512 | 459 |
| 32 | 6,366 | 5,016 |
| 40 | 56,028 | 57,890 |

A general-purpose SAT solver on the multiplier encoding gets **no asymptotic speedup over schoolbook trial
division** (**Empirical**). This is consistent with the companion [Clay page](https://nihalsulaiman.com/n-prime/clay/),
which found SAT-encoded semiprime work growing roughly as 2.8 bits of effort per doubling of N on a different
(primality-style) encoding; both encodings land near the √N wall. It is the behaviour one expects of a problem
believed to sit strictly between P and NP-complete: factoring's decision form is in **NP ∩ coNP** (a nontrivial
factor is a witness for "composite"; the complement is witnessed by the full prime factorization together with a
Pratt 1975 certificate of primality for each factor), so if it were NP-complete then NP = coNP, which almost
nobody believes.

## 8. What was learned, and what stays open

**Positive, data-backed:**

1. Two scaling windows reproduce proven exponents on fine α-grids: 2-SAT closes as N^(−1/3) (measured 1/ν ≈ 0.30,
   percolation class), 3-XORSAT as N^(−1/2) (measured 1/ν ≈ 0.61, r² = 0.999). Different exponents, both power laws.
2. Random instances are structurally hard below the threshold: backbone freezes, solutions cluster, entropy
   drains — three agreeing measurements, exact at N = 18 (finite-size proxies for the asymptotic transitions).
3. CDCL cost on the hardest 3-SAT density grows as 2^(0.055 N); factoring-as-SAT grows as N^0.46, matching
   trial division's π(√N) in both exponent and absolute count (within ~15%) at 40 bits.

**The informative negatives (a failed search is still a study):**

4. The finite-size sharpening exponent *differs* by family (ν = 3 for 2-SAT, 2 for 3-XORSAT, and ≥ 2 for 3-SAT
   by Wilson 2002): the transition is sharp for all, but its scaling is **not** class-independent. (The curves
   at a fixed size look equally sharp to the eye; that visual impression does not survive measurement.)
5. A problem in P (3-XORSAT) can defeat its natural local-search heuristic completely — and the stall sets in
   *below* the clustering threshold α_d, so it is the local-search (whitening) transition of Semerjian–Monasson
   (2003), not an overlap-gap/clustering barrier. "Hard for this algorithm" ≠ "hard".
6. Everything here is average-case; the three barriers (relativization, natural proofs, algebrization) mean these
   tools cannot, even in principle, settle the worst-case P vs NP question. Measured hardness of random instances
   is **not** evidence that P ≠ NP.

**Open / next:** a finite-size "twin" onset test (as used in the project's [emergence](https://nihalsulaiman.com/n-prime/emergence/)
study, rule N* ∼ ε^(−ν̄)) applied to the SAT window, to compare the SAT onset exponent directly with the
emergence exponents; pushing exact enumeration with symmetry reduction past N = 18; and a survey-propagation
decimation run to place the algorithmic barrier against α_d precisely. None of these would bear on the worst-case
question, and the write-up will keep saying so.

---

*Companion pages: [Clay problems](https://nihalsulaiman.com/n-prime/clay/) (baseline), [why primes resist a
formula](https://nihalsulaiman.com/n-prime/resist/) (factoring hardness), [emergence](https://nihalsulaiman.com/n-prime/emergence/)
(onset scaling). Code is MIT; figures CC BY 4.0.*

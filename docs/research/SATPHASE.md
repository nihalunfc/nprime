# Study C1: P vs NP seen through phase transitions

**Nihal Vellaramkallingal Sulaiman, Independent Researcher.** First draft, 7 December 2026.
Code: [`nprime/satphase.py`](../../nprime/satphase.py), [`nprime/satfactor.py`](../../nprime/satfactor.py),
driver [`nprime/satphase_run.py`](../../nprime/satphase_run.py). Run `nprime satphase --out satphase/`
(about 90 s on 4 cores; `--quick` about 30 s). All numbers: [`docs/results/C1_satphase.json`](../results/C1_satphase.json).
Figures: [`docs/figures/satphase/`](../figures/satphase/).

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
A problem being in P (2-SAT, 3-XORSAT) or NP-complete (3-SAT) does **not** make its transition any sharper or
blurrier — the sharpness is a property of the random ensemble, not of the difficulty of solving it. That is the
first honest lesson: the phase transition is real and universal, but it is *not* a dividing line between P and
NP-complete.

## 3. Finite-size scaling: the 2-SAT window closes like N^(−1/3) (figure s02)

![left: 2-SAT P(sat) curves for N from 2,000 to 400,000, sharpening into a step at alpha=1; right: window width against N on a log-log plot, points on a line of slope -0.306 next to a reference line of slope -1/3](../figures/satphase/s02_window.png)

A finite formula never switches perfectly sharply. The **scaling window** is the α-range over which P(sat)
falls from 0.75 to 0.25. For 2-SAT the window closes as a power of the size, W(N) ∼ N^(−1/ν). Measuring W at
five sizes from N = 2,000 to 400,000 and fitting on a log-log scale gives

> **1/ν = 0.306** (r² = 0.94), i.e. **ν ≈ 3.3** — against the **Proven** value 1/3 (ν = 3) of Bollobás,
> Borgs, Chayes, Kim & Wilson (2001).

This is a clean reproduction of a rigorously known exponent from scratch (**Empirical**, matching **Proven**).
The 2-SAT window exponent 3 is the same exponent that governs the birth of the giant component in a random
graph — 2-SAT *is* a percolation-type transition in disguise. For 3-XORSAT the same measurement gives a much
smaller apparent 1/ν ≈ 0.08 with a poorer fit (r² = 0.80): its transition is **not** a simple continuous one
(it is a one-step replica-symmetry-breaking, discontinuous transition), so a single power-law window is the
wrong model — a documented negative that is itself informative.

## 4. The solution space freezes and shatters before the threshold (figures s03, s04)

Exact enumeration of *every* satisfying assignment (feasible to N = 18) lets us watch the solution space itself,
not just whether it is empty.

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
easily below α ≈ 0.6 (0.35–5.6 flips per variable), then **fails outright** at α = 0.7 and above, in the
vicinity of the clustering threshold α_d ≈ 0.818: it solves **0 of 10** instances within a budget of 1,200·N
flips, on instances that elimination cracks instantly.

The moral: **"hard for a heuristic" and "hard in principle" are different things.** The exponential-looking wall a
local search hits can be an artifact of the solution space shattering into clusters (the overlap-gap barrier of
Gamarnik 2021), not evidence that the problem is intractable. The same clustering that stalls WalkSAT is
invisible to the algebraic method. For comparison, on 3-SAT the same focused walk shows the expected steep (but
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

Trial division costs about √N = N^0.5 operations (it tries every prime up to the smaller factor). The two are
**almost indistinguishable** — not just in exponent but in absolute count:

| bits | CDCL conflicts (median) | primes tried by trial division |
|---|---|---|
| 24 | 512 | 459 |
| 32 | 6,366 | 5,016 |
| 40 | 56,028 | 57,890 |

A general-purpose SAT solver on the multiplier encoding gets **no asymptotic speedup over schoolbook trial
division** (**Empirical**). This is exactly the behaviour one expects of a problem believed to sit strictly
between P and NP-complete. Note the complexity placement is itself a reason it is *not* expected to be
NP-complete: factoring's decision form is in **NP ∩ coNP** (a factor is a witness; a Pratt 1975 primality
certificate witnesses the complement), so if it were NP-complete then NP = coNP, which almost nobody believes.

## 8. What was learned, and what stays open

**Positive, data-backed:**

1. The 2-SAT scaling window closes as N^(−1/3) (measured 1/ν = 0.306), reproducing the proven percolation-class
   exponent from first principles.
2. Random instances are already structurally hard below the SAT/UNSAT threshold: backbone freezes, solutions
   cluster, entropy drains — three independent exact measurements that agree.
3. CDCL cost on the hardest 3-SAT density grows as 2^(0.055 N); factoring-as-SAT grows as N^0.46, tracking trial
   division to within ~15% in absolute count at 40 bits.

**The informative negatives (a failed search is still a study):**

4. The sharpness of the transition is the same whether the problem is in P or NP-complete — the phase transition
   is **not** a complexity-class detector.
5. A problem in P (3-XORSAT) can defeat its natural local-search heuristic completely, above the clustering
   threshold, on instances a polynomial algorithm solves in milliseconds. "Hard for this algorithm" ≠ "hard".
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

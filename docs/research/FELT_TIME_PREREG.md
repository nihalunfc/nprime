# Study FT: does felt duration track the time count? (pre-registration)

Registered 2026-12-14 (UTC, see the commit time of this file). Author: Nihal Vellaramkallingal Sulaiman,
Independent Researcher. Written after reading the data sets' READMEs and column lists, before any
outcome (estimated durations, recognition, fixation counts) was summarised, plotted or modelled.

## Question

The time count of a history is `N_T = exp I(t; X_t)`, `t` uniform over the history (the number of
instants the history lets one tell apart; `docs/research/TIME_THEORY.md`). If felt duration is a reading
of the instants a mind can tell apart, then felt duration should follow `N_T` of the experienced stream,
not clock time alone. This is the information-theoretic version of Ornstein's storage-size model (1969)
and of the salient-change accumulator of Roseboom et al. (Nat. Commun. 10, 267, 2019); prior art is
credited to them. What is new here is the parameter-free count and the sharp tests below.

Known tension, stated in advance: for prospective timing, attentional-gate models (Zakay and Block 1997;
meta-analysis Block, Hancock and Zakay 2010) predict that more content gives *shorter* estimates, while
storage models predict *longer*. The count hypothesis sides with storage in every paradigm, so H1 and H2
are risky.

## Data

**D1.** Qu, Zinchenko, Chen and Shi, "The Attentional Thief: scrolling-like picture streams compress
subjective time", open data github.com/msenselab/self-paced-viewing-compresses-time (CC BY 4.0).
N = 23 analysed participants (the authors' sample; sensitivity with N = 26 as post hoc only).
Each participant: triplets of blocks with identical clock duration (yoked): *active* (scrolls the picture
stream), *passive* (watches the identical stream), *constant* (one picture for the whole block). One
duration estimate per block; one old/new recognition probe per block; eye-tracking fixations.
The title already reports that active < passive, so H3 below is registered as a known-answer
falsification record, not as a discovery.

**D2.** Zang, Wu, Zhu, Allenmark, Müller, Glasauer and Shi, duration reproduction under visual working-memory
load, github.com/msenselab/working_memory_reproduction (no licence file: analysed, not redistributed).
Its abstract already states the outcome (encoding load shortens, reproduction load lengthens), so D2 is a
**post-diction check only** (label: consistency, not a test).

## Count definitions (fixed now)

Per D1 block: `T` = actual duration (s), `E` = estimated duration (s), `p_i` = dwell share of picture i
(`per_picture_durations / sum`), picture-level count `N_pic = exp(-Σ p_i ln p_i)` (exactly `N_T` of the
picture readout with `t` uniform over the block; constant block: `N_pic = 1`). Fixation count per block
`F` from the eye-tracking fixation table where blocks can be matched; otherwise per participant × condition.
Recognition accuracy `R` per participant × condition (mean of the per-block probe).

## Hypotheses and pass rules

* **H1 (content vs none, same clock).** Passive blocks feel longer than constant blocks of the same clock
  duration: participant mean of `ln(E_passive/E_constant)` over triplets > 0, one-sided t test p < 0.05
  and at least 60 % of participants positive. Same test for active vs constant reported as H1b.
* **H2 (count beyond clock).** Within passive and within active blocks separately, the mixed model
  `ln E ~ ln T + ln N_pic + (1 | participant)` gives `β_N > 0`, one-sided p < 0.05, in both conditions.
  Declared **limit** (not decidable) if the within-participant correlation of `ln T` and `ln N_pic`
  exceeds 0.95. Permutation control: shuffle `N_pic` within participant × condition (1,000 shuffles).
* **H3 (picture-level count is enough; known-answer record).** Active and passive yoked blocks have the
  same `N_pic`, so the picture-level count predicts no difference: participant mean `ln(E_a/E_p)` not
  different from 0 (two-sided p ≥ 0.05). Expected to fail given the source title.
* **H4 (rescue: retained instants).** If H3 fails, the count must come from instants the viewer actually
  told apart, not pictures shown. (a) Recognition `R_active < R_passive`, paired one-sided p < 0.05.
  (b) Across participants, `Δ ln E` (active − passive) correlates positively with `Δ R`, Spearman one-sided
  p < 0.05. (c) `Δ ln E` correlates positively with `Δ ln F` (fixation count), Spearman one-sided p < 0.05.
  H4 passes if (a) and at least one of (b), (c) pass.
* **H5 (form, estimate).** From the passive–constant contrast, `β = mean ln(E_p/E_c) / mean ln N_pic`.
  Registered expectation: `0 < β < 1` (sublinear count). Pass if the 95 % bootstrap interval (over
  participants) lies inside (0, 1).

Holm correction across H1, H2, H4a, H4b, H4c is reported beside the raw p values; verdicts use raw p.

**D2 post-diction (C1).** With the counter reading of `N_T`, load during encoding removes sampled instants
(shorter reproduction) and load during reproduction slows the count (longer reproduction). Check sign of
the `WMSize` slope of `ln(repDur/curDur)` in Exp2 (encoding) < 0 and Exp3 (reproduction) > 0.

Verdicts: **works**, **fails**, **partial**, **limit**. Everything not listed here is *post hoc*.
Failures are published.

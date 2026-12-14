# Study TC: the two currencies of time inside single brains. Results

Pre-registration: [TIME_CURRENCIES_PREREG.md](TIME_CURRENCIES_PREREG.md), committed at 06:29 UTC
on 14 Dec 2026 (commit bf1ae90), before any spike data were fetched. Amendment A1 (data loading
only) came before any statistic. Code: `nprime/time_currencies.py`. Results:
`docs/results/TC_time_currencies.json`; per-session values in `docs/results/time_currencies/`.
Author: Nihal Vellaramkallingal Sulaiman.

**Data.** These are two sets never analysed in this project. DANDI:000939 is mouse
postsubiculum (31 sessions, 61–185 units, wake, NREM, REM). DANDI:000166 is mouse primary
visual cortex (18 usable sessions of 19, 38–119 units, wake, NREM, REM). One 000166 file has
no sleep-state table and was dropped. All 49 sessions passed unit selection.

## Answer

| Test | 000939 postsubiculum | 000166 visual cortex |
|---|---|---|
| H1 count and steady irreversibility move in opposite directions | **pass** 48/59 pairs (p = 6·10⁻⁷) | **fail** 27/46 (p = 0.15) |
| H2 count and slow drift (D30) move together, ≥ 65 % | **pass** 26/27 (96 %) | **pass** 16/16 (100 %) |
| H3 (primary) steady-irreversibility coefficient, 95 % upper end < 0.10 | **fail**: −0.19 [−0.61, +0.26] | **fail**: −0.05 [−0.68, +0.48] |
| H4 firing rate moves with the count | **pass** 54/59 | **pass** 42/46 |

**Verdict by the registered rule: inconclusive.** Nothing contradicts the theory. In both data
sets the coefficient on steady irreversibility is negative, not positive, and neither interval
lies above zero. But neither interval is narrow enough to pass H3. Slow drift moves with the
count in 42 of 43 pairs. In the postsubiculum, steady irreversibility moves against the count,
as the theory predicts and as the earlier study found in three other data sets.

**State medians (ln N_T; D30; steady irreversibility at 0.25 s; rate).**
000939: wake 0.511, 0.177, 0.0072, 6.7 Hz; NREM 0.101, 0.066, 0.0315, 4.7 Hz; REM 0.751, no
300 s bouts, 0.0100, 9.4 Hz. 000166: wake 0.341, 0.226, 0.0378, 5.3 Hz; NREM 0.086, 0.072,
0.0452, 3.8 Hz; REM 0.231, no 300 s bouts, 0.0241, 5.0 Hz.

## Faults and dead ends

1. **H3 could not separate the two currencies, by design.** D30 needs bouts of at least
   300 s, and REM bouts are shorter, so every pair entering H3 is a wake–NREM pair (27 and 16).
   Wake has more drift *and* less steady irreversibility than NREM in nearly every session, so
   the two predictors change together and their coefficients cannot be told apart. The wide
   intervals come from this collinearity, not from noise in the count.
2. H1 fails in visual cortex. Its irreversibility is high even in wake (0.038, against 0.007 in
   postsubiculum), and wake–REM and NREM–REM pairs split evenly.
3. H2 is not fully independent of the count. Both measure non-stationarity, at different
   scales (30 s blocks over 300 s, against 5 s blocks over 60 s). Its strength is expected under
   the theory, but it is weak evidence on its own.
4. Units are not matched across states, beyond the shared selection rule.

## TC2: within-state windows (registered 06:41 UTC, commit 4ef554c, after TC was scored)

To remove the wake–NREM confound, TC2 compares 300 s windows **inside one state**. In each
session × state cell with at least 8 windows, the count, drift and steady irreversibility are
ranked. The regression is pooled over cells, with a bootstrap over sessions.

| | 000939 postsubiculum (36 cells, 586 windows) | 000166 visual cortex (13 cells, 213 windows) |
|---|---|---|
| H5 (primary) steady-irreversibility coefficient, upper 95 % end < 0.10 | **pass**: −0.078 [−0.230, +0.023] | **fail, narrowly**: −0.074 [−0.212, +0.102] |
| H6 drift coefficient > 0 | fail: +0.173 [−0.093, +0.394] | **pass**: +0.183 [+0.042, +0.327] |

**Verdict by the registered rule: inconclusive, leaning towards the theory.** Inside a state,
windows with more steady irreversibility hold no more instants: the coefficient is negative in
both data sets, it passes the bar in one, and it misses it by 0.002 in the other. Windows with
more slow drift hold more instants (positive in both, significant in one). Neither data set
contradicts the theory.

**Descriptive, not registered.** Inside a cell, the rank correlation of the count with firing
rate is +0.60 (postsubiculum) and +0.31 (visual cortex). It is larger than its correlation with
drift (+0.14, +0.21) or with steady irreversibility (−0.09, −0.03). Energy use moves with the
count most strongly, as the earlier study found between states.

## Double-check (after scoring)

* The TC pair counts (H1, H2, H4) were recomputed from the per-session files by separate code,
  and they match exactly.
* **The visual-cortex H5 result sits on the bar.** Rerunning the TC2 bootstrap with three other
  seeds gives upper ends of 0.094, 0.088 and 0.115, against 0.102 with the registered seed.
  Under the rule as registered, H5 fails in visual cortex. The pass/fail call there comes down
  to Monte Carlo noise, not to the data. In postsubiculum, every seed passes (0.023–0.027).

## Overall

In 49 fresh sessions and two registered designs, steady (housekeeping) irreversibility never
moved with the count of instants: every estimate is negative and no interval lies above zero.
Slow drift moved with it in every design. The registered bars for a "supported" verdict were
met in one data set and missed in the other, so the formal result is inconclusive. Firing rate,
the brain's energy use, is the strongest correlate of the count. A larger data set, or longer
recordings in visual cortex, would decide H5.

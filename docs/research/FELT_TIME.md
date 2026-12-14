# Study FT: does felt duration track the time count? (results)

Pre-registration: `FELT_TIME_PREREG.md` (commit 265eb7e, 2026-12-14 20:35 UTC). Code: `nprime/felt_time.py`,
`nprime/felt_time_figs.py`. Results: `docs/results/FT_felt_time.json`. Paper: `docs/paper/felt-time` (draft v1.0).

Data (not redistributed; clone them): D1 github.com/msenselab/self-paced-viewing-compresses-time (CC BY 4.0;
23 people, 799 blocks, yoked triplets one picture / watching / scrolling, eye tracking, recognition);
D2 github.com/msenselab/working_memory_reproduction (no licence file; analysis only; 5 experiments x 16 people).

## Registered verdicts

| | Test | Result | Verdict |
|---|---|---|---|
| H1 | stream longer than one picture, same clock | watching/one = 0.78 (t = -4.7, 1/23 positive); scrolling/one = 0.73 (t = -5.7, 0/23) | **fails** (reverse) |
| H2 | beta_N > 0 within stream conditions | two participants have corr(ln T, ln N) > 0.95, rule says undecidable; beta_N = -0.24 +- 0.11 (watching), -0.01 +- 0.12 (scrolling); permutation p 1.0 / 0.53 | **limit** |
| H3 | equal counts, no scrolling-watching difference (known answer) | 0.93, p = 0.005, 18/23 compress | **fails** |
| H4 | rescue by retained instants | recognition 0.91 scrolling vs 0.88 watching (reverse); rho(compression, d recognition) = 0.30, p = 0.08; rho(compression, d ln fixations) = -0.53 (reverse) | **fails** |
| H5 | 0 < beta < 1 | beta = -0.10 [-0.14, -0.07] | **fails** |
| C1 | D2 post-diction | per extra item: encoding -0.45 % (p = 0.25), reproduction +1.07 % (p = 1e-4); both, -0.7 % and -1.5 % | consistent (signs) |

Holm correction changes nothing. Sensitivity with the 3 excluded participants (N = 26): H1 0.79 (t = -5.1), H3 0.94 (p = 0.02).

## Post hoc (not registered)

* H2 without the two collinear participants: beta_N = -0.22 +- 0.12 (watching), +0.01 +- 0.12 (scrolling).
* Pooled law, all 799 blocks: ln E = 0.96 ln T - 0.114 ln N_pic (SE 0.033, 0.011). About 11 % less felt time per nat.
* The one-picture excess does not grow with block length (rho = -0.02, 266 triplets).
* Felt/clock: 0.58 one picture, 0.45 watching, 0.42 scrolling; fixations 1,675 / 1,877 / 2,014 per participant:
  ln(E/T) falls 1.7-2.2 per unit ln(fixations) across conditions.

## What it means

Felt duration (prospective) is **not** the time count of the experienced stream, nor the count of retained
instants; the sign is reversed. Speculative reading (labelled, untested): an instant budget, where instants
spent on content are not spent on time, ln E ~ ln T - beta ln N_content, beta ~ 0.1 per nat here; the physical
N_T is the budget, felt time one account in it. Equivalent to the attentional-gate model in nats.

## Limits

All judgements prospective; retrospective (storage) judgements untested. Roseboom et al. 2019 human data and the
Sherman et al. 2022 fMRI data sit on OSF, blocked from the cloud sandbox. One recognition probe per block; fixations
per condition, not per block; N_pic counts pictures, not features.

## Ledger rows

* FT-1 (rejected, prospective): felt duration = N_T of the experienced stream.
* FT-2 (rejected): felt duration = count of retained instants (recognition, fixations).
* FT-3 (open, speculative): instant budget ln E = ln T - beta ln N_content.
* FT-4 (untested): retrospective felt duration tracks N_T (storage version).

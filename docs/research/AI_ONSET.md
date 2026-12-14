# Study AI1: do abilities in AI models switch on at one nat? — results

Pre-registration: [AI_ONSET_PREREG.md](AI_ONSET_PREREG.md) (4:00 PM ET 2026-12-14, amendments A and B dated inside). Every number: [docs/results/AI1_ai_onset.json](../results/AI1_ai_onset.json). Paper draft: [docs/paper/ai-onset](../paper/ai-onset/) (6 pp, Draft v1.0). Figures: [docs/results/ai_onset](../results/ai_onset/).

**Pre-registered verdict: not supported.** Abilities in these models do not switch on at one nat. Where exact match jumps because parts improve one by one, collective information stays at zero: the metric-artefact reading of Schaeffer et al. (2023) holds. One nat appears only where a single choice sets many parts at once (copying a listed answer; committing to one of two strings).

## Measure

Parts = sub-decisions of one answer (digits, bits, copied tokens); macro K = number of correct parts; null = each part right independently with its own accuracy (Poisson-binomial). C = KL(P(K) || null), debiased by 20 column shuffles. **Proposition (proven):** C <= TC <= (L-1) ln 2 for binary parts, equality only for all-or-none answers at 50 %; all-or-none answers carry (L-1) H(a). So one nat needs L >= 3 and lives only during a switch.

## Verdict table

| Test | Result | Status |
|---|---|---|
| H1 own models, C >= 1 in onset window | ADD 0/8, GROK 0/3, IND 0/3 runs | **failed** (all three families) |
| H2 critique holds (max C < 1 while EM crosses 0.5) | ADD 8/8, GROK 3/3, IND 3/3 | critique holds |
| H3 peak mid-switch, H4 survives carries strata, H5 early warning | no run reached one nat | not applicable |
| H6 BIG-bench, C >= 1 next to the 50 % crossing | 5 of 12 sub-tasks (all 7 failures have L <= 3) | **failed** |
| H7a LAMBADA acc vs ln perplexity, one logistic | R^2 = 0.9985 (240 model-checkpoints) | passed |
| H7b one smooth curve in compute | 4 of 9 tasks | **failed** |
| SEL positive control (exploratory, amendment B) | 1.57-1.58 nats fed back, <= 0.012 teacher-forced | measure detects coupling |

## Numbers

- **Own models.** Largest debiased C over all steps: ADD 0.007, GROK 0.222, IND 0.001 nats. |EM - prod q| at most 0.014 (ADD), 0.004 (IND), 0.152 (GROK, weak positive coupling). ADD autoregressive read-out at most 0.070; carries-stratified at most 0.002. GROK train set (memorisation) at most 0.163. IND goes from EM 0 to 0.99 in about 40 steps with C = 0. One ADD run (d = 32, seed 2) did not learn (EM 0.115). GROK with 7 bit heads and weight decay 1.0 generalised with training (EM 0.5 by step 500-1,250) and levelled at 0.85-0.93: no classic grokking delay.
- **SEL control.** Copy A or B by the parity of 6 bits; parity never learned in 3,000 steps (EM ~0.45). Teacher forcing hides the coupling (C <= 0.012) because the true first digit tells which string; fed its own answers the network commits per item, C = 1.57-1.58 nats (all-or-none would be 2.75; A and B share digits and one answer in eight mixes them).
- **BIG-bench (BIG-G, arithmetic, 3 shots, 51 items per cell).** C jumps from ~0 at 125m to above one nat at 244m in 6 of 8 sub-tasks with L >= 5 (all 8 by 1b), maximum 3.89 nats (5-digit multiplication, L = 10). EM far above the product (5-digit multiplication at 1b: 0.29 vs 3e-5). **But the prompts list candidate answers and the models copy them**: answer = first listed choice 5 % at 125m, 35 % at 244m, 62 % at 1b; any listed choice > 90 % from 2b on; EM on items whose right answer is not listed first at most 20 % (128b). Peak C is 0.39-0.64 of the ceiling for L >= 4.
- **Pythia (aggregate only).** LAMBADA accuracy is one logistic in ln perplexity (R^2 = 0.9985). In compute, 4 of 9 tasks fit within 4 SE; misfit comes from sizes reaching equal compute at different accuracy. Across checkpoints 58 of 128 model-task curves have a step > 4 SE; 44 of those lie between steps 1,000 and 3,000 (2-6 B tokens) in every size: a jump in training time, not in scale (the window where induction heads form, Olsson et al. 2022; noted, not tested).

## Double-check

An independent re-implementation (law of K by enumerating part patterns, separate parser, separate shuffle floor) reproduces all 240 BIG-bench 3-shot cells within 0.022 nat (median 0.004) and every exact match exactly, and the copy shares exactly. Three own-model runs rerun from scratch (IND seed 1, ADD width 32 seed 0, SEL seed 2) reproduce every exact match and every C at all 353 evaluations exactly (`docs/results/AI1_check.json`).

## Labels

Pre-registered: H1-H7. Exploratory: SEL control, copy shares, Pythia checkpoint jumps, ceiling fractions. Known: Schaeffer et al. 2023 (metric artefact); BIG-bench prompt format; induction-head timing (Olsson et al. 2022). Unexpected: teacher forcing hides coupling completely; BIG-G's 244m "switch" is a switch to copying candidates.

## Next

Natural-language tasks with multi-token answers on open checkpoints (needs per-item outputs; Hugging Face is not reachable from the cloud machine); larger own models; coupling in chain-of-thought answers, where one plan sets many tokens.

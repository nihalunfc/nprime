# Study AI1: do abilities in AI models switch on at one nat? — pre-registration

Written and committed **before any model was trained and before any per-item log was read** (2026-12-14, 4:00 PM ET). Only file listings and one aggregate score file (Pythia 12B, BIG-G 8B arithmetic) have been opened, to learn the file formats. Results go in [AI_ONSET.md](AI_ONSET.md); nothing in this file is edited after the run. Later changes are added as dated amendments at the end, marked as before or after which result they were written.

## The idea under test

From *When is something emergent?* (DOI 10.5281/zenodo.24982327): a macro is emergent when its law carries at least **one nat** more than the same macro built from independently shuffled parts,
C = KL(P^φ ‖ P_⊥^φ) ≥ 1 nat, where P_⊥ is the product of the part marginals.

Applied to an AI ability: the **parts** are the sub-decisions that make up one answer (the digits of a sum, the bits of a residue, the copied tokens of a repeated sequence). Each part has its own accuracy q_j over the test items. The **macro** is φ = K = number of correct parts (exact match is K = L). The shuffle null makes every part correct independently with its own q_j (Poisson–binomial law of K); in practice each column of the item × part correctness matrix is permuted independently.

This is exactly the point at issue in Schaeffer, Miranda and Koyejo (NeurIPS 2023, "Are emergent abilities of large language models a mirage?"): if the parts improve smoothly and independently, exact match ≈ Π q_j jumps only because the metric is a product. Under the one-nat measure, that case gives C ≈ 0 (not emergent): **the critique holds for a run when C stays below one nat while exact match jumps, and fails when C crosses one nat.**

### A fixed formula, written down now

If all parts are right together or wrong together (all-or-none, exact match a), then C = (L − 1)·H(a), H the binary entropy in nats. So the collective information of a perfectly coupled ability **peaks at a = 1/2 at (L − 1) ln 2 and falls to 0 at a = 0 and a = 1**. A coupled ability can only pass one nat if L ≥ 3, and only during the switch. In general C ≤ TC(z) (total correlation of the part vector), by data processing.

## Quantities (fixed now)

- z_ij ∈ {0,1}: part j of item i correct. K_i = Σ_j z_ij. P(K) = empirical law over test items.
- **C (primary):** plug-in KL(P(K) ‖ PoissonBinomial(q_1..q_L)), nats, **minus the mean of the same estimate on 20 column-shuffled copies** (the finite-sample floor). Emergent at a checkpoint if debiased C ≥ 1.
- **C_strat:** the same with the shuffle done within difficulty strata (addition: number of carries; other tasks: none) and the null law built per stratum. Removes coupling that comes only from some items being harder.
- **TC:** plug-in total correlation of z over the 2^L patterns, debiased the same way (upper bound check).
- **Artefact gap:** EM − Π_j q_j (exact match minus the independent-parts prediction).
- **Onset window:** the training steps (or model sizes) where exact match is between 0.1 and 0.9.

## Experiments (fixed now)

All own models are small decoder-only transformers trained from scratch on CPU (PyTorch, AdamW). Correctness of each part is read with **teacher forcing** (each part predicted from the true earlier tokens), so parts are separate decisions and errors cannot propagate. Autoregressive greedy decoding is reported as a secondary read-out for addition.

1. **ADD (multi-digit addition).** a + b, a, b uniform in 0..999, answer = 4 digits written least significant first. Train on a random 50 % of all 10⁶ pairs, test on 2,000 held-out pairs. 2 layers, 4 heads, width d ∈ {32, 64, 128}, 3 seeds each (9 runs), batch 256, lr 1e-3, weight decay 0.1, 4,000 steps, evaluation every 40 steps. L = 4.
2. **GROK (grokking modular addition, bit outputs).** (a + b) mod 97, train fraction 0.3, rest is test. Output = 7 separate sigmoid heads, one per bit of the residue (so the bits are separate decisions, not read off one argmax). 1 layer, 4 heads, d = 128, full batch, lr 1e-3, weight decay 1.0, up to 15,000 steps, 3 seeds, evaluation every 50 steps. L = 7. Parts measured on the test set.
3. **IND (induction heads).** Sequences of 8 random tokens (vocabulary 64) followed by the same 8 tokens. Parts = the predictions of repeated tokens 2..8 (L = 7; the first repeated token is unpredictable). Attention-only, 2 layers, 2 heads, d = 64, batch 128, lr 1e-3, 3,000 steps, 3 seeds, evaluation every 20 steps on 2,000 fresh sequences.
4. **BIG-bench (open per-item logs, if they download).** `arithmetic` task full logs of the BIG-G dense models (2m … 128b) from the BIG-bench GitHub repository (git-LFS). Sub-tasks n-digit addition, subtraction, multiplication, n = 2..5. Parts = answer characters aligned from the right (missing characters count wrong). Primary setting: T = 0 and the largest number of shots in the logs; others exploratory. Across model size instead of training step.
5. **Pythia (open aggregate curves).** `evals/pythia-v1/*/zero-shot/*.json` from the EleutherAI/pythia GitHub repository: 8 sizes × 2 (standard, deduped) × up to 27 checkpoints. Only aggregate scores exist there, so C cannot be computed; this arm tests the smoothness side of the critique.

## Predictions and pass/fail rules

- **H1 (one nat at the switch, own models).** For a task family, in ≥ 2/3 of its runs whose exact match crosses 0.5, debiased C ≥ 1 nat at some evaluation inside the onset window. Judged per family (ADD, GROK, IND).
- **H2 (critique).** Per run, the critique "holds" if max debiased C < 1 nat while EM crosses 0.5, and "fails" otherwise. Reported as counts; H2 passes (critique holds) for a family if it holds in ≥ 2/3 of runs. H1 and H2 are complementary by construction; both are reported.
- **H3 (the nat lives in the switch).** In runs where H1 holds, the step of maximum C lies where EM ∈ [0.2, 0.8], and C is back below 1 nat at the first evaluation with EM ≥ 0.98 (if reached). Pass if both hold in ≥ 2/3 of those runs.
- **H4 (not just hard items).** For ADD, C_strat ≥ 1 nat at some step in the onset window in ≥ 2/3 of runs where H1 holds.
- **H5 (early warning).** Debiased C first reaches 1 nat at a step before EM first reaches 0.5, in ≥ 2/3 of runs where H1 holds.
- **H6 (real LLMs, BIG-bench).** For each sub-task whose exact match (primary setting) crosses 0.5 between consecutive BIG-G sizes, debiased C ≥ 1 nat at the size just below or just above the crossing. Pass if this holds in ≥ half of such sub-tasks. If the logs cannot be downloaded from the cloud machine, H6 is reported as "not run" (not as a failure).
- **H7 (Pythia smoothness).** (a) LAMBADA accuracy as a function of ln(perplexity), pooled over all models and checkpoints with step ≥ 1000, is fitted by one logistic curve with R² ≥ 0.95. (b) For the 9 non-MMLU, non-CrowS tasks (lambada_openai, piqa, winogrande, wsc, arc_easy, arc_challenge, sciq, logiqa, and the MMLU average as one task), a logistic in log₁₀(parameters × tokens seen) fits with no residual larger than 4 binomial standard errors in ≥ 80 % of tasks. Pass of (a) and (b) means Pythia's abilities rise smoothly with compute.

**Overall verdict on "abilities switch on at one nat":** *supported* if H1 passes in ≥ 2 of the 3 own families **and** H6 passes; *partly supported* if exactly one of these two conditions holds; *not supported* if neither holds. If H6 is not run, the best possible verdict is "partly supported".

## Controls (fixed now)

1. Shuffle floor: every C reported with its 20-shuffle mean and SD.
2. Test-set size: C for ADD recomputed on a random half of the test items (estimate must agree within 0.2 nat at the peak).
3. Read-out: ADD with autoregressive decoding as a second read-out.
4. Seeds: each own-model run is repeated with 3 seeds; all numbers are per run, no cherry-picking.

## Exploratory (no pass/fail)

Onset step against width (ADD); peak C against L compared with (L − 1) ln 2; C on the training set for GROK (memorisation phase); per-digit order of learning; mechanism-level view if time allows.

Labels in the results: Pre-registered (pass/fail), Exploratory, Known (prior literature), Unexpected.

## Amendment A (4:04 PM ET, after reading the log format, before any BIG-bench statistic)

The BIG-bench logs hold, per model, sub-task and number of shots (0–3), the generated answer of every item (51 items per sub-task, 23 for 1-digit division). Implementation details fixed now: L = the longest target string in the sub-task; part j is the j-th character from the right; a position that both the output and the target lack counts as correct (so shorter answers are not penalised twice). Primary setting = 3 shots (the largest), T = 0. With 51 items per cell the shuffle floor is larger than for the own models; it is subtracted as written.

## Amendment B (written after the first ADD and IND runs and the BIG-bench table, so it is exploratory, not a pre-registered test)

What was seen: in own ADD and IND runs the parts are independent at every step (exact match equals the product of part accuracies to within 0.01, C below 0.01 nat). In BIG-bench, C passes one nat from 244m on, and the generated answers are mostly copies of the first listed choice. To check that the measure can detect coupling in a trained network at all, one **positive control** is added, fixed now before it is run:

- **SEL (selection by a hidden bit).** Input: 6 random bits, then two random 5-digit strings A and B. Output: A if the parity of the 6 bits is 0, else B (L = 5, teacher forcing). Same transformer as ADD with d = 64, 3 seeds, 3,000 steps, evaluation every 30 steps on 2,000 fresh items. Expectation: if the network commits to one string per item before it knows the parity, exact match sits near 0.5 with all-or-none parts and C near (L − 1) ln 2 = 2.77 nats; C must fall back towards 0 once the parity is learned.

Note to amendment B (same day, after the first 1,200 SEL steps under teacher forcing showed C below 0.01 nat): under teacher forcing the true first output digit tells the network which string is meant, so the later digits are informed by the answer itself and coupling cannot show. SEL is therefore restarted with the autoregressive greedy read-out reported beside teacher forcing (as for ADD). Both read-outs are reported.

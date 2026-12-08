# Study ABC1: the abc conjecture by three routes — results

Pre-registration: [ABC_PREREG.md](ABC_PREREG.md) (tests H1–H6, amendments A1 and A2). Code: `nprime abc --out DIR` (nprime/abc.py, abc_figs.py; about 5 min on 4 cores; `--quick` about 1 min). Results: `docs/results/ABC1_abc.json`. Paper: `docs/paper/abc/`.

Status of abc, stated neutrally: Mochizuki's IUT papers (Publ. RIMS 2021) claim a proof; Scholze and Stix (2018) point to a gap at IUT III Cor. 3.12, which Mochizuki disputes; Joshi has posted further preprints (2024–2025). The wider community does not accept the proof. Here abc is treated as open, and nothing below proves or disproves it.

| Test | What | Outcome |
|---|---|---|
| H1 | Exhaustive search for every hit with c < 10^9 (22,316; three more have c = 10^9 exactly) matches OEIS A216370 at every decade 10^1..10^9 | **Reproduced, pass** |
| H2 | Model 1 (independent primes): ratio to reference 14–17 at 10^4..10^18, no drift (×0.91) | **Fail** (level) |
| H2′ | Model 2 (+ powerful part ≤ number): ratio 0.26 → 6.9, drift ×12.7 | **Fail** |
| H2″ | Model 3 (+ 2 and 3 owned by one number): ratio 0.15 → 0.93, drift ×4.5 | **Fail** |
| H3 | Growth law hold-out (fit 10^4..10^12, test 10^13..10^18): exp(κ√(ln X/ln ln X)) within 0.5%, power law off by ×6.6. The hold-out counts were published before the study (a retrodiction on known data, not a forecast) | **Pass** |
| H4 | Tail q > 1.1..1.4 at 10^9 vs Model 2: ratios 0.86, 0.88, 0.78, 0.67. Registered convergence check of the all-c total: Model 1 count with q > 1.2 still growing at 10^100 (3.4·10^4, 2.5·10^7, 8.3·10^7 at 10^9, 10^50, 10^100); finiteness rests on an analytic argument | **Pass** on the tail (Model 3 low by ~×3); convergence check inconclusive |
| H5 | Hall triples, x ≤ 10^9, |x³ − y²| ≤ √x: 13 cases, 8 primitive; all meet the proven quality bound; qualities fall to 1.005 | **Pass** (bound), descriptive |
| H6 | Robert–Stewart–Tenenbaum ratio ρ ≤ 0.460 (de Weger's triple); max merit 10.2 | Descriptive |

What the routes agree on:

1. **Hits grow sub-polynomially.** The local exponent of the exact count falls at every decade (0.78 → 0.269). All three local models show the same fall (0.257 / 0.330 / 0.305 at 10^18). Fitted law: N(X) ≈ exp(−13.49 + 8.99 √(ln X / ln ln X)). **Prediction:** about 26.5 million hits with c < 10^19, 47.5 million with c < 10^20. Already known: ABC@Home (2012–2015) found 9,345,651 further triples with 10^18 ≤ c < 2^63, so at least 23,827,716 hits lie below 2^63; the law gives 26.0 million there (9% more). The 2^63 search is not stated to be complete, so this is a lower bound; if it is complete, the law overshoots. Note: OEIS A216370 lists 14,482,059 for c < 10^18, the project's table 14,482,065 (used here); the difference changes nothing quoted.
2. **High quality does not accumulate.** Largest quality per decade has no trend (1.63 at 10^7, 1.47 at 10^9); cube–square near-collisions give qualities → 1; no triple comes within a factor 2 of the RST bound.
3. **Negative result (Numerical).** Prime-by-prime heuristics bracket the count but cannot fix it: two primes and size limits move the level by ×15–100 while the shape stays put. Large hits (a ≥ 10^5) are rarer than independence predicts; small-a hits (a = 1, 9, 27, 32) are more common.

Link to Pillai (study P8): the measured gap-growth exponent 0.1585 vs 1/6 is the Hall exponent 1/2 seen in c = x³; Route 3 shows the same near-collisions are only weak abc hits.

Open next: counts above 10^18 to test the prediction; a model that treats p ≥ 5 exclusively too; the a-size split at 10^9.

Independent two-pass review (8 December 2026): docs/reviews/2026-12-08-final-six.md; paper now v1.2.

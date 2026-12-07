# Study M1: maximal prime gaps and Cramér's conjecture (pre-registration)

Registered 2026-12-07, before any model statistic below was computed. Author: Nihal Vellaramkallingal Sulaiman.

## Question

How large are the largest gaps between consecutive primes up to 10^20, and which probabilistic model describes them: Cramér's model, the Gallagher/Hardy–Littlewood (HL) model at orders 0, 1, 2 in 1/log x, or a Granville-type sieved model? Where should the next maximal gaps occur? No proof of Cramér's conjecture (g_n = O(log² p_n)) or of any statement about the limsup of g_n/log² p_n is claimed or possible from finite data.

## What the author had already seen (honesty statement)

* Study A1 (docs/results/A1_maxgaps.json) compared the largest gap in sixteen 10^10 windows with these models: Cramér and order 1 too high by about 80 in the median, order 2 too high by about 14.
* The list of 85 record (maximal) gaps, OEIS A002386/A005250, including records 81–85 found above 2^64 by the PGS search. The sizes of 81–85 were seen when the list was downloaded. The tests below are fixed in advance, use no fitted parameter, and freeze the models at 2^64 for test H2, but they are not blind to those five numbers.

## Data

1. Record gaps 1–85 (A002386 start primes), each re-verified here: start is prime (BPSW), the next prime is found by BPSW search, the gap exceeds the previous record. Records 1–80 (below 2^64) come from the exhaustive searches of Nicely, Oliveira e Silva–Herzog–Pardi and Nyman; 81–85 from the PGS search (exhaustive to about 10^20 by May 2026, not peer-reviewed).
2. New exact windows [H, H + 10^10) at H = 2·10^k and 5·10^k, k = 12..18 (14 windows, none used in A1), cut into blocks of 10^8; the largest gap starting in each block is recorded (1,400 block maxima).

## Models (all parameter-free)

Tail T(G; L) = probability that the gap after a prime near e^L is at least G.
* C: Cramér, T = (1 − 1/L)^(G−1).
* G0: Gallagher, gap law ∝ S(0,g) e^(−g/L).
* HL1: ∝ S(0,g) exp(−A(g)/L).
* HL2: ∝ S(0,g) exp(−A(g)/L + (B(g) − A(g)²/2)/L²) (the A1 second-order law; B beyond the computed range is extended as registered in the code, then flagged).
* GS(y): Granville-type sieved model: integers coprime to all primes ≤ y, each prime with probability c_y/L, c_y = ∏_{p≤y} p/(p−1); computed exactly over a full period for y ≤ 23.
Expected number of gaps ≥ G starting below x: N_G(x) = ∫_2^x T(G; log t) dt / log t (Poisson first-occurrence approximation).

## Tests

* H1 (records, method 1+2). For records k with p_k ≥ 10^6 and p_k < 2^64 (records 19–80, n = 62): U_k = N_{G_k}(p_k). Under a correct model U_k ≈ Exp(1), so mean ln U = −γ = −0.5772 (sd π/√6 per record). Statistic z = (mean ln U + γ)/(1.2825/√62). A model passes if |z| < 3. Expected: C, G0, HL1 fail with z > 3 (they predict large gaps too early); HL2 nearer 0. Records are not independent; a record-level jackknife is also reported.
* H2 (out of sample above 2^64, method 2). Models frozen at 2^64 (no data above). For the interval (2^64, 10^20]: PIT u = P_model(largest gap < 1724), 1724 being the largest gap found there; and the predicted number of new records there (observed: 4, records 81–84). A model is rejected if u < 0.01 or u > 0.99.
* H3 (fresh windows, method 3, extreme values). (a) GEV maximum-likelihood fit to standardised block maxima per window and pooled; expected shape ξ consistent with 0 (Gumbel) within 3 s.e. (b) PIT of each block maximum under each model, P(M < G) = exp(−n_b T(G; L)), n_b = primes in the block; KS test against uniform over the 1,400 blocks. A model passes at p > 0.01. Expected: C, G0, HL1 fail; HL2 is the best but may still fail.
* H4 (exploratory, not a test). Convergence of GS(y) in y and comparison with HL2 at L = 44; trend of g/log² p in the records; forecasts of where the next records (gap ≥ 1856, and first gaps ≥ 2000, 2500) should occur under each model, stated as falsifiable predictions.

## Decision rule

All tests above are reported in full, pass or fail. Anything not listed is labelled post hoc.

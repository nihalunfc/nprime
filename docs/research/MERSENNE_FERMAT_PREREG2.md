# Study U1, round 2: re-test of the p ≡ 1 (mod 8) lead on fresh data — pre-registration

Written and committed 2026-12-07 (commit time is the record), before the fresh data below were generated or examined.
Results go in `MERSENNE_FERMAT.md`, never into this file.

## The lead

Round 1 (exploratory M5b) found that the τ(p−1) enrichment of Mersenne prime exponents is carried by the 2-adic
valuation v2(p−1): 18 of the 40 exponents p ≥ 521 are ≡ 1 (mod 8) against 10.3 expected. That was found after
looking at the data, so it must be tested on data not used to find it.

## Fresh data (none of it was examined in round 1 for this question)

* R1 — Wagstaff primes (2^p+1)/3: every exponent p ≥ 100 in OEIS A000978 (complete below 10^7 per the OEIS notes;
  terms beyond 141079 are probable primes): 29 exponents. Our own PRP scan reproduced the list below 12,500.
* R2 — generalized repunit primes (b^p−1)/(b−1) for bases b = 3, 5, 6, 7, 10, 11, 12: our own PRP scan of every
  prime p in [30, P_b), P_b chosen so each base costs about the same (b·p bits ≈ constant). Every exponent found is used.

## Null model

For each exponent, a pool of up to 400 random primes within ±20%. Every pool member is equally likely, except that
members excluded by the exact k = 1 rule (q = 2p+1 prime and q divides the number) get weight 0. This is the round-1
"Euler-exact" null transferred to each family.

## Tests and decision rules (one-sided)

| id | statistic | the lead replicates if |
|---|---|---|
| R1 | number of Wagstaff exponents ≡ 1 (mod 8), Monte Carlo against the null | p < 0.05 |
| R2 | number of repunit exponents ≡ 1 (mod 8), all bases pooled | p < 0.05 |
| R3 | mean v2(p−1), R1 and R2 pooled | p < 0.05 |

If none of R1–R3 reaches p < 0.05, the round-1 lead is reported as not replicated. Per-base and per-residue tables
are reported as descriptive only.

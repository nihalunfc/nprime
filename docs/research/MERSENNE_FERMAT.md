# Study U1: Mersenne and Fermat prime heuristics, tested

Pre-registration: [MERSENNE_FERMAT_PREREG.md](MERSENNE_FERMAT_PREREG.md) (committed 20:48 UTC, before any test ran; first full run 21:00 UTC). Code: `nprime/mersenne.py` (`nprime mersenne`, about 3 minutes on 4 cores; `--quick` in CI). Figures and paper macros: `nprime/paper_mersenne.py` (`nprime mersenne-paper`). Results: `docs/results/U1_mersenne_fermat.json`. Paper draft: [docs/paper/mersenne-fermat](../paper/mersenne-fermat/).

No proof is claimed. Whether there are infinitely many Mersenne primes, and whether any Fermat prime exists beyond F4 = 65537, remain open. This study asks how well the standard heuristics fit everything now known, whether a sharper per-exponent heuristic is supported, and what a recently reported pattern in the exponents is made of.

## Data

The 52 known Mersenne prime exponents (GIMPS; latest 136,279,841, October 2024). GIMPS milestones on 2026-12-07: every exponent below 84,267,107 tested and verified, every exponent below 143,161,703 tested at least once. Our own Lucas–Lehmer run reproduces the list exactly up to p = 5000. Fermat status from Keller's tables. Everything else (sieves, trial division, BPSW, Proth and PRP tests) is computed here.

## Results

| id | test | result | verdict |
|---|---|---|---|
| M1 | rate of log2 p, 39 exponents in [500, 84,267,107) | 2.25 per doubling (95% CI 1.60–3.07); e^γ = 1.78 inside; observed 39 vs W4 expected 34.2, p = 0.45 | heuristic supported |
| M2 | exponential spacings of log2 p | KS (Lilliefors, Monte Carlo) p = 0.45; octave dispersion 0.70, p = 0.40 | supported |
| M3 | Wagstaff's mod-4 refinement | 26 of 39 are ≡ 1 (mod 4) vs 20.3 expected, p = 0.10 | consistent (an excess, not significant) |
| M4 | sharper per-exponent model S_K (K = 1000) | pre-registered rule met narrowly: gain over W4 = 1.65 nats, p = 0.048. The decomposition shows the whole gain is Euler's k = 1 theorem, which W4 only averages. The k ≥ 2 part: observed −0.74 vs −0.66 ± 1.08 if it carries no information and +0.40 if S_K were true, p = 0.54 | no measurable information beyond Euler; 40 exponents cannot tell the two apart |
| M5 | Domínguez (arXiv:2603.08994) τ(p−1) enrichment | replicated in our matched design: mean percentile 0.604 vs 0.513 ± 0.045, p = 0.021; conditional logit β = 1.28 ± 0.53 (p = 0.015) | replicated (same exponents, so not independent) |
| M5 | does S_K explain it? | no: S_K predicts a mean percentile of 0.512, and β stays 1.20 ± 0.53 (p = 0.023) with S_K as offset. Spearman ρ(S, log G) = −0.08 among random primes, the wrong sign | our pre-registered prediction failed |
| M6 | Mersenne factor law: P(q = 2kp+1 divides M_p) = 1/k for prime q ≡ ±1 (mod 8) | 9,424 exponents in [1000, 100000), every q < 2^32: 6,374 divisors vs 6,281 expected (ratio 1.015, z = 1.17); every k-decade within 2.2σ; no divisor in the wrong class mod 8 | law confirmed |
| F1 | Fermat factor law: P(k·2^n+1 divides some F_m) = 1/k, n − m − 2 geometric(1/2) | complete census k odd < 8192, 3 ≤ n ≤ 600 (44,618 primes): 53 divisors vs 53.7 expected, p = 0.99; excess χ² = 0.40, p = 0.94. Recovers 641 \| F5, 7·2^14+1 \| F12, 5·2^39+1 \| F36 and the rest | law confirmed |
| F2 | expected number of Fermat primes beyond F4 | sieve heuristic e^γ log2(B)/2^m given Keller's search floor: 2.8 × 10⁻⁸ (F33 alone 1.6 × 10⁻⁸); Boklan–Conway bound 8.2 × 10⁻¹⁰; ratio 34. Prior expectation for F5–F32: 0.89, so all 28 being composite had probability 0.41 | both heuristics: essentially zero |

### Added after the pre-registration (exploratory, labelled as such)

| id | question | result |
|---|---|---|
| M5b | which part of p − 1 carries the τ signal? | the 2-adic valuation v2(p−1): β = 0.21 ± 0.08 (p = 0.016). The factor 3 \| p−1: β = −0.29 (p = 0.36). With v2 in the model, the τ statistic falls to β = 0.84 ± 0.57 (not significant). By residue: 18 of 40 exponents are ≡ 1 (mod 8) vs 10.3 expected (χ² over the four classes p = 0.048, not significant after correcting for the five moduli tried) |
| W1 | does the same rate fit Wagstaff primes (2^p+1)/3? | own PRP scan of every odd prime p < 12,500 (finds exactly the known list 3 … 12391): 16 exponents in [100, 12500) vs 13.4 expected, rate 2.30 (CI 1.31–3.73), p = 0.55 |
| P | predictions (rate e^γ per doubling) | expected 0.86 new Mersenne primes between 143.2M and 200M (58% chance of at least one), 5.0 below 10^9, 5.9 between 10^9 and 10^10 |

## Round 2: the mod-8 lead re-tested on fresh data

Pre-registration: [MERSENNE_FERMAT_PREREG2.md](MERSENNE_FERMAT_PREREG2.md), committed 23:02 UTC before the fresh data were generated. Code: `nprime/mersenne_round2.py` (`nprime mersenne-round2`, 35 s on 4 cores). Results: `docs/results/U1b_round2.json`.

| id | data | ≡ 1 (mod 8): observed vs expected | p | mean v2(p−1) vs expected | p |
|---|---|---|---|---|---|
| R1 | 29 Wagstaff-prime exponents p ≥ 100 (OEIS A000978, complete below 10^7) | 7 vs 6.2 | 0.43 | 1.69 vs 1.91 | 0.82 |
| R2 | 34 repunit-prime exponents, bases 3, 5, 6, 7, 10, 11, 12, own PRP scan to ~10^4 bits | 6 vs 7.1 | 0.74 | 1.85 vs 1.88 | 0.55 |
| R3 | both pooled (63) | 13 vs 13.3 | 0.58 | 1.78 vs 1.89 | 0.77 |

**The lead does not replicate.** The round-1 excess of Mersenne exponents ≡ 1 (mod 8) is most simply a chance fluctuation. Descriptive only (not tested, no correction): 13 of the 29 Wagstaff exponents are ≡ 7 (mod 8) against 7.5 expected, a mirror image with p + 1 in place of p − 1. It would need its own pre-registered test on future Wagstaff primes.

## What this adds

1. A sharper per-exponent heuristic, written down and tested. It is the exact form of the sieve argument behind Wagstaff's mod-4 rule. On today's data it adds nothing measurable beyond Euler's k = 1 theorem, and a power calculation shows why: the expected gain is about one nat against a spread of about one nat, so roughly four times as many exponents would be needed.
2. An independent replication of the τ(p−1) enrichment, a test of the natural sieve explanation (which fails), and an exploratory decomposition that put the signal in the power of 2 dividing p − 1 (an excess of exponents ≡ 1 mod 8). A pre-registered re-test on 63 fresh exponents (Wagstaff and repunit primes) did not replicate it.
3. Both 1/k factor laws confirmed on complete censuses (6,374 Mersenne and 53 Fermat divisors), with the geometric law for n − m − 2 confirmed for Fermat divisors.
4. A side-by-side of the two ways to estimate the chance of a sixth Fermat prime. Both are negligible, but they differ by a factor of about 34 because they condition on different facts: Boklan and Conway on the congruence F_m ≡ 1 (mod 2^{2m}), the sieve estimate on the absence of small factors.

## Next

Re-run M3, M4 and M5b on each new Mersenne prime (each one adds about 2.5% to the sample); pre-register the Wagstaff ≡ 7 (mod 8) observation for future Wagstaff primes; replace Keller's 2001 search floor with current FermatSearch limits (the estimate depends only on log2 B).

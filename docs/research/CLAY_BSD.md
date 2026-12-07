# Clay problems, part BSD: the Birch and Swinnerton-Dyer conjecture on 1.28 million curves

Nihal Vellaramkallingal Sulaiman, Independent Researcher. N Prime, Clay problem track. First version, 7 December 2026.

Code: [`nprime/clay_bsd.py`](../../nprime/clay_bsd.py), `nprime clay --part bsd --out DIR` (about 10 minutes on 4 cores; `--quick` in about 25 s).
Data: J. E. Cremona's `allbsd` tables for every elliptic curve over Q with conductor N < 200,000 (1,282,361 curves in 876,914 isogeny classes), downloaded from <https://github.com/JohnCremona/ecdata> into a local cache; nothing is stored in this repository. All quoted numbers: `clay_bsd.json`. Figures: [`docs/figures/clay_bsd/`](../figures/clay_bsd/).

**What this is not.** Nothing here proves or disproves BSD. BSD is proven in no general case beyond analytic rank 0 and 1 (Gross–Zagier 1986, Kolyvagin 1988, plus later p-adic work on the leading term), and finiteness of Sha is unknown in rank ≥ 2. A table, however large, is evidence, not proof.

Labels: **Proven** (published theorem), **Exact** (computed here with no error beyond floating point), **Empirical** (measured on a seeded sample), **Reproduction** (our measurement of a known published result), **Conjecture**, **Open**, **New observation** (ours as far as we know, small).

## The conjecture in one paragraph

An elliptic curve E over Q has a group of rational points of rank r (the number of independent infinite-order points). Its L-function L(E,s) is built from the counts N_p = #E(F_p) = p + 1 − a_p. BSD says (i) L(E,s) vanishes at s = 1 to order exactly r, and (ii) the leading coefficient equals Ω · Reg · ∏c_p · #Sha / #T², where Sha is the Tate–Shafarevich group. Birch and Swinnerton-Dyer found it (1965) by plotting ∏_{p≤x} N_p/p and seeing it grow like (log x)^r.

## 1. Rank census (b01) — Reproduction

Of 876,914 isogeny classes: rank 0: 329,235; rank 1: 444,345; rank 2: 101,309; rank 3: 2,025 (no rank 4 below N = 200,000; the first is at 234,446). Average rank 0.745, and 0.779 in the last conductor bin; rank ≥ 2 is 13.5% of the last bin and still growing. The minimalist conjecture (Goldfeld, Katz–Sarnak) predicts average rank 1/2 and 0% rank ≥ 2 in the limit. Same tension as Bektemirov–Mazur–Stein–Watkins (2007) found on Cremona's smaller tables; ordering by naive height and much larger N is where the trend turns (Balakrishnan–Ho–Kaplan–Spicer–Stein–Weigandt 2016).

## 2. Our own L-values agree with the table to 15 digits (b02) — Exact

For 600 random isogeny-class representatives (300 of rank 0, 300 of rank 1, N > 1000) we count points on the minimal model mod every prime p ≤ 20,000 with our own numba code (a_p = p − #affine points, which also gives 0, ±1 at bad primes; Hasse bound holds for all 2.7 million counts), build a_n multiplicatively, and sum the rapidly convergent series L(E,1) = 2Σ a_n/n e^{−2πn/√N} and L'(E,1) = 2Σ a_n/n E₁(2πn/√N). Worst relative difference from Cremona's column: **4.7 × 10⁻¹⁵**, median 6.5 × 10⁻¹⁶. The left side of BSD is reproduced from scratch.

## 3. The BSD quotient is a perfect square on every curve (b03) — Exact over the table

For all 1,282,361 curves, Sha_an = L^{(r)}(1)/r! · #T² / (Ω · ∏c_p · Reg) is within 1.5 × 10⁻⁵ of an integer, matches the table's Sha column, and **every value is a perfect square** (1, 4, 9, …, 2209, 5625 = 75², the largest, on 165066d3). 90,196 curves have non-trivial analytic Sha. Squareness is forced by the Cassels–Tate pairing if Sha is finite; seeing it on a million curves is evidence for BSD, not a proof.

## 4. Sha statistics vs Delaunay's heuristic (b04) — Empirical

Share of curves with p² | #Sha (that is, p | #Sha[p∞] non-trivial), all N < 200k:

| | p = 2 | p = 3 | p = 5 | p = 7 |
|---|---|---|---|---|
| rank 0, data | 12.1% | 3.8% | 0.64% | 0.16% |
| rank 0, Delaunay limit | 58.1% | 36.1% | 20.7% | 14.5% |
| rank 1, data | 0.88% | 0.062% | 0.004% | 0.0009% |
| rank 1, Delaunay limit | 16.1% | 4.1% | 0.83% | 0.30% |

The data sit far below the Cohen–Lenstra–Delaunay limits and are still rising with N. The ratio data/limit falls steeply with p (rank 0: 0.21, 0.11, 0.031, 0.011). This is expected: #Sha is bounded by roughly √N, so at N < 2 × 10⁵ large p-parts are simply not yet possible, and Delaunay's limit is for curves ordered so that Sha can grow. Rank 1 Sha is rarer, in the predicted direction. **Not a test that can fail at this size** — recorded as a negative result for the method.

## 5. The original BSD picture, with our point counts (b05) — Reproduction

log ∏_{p≤x} N_p/p against log log x for 12 curves per rank: the lines fan out with slope ≈ rank.

## 6. The √2 test: Goldfeld's constant on 1,200 curves (b06) — Empirical, new as a large-sample check as far as we know

Goldfeld (1982) proved: if ∏_{p≤x} N_p/p ~ C (log x)^r, then L(E,s) satisfies the Riemann hypothesis, r = ord_{s=1} L(E,s), and **C = √2 · e^{rγ} · r! / L^{(r)}(E,1)**. Kuo–Murty (2005) and Conrad (2005) explain the √2 (it comes from the p² terms of the Euler product at the centre). We measured log(partial product / predicted) for 300 curves of each rank with x ≤ 20,000, averaged over x ∈ [5000, 20000]:

| rank | median log-ratio (with √2, e^{rγ}) | middle half | if the √2 were absent | if e^{rγ} were absent |
|---|---|---|---|---|
| 0 | −0.080 | [−0.43, 0.32] | +0.27 | −0.08 |
| 1 | +0.123 | [−0.15, 0.43] | +0.47 | +0.70 |
| 2 | −0.023 | [−0.25, 0.36] | +0.32 | +1.13 |
| 3 | −0.053 | [−0.25, 0.12] | +0.29 | +1.68 |

With Goldfeld's constant the medians sit within 0.12 of 0 for every rank; dropping the √2 moves every rank to +0.27…+0.47, and dropping e^{rγ} misses by up to 1.7 at rank 3. So the data pick out the conditional theorem's constant, including the √2. The spread per curve is large (±0.35) and a linear extrapolation in 1/log x is unstable (intercepts −0.41…+0.55), so this supports the constant but cannot measure it to better than ~10%.

## 7. How many primes do you need to read the rank? (b06 right, b07) — Empirical, new observation

Read the rank as the rounded least-squares slope of log ∏_{p≤x} N_p/p against log log x over 30 ≤ p ≤ x. Accuracy on the 1,200-curve sample: 37% (x = 100), 42% (300), 57% (1000), 62% (3000), 63% (10⁴), 63% (2 × 10⁴). It **plateaus near 63%**: slopes by true rank have medians −0.52, 1.30, 2.04, 3.37 with spreads 1.07, 0.69, 0.51, 0.32. Rank 0 is the hardest to read and is biased low. The approach to the asymptote is governed by the zeros of L(E,s) near the centre, so the error decays only like 1/log x; raw point counts reveal the rank far too slowly to replace L-function methods. (Mestre–Nagao-type sums used in machine-learning rank prediction face the same wall.)

## 8. Murmurations and their onset (b08) — Reproduction + Empirical

For all 20,728 isogeny classes with 5,000 ≤ N < 10,000 we computed a_p for every prime p < 15,000 (36 million point counts, 9 minutes on 4 cores) and averaged a_p/√p in bins of p/N. Even and odd rank give mirror-image oscillations (He–Lee–Oliver–Pozdnyakov 2022; Zubrilina 2023 proved the analogous density for modular forms). The even-rank average changes sign at p/N ≈ 0.11, 0.31, 0.67, 1.11. **Onset:** in random subsamples, the even-minus-odd gap over p/N ∈ (0.02, 0.3) reaches 3σ at about **400 curves** (signal-to-noise 0.6, 0.7, 1.1, 1.7, 3.9, 5.0, 6.3, 8.3 for 25 … 3,200 curves). Below a few hundred curves the murmuration is invisible; it is a collective property of the family, not of any single curve — the same "emergence at a scale" pattern as the project's emergence studies.

## What did not work

- Sha statistics cannot test Delaunay at N < 2 × 10⁵ (section 4).
- Extrapolating the Euler-product constant in 1/log x is unstable (section 6).
- Reading rank from primes alone plateaus at ~63% (section 7).

## Reproduce

```
pip install -e .[clay]   # python-sat for the P vs NP part
nprime clay --part bsd --out clay/        # downloads ~130 MB of allbsd files to ~/.cache/nprime/ecdata
nprime clay --part bsd --out clay/ --quick
```

## References

- B. J. Birch, H. P. F. Swinnerton-Dyer, Notes on elliptic curves II, J. reine angew. Math. 218 (1965).
- J. E. Cremona, Algorithms for Modular Elliptic Curves (2nd ed., CUP 1997) and the ecdata tables.
- D. Goldfeld, Sur les produits partiels eulériens attachés aux courbes elliptiques, C. R. Acad. Sci. Paris 294 (1982).
- W. Kuo, M. R. Murty, On a conjecture of Birch and Swinnerton-Dyer, Canad. J. Math. 57 (2005).
- K. Conrad, Partial Euler products on the critical line, Canad. J. Math. 57 (2005).
- B. H. Gross, D. Zagier, Heegner points and derivatives of L-series, Invent. Math. 84 (1986); V. Kolyvagin (1988).
- C. Delaunay, Heuristics on Tate–Shafarevich groups of elliptic curves defined over Q, Experiment. Math. 10 (2001).
- B. Bektemirov, B. Mazur, W. Stein, M. Watkins, Average ranks of elliptic curves: tension between data and conjecture, Bull. AMS 44 (2007).
- J. Balakrishnan, W. Ho, N. Kaplan, S. Spicer, W. Stein, J. Weigandt, Databases of elliptic curves ordered by height and distributions of Selmer groups and ranks, LMS J. Comput. Math. 19A (2016).
- Y.-H. He, K.-H. Lee, T. Oliver, A. Pozdnyakov, Murmurations of elliptic curves, Experiment. Math. (2024; arXiv:2204.10140).
- N. Zubrilina, Murmurations, arXiv:2310.07681 (2023).

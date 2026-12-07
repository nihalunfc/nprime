# Study P8: Pillai's conjecture with data

Pre-registration (committed before every count, with dated amendments): [PILLAI_PREREG.md](PILLAI_PREREG.md). Code: `nprime/pillai.py` (`nprime pillai --out DIR`, about 7 minutes on 4 cores; `--quick` about 20 s, in CI), figures `nprime/pillai_figs.py`, paper `docs/paper/pillai/` (filled from the results by `nprime/paper_pillai.py`). Results: `docs/results/P8_pillai.json`. Figures: `docs/figures/pillai/`.

Subject: S. S. Pillai (1901–1950). Pillai's conjecture: for every c ≥ 1, a^x − b^y = c (x, y ≥ 2) has finitely many solutions; equivalently the gaps between consecutive perfect powers tend to infinity. Only c = 1 is settled (Mihăilescu 2004, Catalan).

## Results

| Test | Criterion fixed in advance | Outcome | Status |
|---|---|---|---|
| H1 census of c ≤ 10⁴, values ≤ 10²¹ | descriptive | 1683 c with no solution, all ≡ 2 (mod 4); matches OEIS A074981 | Reproduced |
| H2 counting law N_{p,q}(X;U) ≈ (2U/pq) ln X, 16 exponent pairs | pooled ratio, per-pair band [0.85, 1.15], KS | pooled 1214 / 1223.3 = 0.992, χ² = 22.8 on 16 pairs (p = 0.12), KS p = 0.44; 5 small pairs outside the band | **Fail** by the per-pair band; the law itself holds (Numerical) |
| H3 smallest gap between consecutive perfect powers per dyadic block | slope in [0.14, 0.19], KS | slope 0.1585 (model 1/6), KS p = 0.022 | **Pass** |
| H4 Pillai's condition for Waring's g(k), k ≤ 10⁴ | no failure | no failure | **Pass** (Reproduction; known to 4.7·10⁸) |
| H5 occupancy, independent placement | error ≤ 0.03 in every bin | 0.030, up to 33σ | **Fail** |
| H5′ local densities, primes ≤ 13, c ∈ [10⁶, 4·10⁶] | every bin < 3σ | all within 0.3σ | **Pass** |
| H5″ same model, c ∈ [4·10⁶, 10⁸] | every bin < 3σ | drifts to −3.8σ | **Fail** |
| H5‴ local densities from primes ≤ c^{1/6}, c ∈ [10⁸, 4·10⁸] | every bin < 3σ | bins at +0.3, -0.0, -0.6, -1.4σ (P = 13 misses by up to 6.4σ, independent placement by up to 33σ; P = 31 overshoots by +2.0 to +2.9σ, still inside 3σ, so a somewhat larger cutoff is not yet excluded) | **Pass** (Numerical, unexpected) |
| H6 same rule, window c ∈ [10¹⁰, 10¹⁰ + 4·10⁸] (A6) | both bins < 3σ | +1.7σ, +1.9σ (2,866,554 pairs); fixed P = 13 and 19 miss by −6.7σ and −3.7σ, P = 31 by −1.7σ, P = 61 by +3.1σ | **Pass** (Numerical) |

### What is new (Candidate-new), what is known

1. **Counting law across exponent pairs.** For distinct primes p, q, the number of pairs with 0 < |a^p − b^q| ≤ U·max^{1−1/p−1/q} below X is about (2U/pq)·ln X. It is the direct extension of Elkies' heuristic for x³ − y² (Elkies 2000: δ log x), which it reproduces for (3, 2). We did not find the general form stated in the sources checked (Elkies 2000; Aanderaa–Kristensen–Ruud 2018; Waldschmidt's survey of Pillai's work; Bennett–Siksek 2021). Data: 16 pairs, values to 10⁴⁰. *Numerical.* The (2,3) pair runs about 15% low (188 found vs 221.0 expected to 10^24, p = 0.026), not significant after correcting for 16 pairs.
2. **Gap growth.** The smallest gap in [X, 2X) grows like X^{1/6} with exponentially distributed normalised minima, as the law predicts. The same law says why Hall's conjecture needs its ε: for every fixed U there are infinitely many pairs below U·X^{1/6}. *Numerical; heuristic known (Elkies).*
3. **Density 1/4 (Conjecture).** Every c that is not a difference of perfect powers is ≡ 2 (mod 4) (known, Reble). Among those, the represented c thin out: pairs with difference ≤ C number (1/8)·Σ I_{p,q}·C^{1/p+1/q}, I_{2,3} = 3.13976 (within 1.2% of the census at 10⁸: 1,960,479 found vs 1,937,753). So the non-differences should have natural density exactly 1/4. Not found in the literature checked; an unconditional proof seems to need control of integral points on all Mordell curves at once.
4. **Unexpected: arithmetic clustering.** The represented c ≡ 2 (mod 4) do not fall independently (up to 33σ off). They cluster by the local densities of y² = x³ + c: c ≡ 0, ±1 (mod 9) are hit 5/3 as often as other classes, with further structure mod 13, 25, 49. Only primes up to about c^{1/6} matter: using all primes to 151 overshoots by up to 19σ. The cutoff rule is fitted, then tested twice on new data (H5‴ at 10⁸–4·10⁸, H6 at 10¹⁰). No fixed cutoff fits every range: primes ≤ 13 fail above 10⁷, ≤ 19 fail at 10¹⁰, ≤ 31 fail between 4·10⁶ and 6·10⁷ (up to +4.0σ), larger ones overshoot. The cutoff has to grow with c. Heuristic reading: the pairs at size c come from bases a ≲ c^{1/3}, and a factor mod p² can only show once that range covers the residues (p² ≲ c^{1/3}). Not derived.
5. **Waring.** Pillai's condition holds for k ≤ 10⁴ (closest at k = 8093). Reproduction only.

### What this does not do

Finite search cannot confirm Pillai's conjecture. The model predicts about 2C/√(10⁷) (2,3)-solutions with |c| ≤ C beyond the 10²¹ bound: 0.06 for C ≤ 100, 6 for C ≤ 10⁴. Elkies (2000) searched x³ − y² far beyond our (2,3) range by lattice reduction; Fiorentini checked A074981 to 10²⁷. Our contribution is breadth (all exponent pairs, all c to 4·10⁸) and the occupancy analysis, not height.

## Figures

- `p01_census.png`: solutions per c ≤ 10⁴ and the count of c with none.
- `p02_counting_law.png`: observed vs expected per exponent pair; events against log X.
- `p03_gap_growth.png`: smallest gap per dyadic block vs X^{1/6}; Hall-normalised minima vs the exponential law.
- `p04_u_flat.png`: the normalised gaps u are uniform.
- `p05_occupancy.png`: share of represented c ≡ 2 (mod 4) against the three models; the mod-9 signature.

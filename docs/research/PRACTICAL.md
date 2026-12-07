# Phase 7D. N6 in practical systems

Nihal Vellaramkallingal Sulaiman, Independent Researcher. 7 December 2026.
Code: `nprime practical --out practical/` (nprime/practical.py, 21 s on 4 cores, needs 5,000 cached zeta zeros).
Figures: docs/figures/practical p01–p05. All numbers: practical.json.

N6 (adopted 7 December 2026) calls n prime when

    N6(n) = [n has no prime factor <= Q] x (psi'_T(n) - 1) * n * 4 sqrt(pi) / (T ln n)  >  1/2

It has a **periodic half** (the sieve, i.e. Chinese-remainder arithmetic) and a **spectral half**
(a sum over zeta zeros, i.e. a bank of tones in log-time). This phase asks where each half does useful
work in real engineering, and benchmarks it against the standard design.

## Summary

| | Use | Standard design | N6's role | Result |
|---|---|---|---|---|
| P1 | Choosing prime sizes (4G/5G Zadoff–Chu, PRACH 139/571/839/1151, diffusers, coded apertures, Costas, LPS graphs) | Miller–Rabin or a table | primality oracle | correct for every fixed standard size once K ≥ 1,000 zeros; picks the right ZC length for 96% of allocations 3–275 RB with 5,000 zeros (all up to 255 RB); about **100× slower** than Miller–Rabin |
| P2 | What a wrong call costs | — | — | a composite breaks every system: ZC cross-talk rises to 1/√(smallest factor), diffusers lose 83–94% of diffusion, MURA side-lobes 0 → 0.57–0.94 of peak, Costas property lost, Reed–Solomon over Z/N loses 100% of erasure patterns. N6's errors past its range are **mostly misses**, which are safe |
| P3 | Radar pulse positions | Golomb ruler (Erdős–Turán, needs a prime p) | N6 output used as pulse times | pulses at prime positions are **worse than random**: worst side-lobe 12 vs 3.4 (31 pulses); the prime-built Golomb ruler is ideal (1) |
| P4 | Multi-PRF range resolution | coprime or common-factor PRF sets | the sieve half (CRT) | primes give the largest range per pulse budget only among primes; **consecutive integers (n−1, n, n+1) beat primes**; with ±1-bin noise every pairwise-coprime set fails, common-factor sets survive (robust CRT) |
| P5 | Sonar waveforms | linear FM; hyperbolic FM | each zero term cos(γ ln t) is a hyperbolic-FM chirp | Doppler-tolerant (0.93 at 37 m/s vs 0.37 for LFM), but **any** γ gives that; a bank with rates = zeta zeros has less cross-talk than GUE or Poisson, still far worse than uniform spacing (0) |

**Bottom line.** N6 works as a correct primality oracle for every prime size fixed in current
standards, and it fails *safe* past its range, but it costs about 100× a Miller–Rabin test, so in a
real system its job is better done by Miller–Rabin. Its two halves map onto known engineering
(CRT range resolution, hyperbolic-FM sonar). Neither half, used directly as a design, beats the standard
design. What the systems need is the prime *size* (a field, a cyclic group, a Gauss sum), not the
prime *positions*.

## P1. N6 as a design-size oracle

Sizes that must be prime: LTE/NR PRACH root sequences 139 and 839, NR 571 and 1151; Schroeder diffusers
7–31; MURA apertures 5–61; Welch Costas p = 11–61; LPS graphs p, q ≡ 1 mod 4 up to 73. Uplink reference
signals use a Zadoff–Chu length equal to the **largest prime below M = 12 N_RB** (LTE TS 36.211 §5.5.1.1;
NR low-PAPR sequences use the same rule).

| zeros K | T | first wrong call | false primes ≤ 3,500 | missed primes ≤ 3,500 | ZC length correct for N_RB 3–275 |
|---|---|---|---|---|---|
| 250 | 471 | 173 | 4 | 268 | 30% (up to 17 RB) |
| 500 | 811 | 331 | 6 (1369, 2209, …) | 247 | 34% (up to 27 RB) |
| 1,000 | 1,419 | 653 | 2 (1369 = 37², 2209 = 47²) | 204 | 44% (up to 56 RB) |
| 2,000 | 2,515 | 1,259 | 1 (2209) | 147 | 60% (up to 104 RB) |
| 5,000 | 5,448 | 3,061 | 0 | 18 | 96% (up to 255 RB) |

(Q = 31.) Every fixed size in the list is classified correctly from K = 1,000 on (571, 839, 1151 need it;
the others are below 37² = 1,369 where the sieve half alone is exact).

**Fails safe.** Past its range N6 almost only *misses* primes. A miss makes "largest prime below M"
return a smaller prime, which is still a valid Zadoff–Chu length. Of the wrong ZC picks, 97–98% are
still prime for K = 500–2,000, 100% at K = 5,000 (83% at K = 250). With 5,000 zeros N6 never handed a system a composite below 3,500.
The false primes that do occur at smaller K are squares of the first primes past Q (37², 47²): the
spectral score of p² is ½ by construction, exactly at the threshold.

**Cost.** One decision: N6 96 µs (vectorised, 5,000 zeros = 10,000 flops), Miller–Rabin 0.84 µs,
trial division 1.4 µs (Python, same machine). The full NR allocation range (12 × 275 = 3,300) needs
about 5,500–6,000 zeros.

## P2. What a wrong call costs

| prime vs composite | ZC worst cross (ideal 1/√p) | QRD worst diffusion | MURA side-lobe/peak | Welch Costas worst overlap | RS over Z/N erasures lost |
|---|---|---|---|---|---|
| 29 vs 25 = 5² | 0.186 vs 0.447 | 1.00 vs 0.17 | 0 vs 0.94 | 1 vs 4 | 0 vs 100% |
| 31 vs 35 = 5·7 | 0.180 vs 0.447 | 1.00 vs 0.12 | 0 vs 0.57 | 1 vs 22 | 0 vs 100% |
| 59 vs 55 = 5·11 | 0.130 vs 0.447 | 1.00 vs 0.07 | 0 vs 0.60 | 1 vs 34 | 0 vs 100% |
| 61 vs 65 = 5·13 | 0.128 vs 0.447 | 1.00 vs 0.06 | 0 vs 0.61 | 1 vs 52 | 0 vs 100% |
| 613 vs 611 = 13·47 | 0.040 vs 0.277 | | | | 0 vs 100% |
| 647 vs 649 = 11·59 | 0.039 vs 0.302 | | | | 0 vs 100% |
| 1367 vs 1369 = 37² | 0.027 vs 0.164 | | | | |
| 2207 vs 2209 = 47² | 0.021 vs 0.146 | | | | |

The small composites are hypothetical (N6 with Q ≥ 7 never accepts them); 611, 649, 1369 and 2209 are
composites N6 actually accepted at small K. For Zadoff–Chu the worst cross-correlation of a composite
length is exactly 1/√(smallest prime factor) in every case tested, consistent with the known analysis of
composite-length Zadoff–Chu sequences (Popović 1992). Reed–Solomon over Z/N with
k ≈ N/3 data symbols: for composite N almost every set of k evaluation points contains two points
congruent modulo a factor, so the Vandermonde system cannot be inverted.

## P3. Radar pulse trains

A pulse train's range side-lobe is the largest number of pulse pairs that share one delay; 1 is ideal
(a Golomb ruler). The Erdős–Turán ruler 2pk + (k² mod p) needs p prime and is always ideal (checked
p = 5–31). Using N6's *output*, pulses at the prime positions, is the worst choice except uniform spacing:
31 pulses give a side-lobe of 12, random positions 3.4. Over a window of 30,000 numbers the prime train's
worst side-lobe (945) is 3.6× random (261), and the worst delays are primorials (30, 210, 2,310): the
Hardy–Littlewood correlations of the primes, which make prime positions a poor code.

## P4. Multi-PRF range resolution (the sieve half)

A pulse-Doppler radar measures range modulo several pulse-repetition counts m_i and recovers it by the
Chinese remainder theorem, up to lcm(m_i). This is the arithmetic of N6's sieve half.

| set | sum | unambiguous range | correct with ±1-bin noise |
|---|---|---|---|
| primes 7, 11, 13 | 31 | 1,001 | 0% |
| coprime 8, 9, 11 | 28 | 792 | 0% |
| primes 29, 31, 37 | 97 | 33,263 | 0% |
| coprime 27, 32, 35 | 94 | 30,240 | 0% |
| non-coprime 30, 32, 36 | 98 | 1,440 | 93% |
| 6 × (3, 5, 7) = 18, 30, 42 | 90 | 630 | 99.9% |
| 4 × (7, 11, 13) = 28, 44, 52 | 124 | 4,004 | 79% |

Only pairwise coprimality matters, not primality: for a fixed budget S = m1 + m2 + m3 the largest range
always came from three consecutive integers (9, 10, 11 → 990; 29, 30, 31 → 26,970; 39, 40, 41 →
63,960), never from three primes. And the exact CRT is fragile: one bin of error makes every coprime set
ambiguous. Sets with a common factor M times coprime parts tolerate it, which is the robust-CRT design
used in practice (Wang & Xia 2010). Primes are then used for the coprime parts, which is the honest
place for N6's sieve half.

## P5. The spectral half as a sonar waveform

Each term of N6's zero sum, x^{iγ} = exp(iγ ln x), is a hyperbolic-FM (HFM) chirp: instantaneous
frequency γ/(2πt). HFM is Doppler-invariant (Kroszczynski 1969; used by bats and in active sonar).

*Doppler tolerance* (zero no. 1,000, γ = 1,419, band 113–226 Hz over 1 s, c = 1,500 m/s): matched-filter
peak 0.97 at 15 m/s and 0.93 at 37 m/s, against 0.58 and 0.37 for linear FM in the same band. This is
the known HFM property; the value of γ plays no role.

*Multi-user bank.* K users each get a chirp rate γ_k; in log-time u = ln t the chirps are tones, and a
Doppler shift only moves u, so cross-talk between users is |sinc(Δγ U/2)| at every closing speed. With the
same mean spacing:

| users | zeta zeros | GUE | Poisson | uniform |
|---|---|---|---|---|
| 8 | 0.62 | 0.69 | 0.93 | 0 |
| 32 | 0.82 | 0.86 | 1.00 | 0 |
| 128 | 0.92 | 0.95 | 1.00 | 0 |

Zeros beat random spectra because they repel (no near-collisions), but uniform spacing is exactly
orthogonal, so the zeros are not a useful channel plan.

## Unexpected findings (flagged)

1. **N6 fails safe.** Past its exact range it misses primes rather than inventing them (0 false primes
   below 3,500 with 5,000 zeros; 18 misses). For "largest prime below M" design rules that is harmless.
2. **Primes are not the best CRT moduli.** Consecutive integers give a larger unambiguous range than
   primes of the same total size, and coprime sets are the least robust to noise. Known in robust-CRT work,
   but contrary to the common "use prime PRFs" rule of thumb.
3. **Zeta zeros look slightly more rigid than GUE at these heights.** Share of spacings below ¼ of the
   mean: 0.98% for zeros 500–5,000 vs 1.7% for GUE and 22% for Poisson. This matches the known
   finite-height correction to the zero statistics (Bogomolny, Bohigas, Leboeuf & Monastra 2006), not a
   new effect.
4. **The worst delays of a prime pulse train are primorials** (30, 210, 2,310), a direct, visible
   readout of the Hardy–Littlewood singular series.

## References

3GPP TS 36.211 (LTE) §5.5.1.1 and §5.7.2; 3GPP TS 38.211 (NR) §5.2.2 and §6.3.3.1.
Zadoff–Chu: Chu, IEEE Trans. IT 18 (1972); Popović, IEEE Trans. IT 38 (1992).
Schroeder, J. Acoust. Soc. Am. 57 (1975). Gottesman & Fenimore, Appl. Opt. 28 (1989).
Welch / Costas, Proc. IEEE 72 (1984). Erdős & Turán, J. London Math. Soc. 16 (1941).
Lubotzky, Phillips & Sarnak, Combinatorica 8 (1988). Reed & Solomon, J. SIAM 8 (1960).
Wang & Xia, IEEE Trans. Signal Process. 58 (2010) (robust CRT).
Kroszczynski, Proc. IEE 116 (1969) (hyperbolic FM).
Bogomolny, Bohigas, Leboeuf & Monastra, J. Phys. A 39 (2006) 10743.
Hardy & Littlewood, Acta Math. 44 (1923).

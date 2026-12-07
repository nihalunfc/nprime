# Phase 7: Kaprekar's unexplained patterns

Nihal Vellaramkallingal Sulaiman (Independent Researcher), 7 December 2026.

D. R. Kaprekar (1905–1986), a school teacher in Devlali, found the 6174 routine (1949),
self or "Colombian" numbers (1949/1963), Kaprekar numbers (297² = 88209, 88 + 209 = 297),
Demlo numbers and Harshad numbers. Most of these were published as recreations and left
without explanation. This study asks, for each one: what is the full structure in every
base, why does it hold, and where (if anywhere) do the primes enter?

Run it: `nprime kaprekar --out DIR` (about 10 minutes on 4 cores; `--quick` for CI).
Engine: `nprime/kaprekar_core.py` reduces the n-digit routine to the vector of digit
differences d_i = a_i − a_{n+1−i} (k = ⌊n/2⌋ numbers), so a base-3000 four-digit sweep is
9 million states instead of 8·10¹³ numbers.

## Pre-registered tests

Written before the confirmatory runs. "Exploratory" means the pattern was found on that
range; "confirmatory" means the range was run only after the statement was fixed.

| id | statement | exploratory range | confirmatory range | label |
|----|-----------|-------------------|--------------------|-------|
| K1 | 2-digit routine in base B: with B+1 = 2^e·u (u odd), the nonzero cycles are, for each divisor d > 1 of u, φ(d)/(2λ(d)) cycles of length λ(d), λ(d) = least m with 2^m ≡ ±1 (mod d) | B ≤ 50 | every B ≤ 3000 | theorem (proof in the paper) |
| K2 | The share of primes p for which base p−1 has a single 2-digit cycle tends to 3A/2 = 0.560934 (A = Artin's constant) | – | all 11,078,936 odd primes < 2·10⁸, pass if \|z\| < 4 | conditional on GRH (Hooley) |
| K3a | Chen–Ono–Schwartz–Thakur (2026) Thm 4.4: odd-base 4-digit cycle counts | – | every odd B ≤ 1500 | known, reproduced |
| K3b | Even-base decomposition: for B = 2^e·u, u odd ≥ 5, the 4-digit cycles of base B are those of the odd base u plus one cycle of length e+1 when u \| 2^e − 1, plus one of length 2(e+1) when u = 5 and e ≡ 2 (mod 4); u = 3: one cycle of length 3(e+1) if e is odd, cycles of lengths e+1 and 2(e+1) if e is even; u = 1 (B = 2^e ≥ 4): see the paper | even B ≤ 1500 | even B 1502–3000 | conjecture |
| K4 | K3b + COST Cor. 27 imply the COST remark: the even bases with a unique 4-digit cycle are exactly 2^{2n+1}·3, 2^{2n+1}·5, 2^{3n±1}·7 | – | every even B ≤ 3000 | follows from K3b |
| K5a | 5 digits, odd B ≥ 15: a unique terminal cycle iff B ≡ 3 or 5 (mod 6); a fixed point (2B/3, B/3) when B ≡ 3, a 4-cycle when B ≡ 5 | B ≤ 60 | 61 ≤ B ≤ 800 | existence proved (symbolic), uniqueness conjecture |
| K5b | 7 digits, B ≥ 20: a unique terminal cycle iff B ≡ 2 or 3 (mod 4) (4-cycle, 8-cycle) | B ≤ 60 | 61 ≤ B ≤ 130 | existence proved (symbolic), uniqueness conjecture |
| K6 | Self numbers in even base b ≥ 8 have density (b−2)(b+1)/(b²(b−1)); in base 10 that is 22/225 = 0.0977… | fitted on b = 8, 10, 12, 16 (base 6 was in the exploratory set; at full precision it misses by 3.8·10⁻⁶, so it is excluded and reported) | b = 14, 18, 20, 22, 24, 30 (and 100) to 10⁹ | refuted in round 2 (true density exceeds it by ~b^−b) |
| K7 | Being a self number is blind to primality: the count of self primes ≤ 10⁹ matches the residue-class prediction (mod 990), \|z\| < 4 | – | ≤ 10⁹ | null result |
| K8 | Kaprekar numbers for 10ⁿ − 1: count = 2^ω(10ⁿ−1) (Iannucci 2000) | – | n ≤ 14 (brute force n ≤ 5) | known, reproduced |

## Results (full run)

See the page https://nihalsulaiman.com/n-prime/kaprekar/ and `results.json` from the run.
Headlines:

1. **Where primes enter Kaprekar's routine:** only through the projective order of 2
   modulo the odd part of B+1 (2 digits) or of B (4 digits). A single cycle needs that
   number to be a prime p with ⟨2, −1⟩ = (ℤ/p)*, which happens for a share 3A/2 of primes
   under GRH; measured 0.560921 vs 0.560934 on 11 million primes (z ≈ −0.1).
2. **Even bases (4 digits)** split into the odd-base structure (projective doubling,
   COST 2026) plus a small, explicit set of "2-adic" cycles. This explains the numerical
   remark in COST 2026 about which even bases have a unique cycle.
3. **New infinite families** of unique Kaprekar cycles: 5 digits in odd bases ≡ 3, 5 mod 6,
   7 digits in bases ≡ 2, 3 mod 4. The cycles are proved to exist for every such base;
   that every number falls into them is verified, not proved.
4. **Self numbers (refuted in round 2, see below):** in even bases b ≥ 8 the density appeared to be the rational number
   (b−2)(b+1)/(b²(b−1)); base 2 is different and is known to be transcendental
   (Troi–Zannier); bases 4 and 6 also miss it. Whether this closed form is already in Finch (2003, §2.24) or in
   Troi–Zannier (1995) we could not check: the texts were not accessible to us.
5. **Null results:** self primes are prime-blind; Harshad primes are only the one-digit
   primes; Demlo numbers are squares of repunits and never prime; the base-10 Kaprekar
   constants carry no prime structure of their own.

## Literature checked

Kaprekar 1949, 1955; Hasse–Prichett 1978; Prichett 1978; Eldridge–Sagong 1988;
Yamagami–Matsui 2018, 2019; Thakur 2019; arXiv:2101.09708 (2- and 3-digit, base m);
Kay–Downes-Ward 2022 (JIS, odd bases) and arXiv:2408.12257 (even bases);
Chen–Ono–Schwartz–Thakur, arXiv:2606.20439 / JIS 29 (2026), "Four-digit Kaprekar dynamics in odd bases".
Self numbers: Kaprekar 1963; Recamán 1974; Guaraldo 1978; Zannier 1982; Troi–Zannier 1995, 1999;
Finch 2003 §2.24; OEIS A003052, A010061, A242403, A400107; Triana 2026.
Kaprekar numbers: Iannucci 2000 (JIS 3, 00.1.2).

## Round 2 (7 December 2026, evening): proofs by another route

nihal asked for proofs by other routes. The self-number density was attacked through collisions
of f(m) = m + s(m) (`nprime/selfdensity.py`, `nprime selfdensity`).

- Two preimages m < m + d of one x need s(m + d) = s(m) − d, so adding d to m must carry exactly
  c = (d + s(d))/(b − 1) times. Every pair or triple density is therefore the probability of an exact
  carry pattern, an exact fraction.
- Exact identity (Theorem): for j ≤ b the pair density at gap j(b − 1) is
  P_j = (b − 1) j b^−(j+2) ((b − j) + (j − 1)/b).
- The K6 number (b − 2)(b + 1)/(b²(b − 1)) is exactly Σ_{j ≥ 1} P_j with this two-digit expression
  continued to all j. For j > b the real terms differ, which is why K6 looked exact to 8 digits.
- Bounds: P − T ≤ δ_b ≤ P (P = all pairs, T = all triples), computed exactly with tails below b^−18.
  Base 10: 0.0977777777880577… ≤ δ₁₀ ≤ 0.0977777777896397…, so δ₁₀ exceeds 22/225 by at least
  1.028·10⁻¹¹. Base 8 by ≥ 7.77·10⁻⁹, base 12 by ≥ 9.53·10⁻¹⁵.
- **K6 is refuted** (computer-assisted). The 10⁹ counts could not see a difference this small.
- Why bases 4 and 6 break: x with three preimages have density 2·10⁻⁴ (b = 4) and 4·10⁻⁷ (b = 6),
  and the leading pair terms differ more; in base 10 triples exist too but only at density 1.6·10⁻¹².
- The even-base 4-digit rule (K3b) was not proved in this round.

# Phase 7E: why the chakravala is so efficient

Brahmagupta (628) and Jayadeva / Bhaskara II (1150) solved x² − dy² = 1 with the cyclic method (chakravala).
`nprime chakravala` measures it exactly against the regular continued fraction (RCF) for every non-square d up to a bound.

```
nprime chakravala --upto 5e7 --out chakravala/   # about 30 min on 4 cores
nprime chakravala --quick --out /tmp/ck          # d <= 1e5, about 10 s (CI)
```

Output: `chakravala.json` (all numbers) and figures `k01_ratio.png` … `k04_growth.png`. Nothing is stored in the repo.

## What it checks

| Id | Claim | Status |
|---|---|---|
| L1 | C(d) = R(d) − S(d): chakravala triples = RCF steps to the +1 solution minus Σ⌊(m+1)/2⌋ over runs of m ones | Known (Ayyangar; Matthews–Robertson 2011). Checked for every d |
| L2 | Σ C / Σ R → log₂φ = 0.6942419… | Conjectured (Matthews–Robertson–White 2010); heuristic = ratio of Lévy constants |
| B | 1/2 ≤ C/R ≤ 1 for each d, both sharp | Elementary proof in the paper |
| L3 | Bhaskara's stop values k ∈ {−1, ±2, ±4} sit only at √ε, √(2ε), 2√ε, 2ε^(1/6), 2ε^(1/3) | Proved in the paper |
| L3p | For primes p ≡ 1, 3, 7 (mod 8), Bhaskara's stop is exactly the middle: B = (C − 2)/2 | Verified for every prime in range. Proved for p ≡ 3 (mod 4), p ≥ 7 (p = 3 stops at once, C = 1), via the mirror α ↦ ε·|conj α| (paper v1.1, section 6), given the mirror condition (checked for all d ≤ 200,000); p ≡ 1 (mod 8) also needs "no tie at the middle" (observed). Arithmetic steps machine-checked in Lean ([PROOFS.md](PROOFS.md)) |
| M | Mirror condition and tie re-merging | Checked for every d ≤ 200,000 (ties: 12,956, all re-merge after one step) |
| G | Compose at any k with (a + b√d)²/k integral: always correct, stops at the middle | Measured |
| V | Variants of step rule × start × stop, and the RCF with the same stop rules | Measured (table in the paper) |
| F | Scatter of S at fixed period length vs Gauss model | Negative result: doubling holds but half-periods are calmer than random; cap effect and start effect (P(q₁ = 1) = 1/2) identified, rest open |

Paper source: `docs/paper/chakravala/` (`python make_numbers.py chakravala.json` writes `numbers.tex`, `pooled.tex`, `variants.tex`; then `pdflatex main.tex` twice).

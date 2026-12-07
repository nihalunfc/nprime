# Study M1: maximal prime gaps and Cramér's conjecture (results)

Pre-registration: [MAXGAP_PREREG.md](MAXGAP_PREREG.md). Paper: [docs/paper/maxgaps](../paper/maxgaps). Data: [M1_maxgaps.json](../results/M1_maxgaps.json). Run: `nprime maxgaps --work DIR` (~15 min on 4 cores).

## Data
* 85 record gaps (OEIS A002386) re-verified with BPSW: 1–80 below 2^64, 81–85 from the PGS search to ~1e20 (largest 1854 at 1.014e20).
* 14 fresh windows of 1e10 at 2e12…5e18, 1,400 block maxima, 3,990,625,423 primes. Largest 786 at 5,000,000,002,122,122,273.

## Registered results (Table 1 of the paper)
| model | H1 mean ln U (target −0.577) | z | H2 u (frozen at 2^64) | H3 KS p |
|---|---|---|---|---|
| Cramér | 2.77 | 20.5 | <1e-6 | 1e-300 |
| Gallagher | 3.23 | 23.4 | <1e-6 | 0 |
| HL order 1 | 3.37 | 24.2 | <1e-6 | 0 |
| sieved y=23 | 0.59 | 7.2 | 0.012 | 1e-26 |
| HL order 2 | 0.34 | 5.6 | 0.16 | 6e-13 |
| HL order 3 (post hoc, k3 extrapolated past g=640) | −0.31 | 1.7 | 0.35 | 0.12 |
| EVT fit (post hoc, fresh windows only) | −0.40 | 1.1 | 0.28 | 0.15 |

## Findings
1. Cramér's model puts records ~28× too early (in its own count units) at all heights checked; frozen at 2^64 it predicts max ≈1912 by 1e20 (found: 1724).
2. Two independent routes give the same tail: the Hardy–Littlewood factorial-cumulant law to third order (number theory, no fit to gap data) and a Gumbel fit to block maxima (statistics, no number theory). GEV shape ξ = −0.05 ± 0.08; Gumbel scale ≈ 0.88 log x + 1.4, below Cramér's log x.
3. Why: k2(g) = −½ g log g + O(g) (exact to g=2400; heuristic from Montgomery–Soundararajan), so the tail scale is log x − ½ log g, giving G(x) ≈ L² − 2L log L, the empirical Wolf / Kourbatov–Wolf form (Cramér: L² − L log L).
4. Forecast (after 1.014e20): first gap ≥1856 median 4.0e20 (80% 1.8–7.4e20); first ≥2000 near 2.1–2.3e21.
5. Nothing here decides Cramér's conjecture or Granville's 2e^−γ; the data are consistent with G(x) ≤ log² x (max ratio 0.9206).

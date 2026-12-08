# Independent checks: The abc conjecture by three routes (v1.1 -> v1.2)

Written for the 8 December 2026 review; none imports `nprime`. Run single-threaded (`OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1`).

| Script | Checks | Output |
|---|---|---|
| `hits_bruteforce.py 1e5` | Every coprime pair a < b, c <= 10^5 tested directly (no radical pruning) | `out_bruteforce_1e5.txt`: 1, 6, 31, 120, 418 hits below 10^1..10^5 (matches) |
| `hits_radwalk.py 1e9` | Own exhaustive search (radical-ordered walk, own sieve, own dedup rule), c <= 10^9 | `out_radwalk_1e9.txt`: 1, 6, 31, 120, 418, 1268, 3499, 8987, 22316 below 10^1..10^9 (matches paper and OEIS A216370); 3 further hits with c = 10^9 exactly (22,319 with c <= 10^9); tails q > 1.1/1.2/1.3/1.4/1.5 = 3693/706/144/34/4; top-8 table identical; max rho 0.4605 and max merit 10.177 at de Weger's triple; per-decade max q identical. 1e8 run: `out_radwalk_1e8.txt` (7 hits with c = 10^8 exactly, as Martin–Miao state). |
| `hall_search.py 1e9` | All x <= 10^9 with 0 < abs(x^3 - y^2) <= sqrt(x), numpy mod-2^64 evaluation, Python-integer re-check, sympy factorisation | `out_hall_1e9.txt`: 13 cases, 8 primitive (non-primitive: 8158, 367806, 720114, 154319269, 384242766); every q and bound as in Table 4; every q >= bound; rad <= abs(k)xy |
| `model1_count.py` | Model 1 (independent primes) re-implemented: own grid (h = 0.01), own integration | `out_model1.txt`: ratio to reference 14.42, 16.03, 17.08, 16.70 at 10^4, 10^6, 10^9, 10^12 (paper 14.38, 16.01, 17.06, 16.68) |
| `growth_fit.py` | Refit of the three growth forms on 10^4..10^12; hold-out errors; predictions; both published values at 10^18; comparison with ABC@Home's 2012–2015 extension to 2^63 | `out_growth.txt`: kappa 8.988, ln A -13.490, hold-out within 0.48%, power law x6.60; 26.51M at 10^19, 47.52M at 10^20; law 25.96M at 2^63 vs 23,827,716 triples found (law 9.0% higher); 10^18 value 14,482,059 vs 14,482,065 changes nothing |

Sources fetched for the reference counts: OEIS A216370 (b-file: 14482059 at n = 18), Wikipedia "abc conjecture" table (14,482,065 at 10^18), de Smit's Leiden page (9,345,651 further triples with 10^18 <= c < 2^63, 2012–2015, completeness not claimed), Geuze–de Smit NAW 2007 (table to 10^12, matches).

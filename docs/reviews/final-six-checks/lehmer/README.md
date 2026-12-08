# Independent checks: Lehmer's totient problem paper (v1.1 -> v1.2), 8 Dec 2026

None of these scripts imports `nprime`. Own numpy sieve (`sieve_util.py`); gmpy2 `mpfr` for interval
arithmetic; sympy for factorisation and the symbolic identity. Run from this directory with
`OMP_NUM_THREADS=1`.

| Script | Checks | Output (paper value) |
|---|---|---|
| `cyclic_bound.py` at Q = 5..23, 5..31, 5..53, 5..67 -> `out_small.txt`; first rows: `23 3 1e6`, `31 3 1e6` | cyclic-set bound, 3 ∤ n, k ≥ 3, small Q | 1462 (80 sets), 1462 (192 sets); study code at the same Q: 1462, 1462 |
| `cyclic_bound.py 53 2 1e5` | k ≥ 2, Q = 5..53 | 11 (paper 11) |
| `cyclic_bound.py 53 3 1e6` | k ≥ 3, Q = 5..53, 2760 sets | 1991, T = {5,7,13,17,19,23,37} (paper 1991; equals Hagis 1988 for k = 3) |
| `cyclic_bound.py 67 3 2e6` | k ≥ 3, Q = 5..67, 13,440 sets | 2482 (study code 2482) |
| `cyclic_bound.py 89 3 2e6` -> `out_q89_k3.txt` | k ≥ 3, Q = 5..89, 203,520 sets | 4787, same best T (paper/JSON 4787) |
| `cyclic_bound_binned.py 53 4 1e8` -> `out_q53_k4.txt` | k ≥ 4, Q = 5..53, complete | 951,980, T = ∅, last prime 14,690,483; product 4.00000023 vs 3.99999996 one term earlier (interval arithmetic) (paper 951,980) |
| `three_divides.py 1e8`, `400000114` -> `out_three_*.txt` | 3 \| n bound at small scans | 1,769,842 at 1e8 (`nprime lehmer --quick`: 1,769,842); 6,554,300 at 4e8+114 (JSON trajectory first point 6,554,300). Closest T stays 0.152 in log below target; Mertens growth to 4e11 about 0.09 |
| `misc_checks.py` -> `out_misc.txt` | log10 n bounds, Dusart step, no-cyclicity count, greedy sequences, Lemma 4 identities | 22,723.28; 6,378,106.98; 3 \| n: 50,433,243,899.27 (all match); 33 primes 5..149 (paper said "about 35"); greedy from 3: 153,903 terms to 10,853,963 (= Pinch); from 5: 100,470 to 5,160,959; identities true |
| `carmichael_fermat.py 1e8`, `1e9` -> `out_carm_1e9.txt` | Carmichael numbers via base-2 Fermat + Korselt on full factorisation (different method from the study's sieve) | 2057 / 5597 base-2 psp; C = 1, 7, 16, 43, 105, 255, 646 (match); no D = 1; min D = 3 at 1729; max n/φ = 1.937531 at 62745, (n−1)/φ = 31/16; Σ1/M to 1e9 = 1.6577 (JSON decades: 1.6577) |

Not redone: k ≥ 3 at Q = 5..101 (783,360 sets; 5370), the 3 | n scan to 3.98e11, Carmichael numbers
from 1e9 to 1e12 (8241 matches OEIS A055553 / Pinch).

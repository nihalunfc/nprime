# Independent checks: applied and Clay papers (7 December 2026)

Written separately from the study code; run from the repository root.

| script | checks | result |
|---|---|---|
| `zeta_zeros_parallel.py 5000 data/zeta_zeros.npy` | first 5,000 zeta zeros (mpmath, 4 processes, ~6 min) | gamma_5000 = 5447.862 |
| `n6_check.py` | N6 Table 2 of the N6 paper, zeros-alone range, Q = 7/31/97 (nature paper) | identical to the papers |
| `clock_check.py` | clock-sieve first error over 30 seeds per jitter | medians 675, 297, 105, 43; fit 2.48 sigma^-0.816 |
| `onset_check.py` | onset-depth formula vs graph distance, 12 random graphs x 5 seeds | 12/12 |
| `perc_check.py` | percolation twin test (4x), G(N, c/N) | N* = 363, 2035, 17517, 63730 at eps = 0.2, 0.1, 0.05, 0.03 |
| `xor_check.py` | 3-XORSAT window on a fine alpha grid | W ~ N^-0.57 (proven N^-1/2) |
| `twosat_check.py` | 2-SAT window on a fine alpha grid (uses study C1's decider) | W ~ N^-0.316 |
| `hodge_check.py 25 35` | non-pair Hodge characters on X_m^4 by brute force | 2880, 4320 = 144(m-5) |
| `bt_check.py` | Banach-Tarski and Pythagorean rotation pairs on spherical harmonics | max 0.8652 (l = 30, l <= 58, no breaks); 0.890, 5 breaks |
| `j_check.py` | Cardy onset of j - 744 and p(n) | 5%: level 18; 10%: every level from 1; p(n) 10%: 1599 |

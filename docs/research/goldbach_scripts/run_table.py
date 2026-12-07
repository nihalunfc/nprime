import sys, time, numpy as np
from nprime.goldbach import goldbach_table, direct_count, goldbach_table as gt
from nprime.sieve import is_prime_table
N = int(float(sys.argv[1]))
t = time.time()
G = goldbach_table(N)
print("table", N, time.time() - t, "s fft err", gt.last_fft_err, flush=True)
np.save(f"/home/claude/work/G_{sys.argv[1]}.npy", G)
isp = is_prime_table(N + 1)
rng = np.random.default_rng(1)
idx = np.concatenate([np.arange(2, 3000), rng.integers(3000, N // 2, 40)])
bad = 0
for n in idx:
    d = direct_count(2 * int(n), isp)
    if d != int(G[n]): bad += 1; print("MISMATCH", 2*n, d, G[n])
print("checked", idx.size, "mismatches", bad, time.time() - t)
print("G(100)", G[50], "G(1000)", G[500], "G(1e6)", G[500000])

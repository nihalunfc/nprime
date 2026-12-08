"""Independent check (review 2026-12-08): 2D sprinkling vs transitive percolation, link-fraction twin
information with more replicas than check_gravity.py (1000 per side, percolation p tuned on 200).
Does not import nprime."""
import math
import numpy as np
exec(open(__file__.replace("check_causal_2d.py", "check_gravity.py")).read().split('print("== 3. Causal sets ==")')[1].split("for N in (4, 6, 8, 12):")[0])
for N in (24, 32, 40, 48, 64):
    a = np.array([stats(sprinkle(N, 2)) for _ in range(1000)])
    target = a[:, 0].mean()
    lo, hi = 1e-4, 0.95
    for _ in range(18):
        mid = math.sqrt(lo * hi)
        if np.mean([stats(perc(N, mid))[0] for _ in range(200)]) < target:
            lo = mid
        else:
            hi = mid
    b = np.array([stats(perc(N, math.sqrt(lo * hi))) for _ in range(1000)])
    print("  d=2 N=%d  ordering %.3f vs %.3f  link fraction %.3f vs %.3f  Gaussian twin %.2f" % (N, target, b[:, 0].mean(), a[:, 1].mean(), b[:, 1].mean(), gkl(a[:, 1], b[:, 1])), flush=True)

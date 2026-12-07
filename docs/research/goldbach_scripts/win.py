import numpy as np, time, sys
from nprime.goldbach import goldbach_window
for x in [10**9, 10**10]:
    t = time.time()
    w = goldbach_window(x, B=1 << 23, progress=lambda i, n: print(x, i, n, time.time() - t, flush=True))
    np.save(f"W_{x}.npy", w.astype(np.uint32))
    print("done", x, time.time() - t, flush=True)

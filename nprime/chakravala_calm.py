"""Why half-periods of sqrt(d) are calmer than random digits (chakravala study, fluctuations).

The saving count S (quotients the chakravala skips) of Gauss-typical digit strings has
sd = 0.284 sqrt(L) per half-period of length L. S is negatively correlated (about -0.47) with the
log-size of the continuant, sum -ln T^i(x). For sqrt(d) the size of the answer is pinned near its
maximum for long periods, so the right null model fixes both L and the size. Conditioning on the
size (linear regression residual, exact for a Gaussian limit) gives sd = 0.250 sqrt(L).
    python -m nprime.chakravala_calm -> docs/results/CH_calm.json
"""
import json, math
import numpy as np


def simulate(L, M=100_000, seed=2):
    rng = np.random.default_rng(seed)
    x = 2 ** rng.random(M) - 1           # Gauss measure
    S = np.zeros(M); Lg = np.zeros(M); run = np.zeros(M)
    for _ in range(L):
        x = np.clip(x, 1e-15, None)
        a = np.floor(1 / x); Lg += -np.log(x)
        one = a == 1
        S += np.where(one, 0, (run + 1) // 2); run = np.where(one, run + 1, 0)
        x = 1 / x - a
        x = np.where(rng.random(M) < 1e-3, 2 ** rng.random(M) - 1, x)   # refresh against float collapse
    S += (run + 1) // 2
    r = float(np.corrcoef(S, Lg)[0, 1])
    sd = float(S.std() / math.sqrt(L))
    return dict(L=L, sd_over_sqrtL=sd, corr_with_size=r, conditional_sd_over_sqrtL=sd * math.sqrt(1 - r * r))


if __name__ == "__main__":
    rows = [simulate(L) for L in (100, 1000)]
    json.dump(rows, open("docs/results/CH_calm.json", "w"), indent=1)
    for r in rows: print(r)

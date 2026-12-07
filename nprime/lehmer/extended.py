"""Long runs behind the headline bounds (minutes to an hour on 4 cores).

  k3:     three.run(small = primes 5..101, with3=False, k_min=3, y_max=2e6)   ~5 min
  three:  three.run(y_max=Y) for case 3 | n (default SMALL, chunk 4e8)         ~35 min to 4e11
  greedy: greedy(3, False), greedy(4, True)  (Pinch's 153,903-term check)

log10 n for case 3 | n uses Dusart's bounds instead of a second sieve pass:
the j-th prime = 2 (mod 3) is at least the j-th prime p_j, so
log n >= log 3 + theta(p_{K-1}),  p_m >= m(ln m + ln ln m - 1)  (m >= 2),
theta(x) >= x (1 - 0.2/ln^2 x)  (x >= 3,594,641).
"""
from __future__ import annotations

import math
import re

from . import three
from .greedy import greedy
from .study import log10_product_smallest


def log10_n_three(K: int) -> float:
    m = K - 1
    p = m * (math.log(m) + math.log(math.log(m)) - 1)
    assert p >= 3594641
    th = p * (1 - 0.2 / math.log(p) ** 2)
    return math.log10(3) + th / math.log(10)


def trajectory(log_path):
    ys, ks = [], []
    for line in open(log_path):
        m = re.search(r"y=([0-9.e+]+).*min K so far ([0-9,]+)", line)
        if m:
            ys.append(float(m.group(1)))
            ks.append(int(m.group(2).replace(",", "")))
    return ys, ks


def run(three_log=None, three_y=None, rerun_k3=True):
    from sympy import primerange
    out = {}
    if rerun_k3:
        S = tuple(primerange(5, 102))
        r = three.run(y_max=int(2e6), chunk=int(2e6), small=S, with3=False, k_min=3, log=lambda s: None)
        out["k3"] = {k: r[k] for k in ("omega_lower_bound", "complete", "best_T", "last_prime", "n_subsets")}
        out["k3"]["log10_n_lower_bound"] = log10_product_smallest(r["omega_lower_bound"], False)
    if three_log:
        ys, ks = trajectory(three_log)
        K, y = ks[-1], ys[-1]
    else:
        r = three.run(y_max=int(three_y), chunk=int(4e8), log=lambda s: None)
        K, y = r["omega_lower_bound"], r["y_reached"]
        ys, ks = [y], [K]
    i = next((j for j, k in enumerate(ks) if k >= 4e7), None)
    out["three"] = {"omega_lower_bound": K, "y": y, "log10_n_lower_bound": log10_n_three(K),
                    "y_at_4e7": ys[i] if i is not None else None,
                    "trajectory": list(zip(ys[::10], ks[::10]))}
    out["greedy_k3_from5"] = greedy(3, False, 10 ** 7)
    out["greedy_k3_from3_pinch"] = greedy(3, True, 11_000_000)
    return out

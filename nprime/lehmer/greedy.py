"""Greedy cyclic sequences: the ceiling of any cyclicity-plus-size bound.

Starting from `start`, add each next prime p (in the allowed residue class)
unless p = 1 (mod q) for a prime q already chosen.  The result is a cyclic
set, so the number of terms it needs before prod p/(p-1) exceeds k is an
upper bound for the least size of ANY cyclic set reaching k.  No argument
that uses only cyclicity and n/phi(n) > k can prove more than that.
"""
from __future__ import annotations

import math
import numpy as np


def spf_table(N):
    spf = np.zeros(N + 1, dtype=np.int32)
    for i in range(2, int(N ** 0.5) + 1):
        if spf[i] == 0:
            spf[i * i::i][spf[i * i::i] == 0] = i
    idx = np.nonzero(spf == 0)[0]
    spf[idx] = idx
    return spf


def greedy(k_min, with3, y_max=10 ** 7):
    spf = spf_table(y_max)
    chosen = np.zeros(y_max + 1, dtype=bool)
    lg = math.log(1.5) if with3 else 0.0
    cnt = 1 if with3 else 0
    if with3:
        chosen[3] = True
    target = math.log(k_min)
    for p in range(5, y_max + 1, 2):
        if spf[p] != p or p % 3 == 0 or (with3 and p % 3 != 2):
            continue
        m = p - 1
        bad = False
        while m > 1:
            q = spf[m]
            if chosen[q]:
                bad = True
                break
            while m % q == 0:
                m //= q
        if bad:
            continue
        chosen[p] = True
        cnt += 1
        lg += math.log1p(1.0 / (p - 1))
        if lg > target:
            return {"terms": cnt, "last_prime": p}
    return {"terms": None, "count_at_y": cnt, "product_at_y": math.exp(lg), "y": y_max}

"""Own segmented prime sieve (numpy), independent of nprime.sieve."""
import numpy as np


def small_primes(n):
    s = np.ones(n + 1, dtype=bool); s[:2] = False
    for i in range(2, int(n ** 0.5) + 1):
        if s[i]:
            s[i * i::i] = False
    return np.nonzero(s)[0]


def primes_upto(n, seg=10 ** 7):
    base = small_primes(int(n ** 0.5) + 1)
    out = []
    for lo in range(0, n + 1, seg):
        hi = min(lo + seg, n + 1)
        s = np.ones(hi - lo, dtype=bool)
        if lo == 0:
            s[:2] = False
        for p in base:
            if p * p >= hi:
                break
            st = max(p * p, ((lo + p - 1) // p) * p)
            s[st - lo::p] = False
        out.append(np.nonzero(s)[0].astype(np.int64) + lo)
    return np.concatenate(out)

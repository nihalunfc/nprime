"""A lighter N6 (practical page, open part "faster N6, fewer zeros per call").

N6(n) = [n has no prime factor <= Q, or n <= Q] * S_T(n), with S_T the zero sum over the first
K zeta zeros. Which numbers need the zeros at all? A number below Q^2 with no factor up to Q
is prime, so for n < Q^2 the sieve half alone is exact and K = 0 zeros suffice. The zeros are
only needed to reject Q-rough composites, the smallest of which is the square of the first
prime above Q.

For the 3GPP range (n <= 3,300) this measures, for each Q, the fewest zeros that give no error
on 2..X, and the cost per decision against Miller-Rabin.

    python -m nprime.n6_light ZEROS.npy -> docs/results/N6_light.json
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from .sieve import is_prime_table, primes_between
from .nature import n6_score
from .practical import miller_rabin


def errors(n, isp, zeros, Q):
    if zeros.size == 0:
        ps = [int(p) for p in primes_between(2, Q + 1)]
        rough = np.ones(n.size, bool)
        for p in ps:
            rough &= (n % p != 0) | (n == p)
        call = rough
    else:
        s, _ = n6_score(n, zeros, Q)
        call = s > 0.5
    return int((call != isp).sum())


def min_zeros(n, isp, Z, Q, Ks):
    if errors(n, isp, np.zeros(0), Q) == 0:
        return 0
    for K in Ks:
        if errors(n, isp, Z[:K], Q) == 0:
            return int(K)
    return None


def per_call_us(fn, xs, reps=3):
    best = 1e9
    for _ in range(reps):
        t = time.perf_counter()
        for x in xs:
            fn(x)
        best = min(best, (time.perf_counter() - t) / len(xs) * 1e6)
    return best


def run(Z, X=3300):
    n = np.arange(2, X + 1)
    isp = is_prime_table(X + 1)[2:]
    Ks = list(range(25, Z.size + 1, 25))
    rows = []
    for Q in (2, 3, 5, 7, 11, 13, 17, 23, 31, 41, 47, 53, 59):
        nxt = int(primes_between(Q + 1, 2 * Q + 10)[0])
        rows.append(dict(Q=Q, first_rough_composite=nxt * nxt,
                         sieve_only_errors=errors(n, isp, np.zeros(0), Q),
                         min_zeros=min_zeros(n, isp, Z, Q, Ks)))
    xs = list(range(3001, 3300))
    pr59 = [int(p) for p in primes_between(2, 60)]
    sieve_light = lambda m: all(m % p for p in pr59 if p * p <= m) if m > 1 else False
    t_mr = per_call_us(miller_rabin, xs)
    t_light = per_call_us(sieve_light, xs)
    z1000 = Z[:1000]
    t_n6 = per_call_us(lambda m: n6_score(np.array([m]), z1000, 31), xs[:60], reps=2)
    return dict(X=X, K_available=int(Z.size), T_max=float(Z.max()), rows=rows,
                us_per_call=dict(miller_rabin=t_mr, n6_light_Q59_no_zeros=t_light, n6_Q31_K1000=t_n6))


if __name__ == "__main__":
    Z = np.load(sys.argv[1])
    r = run(Z)
    out = Path(__file__).resolve().parents[1] / "docs" / "results" / "N6_light.json"
    out.write_text(json.dumps(r, indent=1))
    for row in r["rows"]:
        print(row)
    print(r["us_per_call"])

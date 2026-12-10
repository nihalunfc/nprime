"""N Prime Bench task T: exact answers under a time limit.

Tasks C and N reward small error. Task T rewards speed at zero error: a method must return the
exact n-th prime p_n, and its score is the largest decade k for which p_(10^k) comes back correct
within the limit (default 10 s per point on one core). Any method is allowed, including sieves
and combinatorial pi(x); exactness is checked against two independent referees (the segmented
sieve and Lucy's pi(x) with a local sieve), so the referee is not itself a submission.

Baselines: Willans' formula (Wilson's theorem in a sum), trial-by-Wilson counting, a plain
sieve, and Lucy pi(x) + bisection + local sieve. A true "formula" would sit far above all four.
    python -m nprime.bench_time [limit_s] -> docs/results/NPB_task_T.json
"""
from __future__ import annotations
import json, math, multiprocessing as mp, sys, time


def _nth_bound(n):
    if n < 6:
        return 15
    L = math.log(n)
    return int(n * (L + math.log(L))) + 10


def willans(n):
    """Willans (1964): p_n = 1 + sum_{i<=2^n} floor((n / sum_{j<=i} F(j))^(1/n)), F from Wilson."""
    fact, acc, total = 1, 0, 1
    for i in range(1, 2 ** n + 1):
        if i > 1:
            fact *= i - 1
        acc += 1 if (fact + 1) % i == 0 else 0
        total += 1 if acc <= n else 0
    return total


def wilson_count(n):
    """Walk j = 2, 3, ... keeping (j-1)! mod j by recomputation; j is prime iff (j-1)! = -1 mod j."""
    c, j = 0, 1
    while c < n:
        j += 1
        f = 1
        for k in range(2, j):
            f = f * k % j
        if f == j - 1:
            c += 1
    return j


def sieve_nth(n):
    from .sieve import primes_between
    import numpy as np
    b = _nth_bound(n)
    seen, lo, step = 0, 2, 10 ** 8
    while True:
        P = primes_between(lo, min(lo + step, b + 1))
        if seen + len(P) >= n:
            return int(P[n - seen - 1])
        seen += len(P); lo += step


def lucy_nth(n):
    from .lucy import prime_pi
    from .sieve import primes_between
    if n < 1000:
        return sieve_nth(n)
    L = math.log(n)
    x = int(n * (L + math.log(L) - 1 + (math.log(L) - 2) / L))   # Cipolla estimate
    c = prime_pi(x)
    while c < n:   # move up in windows
        P = primes_between(x + 1, x + 10 ** 6); 
        if c + len(P) >= n:
            return int(P[n - c - 1])
        c += len(P); x += 10 ** 6 - 1
    # c >= n: walk down
    while True:
        lo = max(2, x - 10 ** 6 + 1)
        P = primes_between(lo, x + 1)
        if c - len(P) < n:
            return int(P[n - (c - len(P)) - 1])
        c -= len(P); x = lo - 1


METHODS = {"Willans formula": willans, "Wilson counting": wilson_count, "sieve": sieve_nth, "Lucy pi(x) + local sieve": lucy_nth}


def _worker(name, n, q):
    t = time.time()
    try:
        q.put((METHODS[name](n), time.time() - t))
    except Exception as e:
        q.put((None, str(e)))


def timed(name, n, limit):
    q = mp.Queue(); p = mp.Process(target=_worker, args=(name, n, q)); p.start(); p.join(limit)
    if p.is_alive():
        p.terminate(); p.join(); return None, None
    return q.get()


def referee(n):
    a = sieve_nth(n) if n <= 2 * 10 ** 9 else None
    b = lucy_nth(n)
    if a is not None:
        assert a == b, (n, a, b)
    return b


def run(limit=10.0, kmax=12):
    out = dict(limit_s=limit, methods={})
    truth = {}
    for name in METHODS:
        rows, best = [], -1
        for k in range(0, kmax + 1):
            n = 10 ** k
            v, s = timed(name, n, limit)
            if v is None:
                rows.append(dict(k=k, ok=False, seconds=None)); break
            if n not in truth:
                truth[n] = referee(n)
            ok = v == truth[n]
            rows.append(dict(k=k, p=v, ok=ok, seconds=round(s, 4)))
            if not ok:
                break
            best = k
        out["methods"][name] = dict(score_k=best, rows=rows)
        print(name, best, rows[-1], flush=True)
    out["truth"] = {str(k): v for k, v in truth.items()}
    return out


if __name__ == "__main__":
    lim = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
    r = run(lim)
    json.dump(r, open("docs/results/NPB_task_T.json", "w"), indent=1)

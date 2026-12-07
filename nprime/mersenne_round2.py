"""Study U1, round 2: re-test of the p = 1 (mod 8) lead on fresh data.

Pre-registration: docs/research/MERSENNE_FERMAT_PREREG2.md.
R1: Wagstaff prime exponents (OEIS A000978, p >= 100, complete below 10^7).
R2: generalized repunit primes (b^p - 1)/(b - 1), b in {3, 5, 6, 7, 10, 11, 12}, own PRP scan.
R3: mean v2(p - 1), R1 and R2 pooled.
Null: matched pools of primes within +-20%, uniform except exact exclusion by q = 2p + 1.
"""
from __future__ import annotations

import json
import math
import os
import time
from multiprocessing import Pool

import numpy as np

WAGSTAFF = [3, 5, 7, 11, 13, 17, 19, 23, 31, 43, 61, 79, 101, 127, 167, 191, 199, 313, 347, 701, 1709, 2617,
            3539, 5807, 10501, 10691, 11279, 12391, 14479, 42737, 83339, 95369, 117239, 127031, 138937, 141079,
            267017, 269987, 374321, 986191, 4031399]   # OEIS A000978 (read 2026-12-07)
BASES = [3, 5, 6, 7, 10, 11, 12]
BITS = 10000   # per-base scan limit: p * log2(b) < BITS


def _v2(n):
    return (n & -n).bit_length() - 1


def _rep(args):
    import gmpy2
    b, p = args
    n = (gmpy2.mpz(b) ** p - 1) // (b - 1)
    return b, p, bool(gmpy2.is_prime(n, 1))


def scan_repunits(workers=4, bits=BITS, pmin=30):
    from .sieve import primes_between
    jobs = []
    for b in BASES:
        hi = int(bits / math.log2(b))
        for p in primes_between(pmin, hi):
            jobs.append((b, int(p)))
    jobs.sort(key=lambda t: -t[1] * math.log2(t[0]))
    with Pool(workers) as P_:
        res = P_.map(_rep, jobs, chunksize=2)
    out = {b: sorted(p for bb, p, ok in res if bb == b and ok) for b in BASES}
    lim = {b: int(bits / math.log2(b)) for b in BASES}
    return out, lim


def _excluded(kind, b, p):
    """Exact k = 1 rule: q = 2p+1 prime and q divides the number."""
    import gmpy2
    q = 2 * p + 1
    if not gmpy2.is_prime(q):
        return False
    if kind == "wagstaff":
        return pow(2, p, q) == q - 1
    if (b - 1) % q == 0:
        return False
    return pow(b, p, q) == 1


def _pool(primes, p, size, rng):
    c = primes[(primes >= 0.8 * p) & (primes <= 1.2 * p)]
    c = c[c != p]
    if len(c) > size:
        c = rng.choice(c, size, replace=False)
    return [int(x) for x in c]


def run(out, quick=False, workers=4, sims=20000, seed=7):
    from .sieve import primes_between
    t0 = time.time()
    rng = np.random.default_rng(seed)
    os.makedirs(out, exist_ok=True)
    primes = primes_between(2, 5_000_000).astype(np.int64)
    bits = 3000 if quick else BITS
    rep, lim = scan_repunits(workers, bits)
    print("repunit scan", round(time.time() - t0, 1))
    sets = [("wagstaff", 2, p) for p in WAGSTAFF if p >= 100 and p < 10 ** 7]
    for b in BASES:
        sets += [("repunit", b, p) for p in rep[b]]
    rows = []
    for kind, b, p in sets:
        pool = _pool(primes, p, 400, rng)
        ok = np.array([not _excluded(kind, b, c) for c in pool], float)
        w = ok / ok.sum()
        rows.append(dict(kind=kind, b=b, p=p, mod8=p % 8, v2=_v2(p - 1),
                         pool_mod8=np.array([c % 8 for c in pool]), pool_v2=np.array([_v2(c - 1) for c in pool]),
                         w=w, excluded_self=_excluded(kind, b, p)))

    def test(sel):
        R = [r for r in rows if sel(r)]
        obs1 = sum(r["mod8"] == 1 for r in R)
        obsv = float(np.mean([r["v2"] for r in R]))
        s1 = np.zeros(sims); sv = np.zeros(sims)
        exp8 = np.zeros(8)
        for r in R:
            idx = rng.choice(len(r["w"]), size=sims, p=r["w"])
            s1 += (r["pool_mod8"][idx] == 1)
            sv += r["pool_v2"][idx]
            for m in (1, 3, 5, 7):
                exp8[m] += float(np.sum(r["w"][r["pool_mod8"] == m]))
        sv /= len(R)
        obs8 = [int(sum(r["mod8"] == m for r in R)) for m in (1, 3, 5, 7)]
        return dict(n=len(R), obs_1mod8=int(obs1), exp_1mod8=float(s1.mean()), p_1mod8=float(np.mean(s1 >= obs1)),
                    mean_v2=obsv, exp_mean_v2=float(sv.mean()), p_v2=float(np.mean(sv >= obsv)),
                    mod8_observed=obs8, mod8_expected=[float(exp8[m]) for m in (1, 3, 5, 7)])
    res = dict(prereg="docs/research/MERSENNE_FERMAT_PREREG2.md", started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               bits=bits, repunit_limits=lim, repunit_exponents={str(b): rep[b] for b in BASES},
               wagstaff_exponents=[p for (k, b, p) in sets if k == "wagstaff"],
               R1=test(lambda r: r["kind"] == "wagstaff"),
               R2=test(lambda r: r["kind"] == "repunit"),
               R3=test(lambda r: True),
               per_base={str(b): test(lambda r, b=b: r["kind"] == "repunit" and r["b"] == b) for b in BASES if len(rep[b]) >= 3},
               self_excluded=[(r["kind"], r["b"], r["p"]) for r in rows if r["excluded_self"]])
    res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(os.path.join(out, "round2.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    return res

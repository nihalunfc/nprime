"""Recheck the certificates of Goymer's Grimm census to 1e16 with our own code (Erdős #375).

Input: matching-cases.jsonl from the census release, doi 10.5281/zenodo.24638529
(folder research-export-census-1e16-20261116). For every archived prime gap: both ends are
consecutive primes, the listed members are exactly the smooth ones, every factor list is
complete, and the assigned primes are distinct divisors. Then the number of archived gaps is
compared with our own counts in docs/results/erdos.json, block by block.

Run from the repository root: python -m nprime.erdos.census_check matching-cases.jsonl
"""

import json
import sys
import time

import gmpy2
import numpy as np
from multiprocessing import Pool
from numba import njit

sv = np.ones(2000, bool)
sv[:2] = False
for i in range(2, 45):
    sv[i * i :: i] = False
PR = np.nonzero(sv)[0].astype(np.int64)


@njit
def smooth(left, right, PR):
    k = right - left - 1
    rem = np.arange(left + 1, right)
    for p in PR:
        if p > k:
            break
        s = (-(left + 1)) % p
        for i in range(s, k, p):
            while rem[i] % p == 0:
                rem[i] //= p
    return np.nonzero(rem == 1)[0]


def one(line):
    d = json.loads(line)
    L, R = d["left"], d["right"]
    k = R - L - 1
    bad = []
    if not gmpy2.is_prime(L) or gmpy2.next_prime(L) != R:
        bad.append("primes")
    if smooth(L, R, PR).tolist() != sorted(r["offset"] for r in d["rows"]):
        bad.append("smooth")
    a = [r["assigned"] for r in d["rows"]]
    if len(set(a)) != len(a):
        bad.append("distinct")
    for r in d["rows"]:
        n = L + 1 + r["offset"]
        m = n
        for p in r["factors"]:
            if n % p or not gmpy2.is_prime(p):
                bad.append("factor")
            while m % p == 0:
                m //= p
        if m != 1 or r["assigned"] not in r["factors"]:
            bad.append("support")
    return L, k, len(a), bad


def main(F):
    t = time.time()
    smooth(8, 11, PR)
    with Pool(4) as P, open(F) as f:
        res = P.map(one, f, chunksize=5000)
    bad = [r for r in res if r[3]]
    print(
        "certs",
        len(res),
        "distinct gaps",
        len({r[0] for r in res}),
        "bad",
        len(bad),
        bad[:3],
        "secs",
        round(time.time() - t),
    )
    L = np.array(sorted(r[0] for r in res))
    count = lambda a, b: int(np.searchsorted(L, b) - np.searchsorted(L, a))
    R = json.load(open("docs/results/erdos.json"))
    low = R["grimm_low"]
    print(
        "low range: census",
        count(low["lo"], low["hi"]),
        "ours",
        low["runs_needing_matching"],
        "(ours includes the run 8, 9, 10)",
    )
    eq = [count(c["lo"], c["hi"]) == c["runs_needing_matching"] for c in R["grimm_high_chunks"]]
    print("blocks of 2.5e10 from 1e12 that agree:", sum(eq), "of", len(eq))


if __name__ == "__main__":
    main(sys.argv[1])

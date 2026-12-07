import math

from nprime import opn


def _sig(n):
    s = 0
    for d in range(1, math.isqrt(n) + 1):
        if n % d == 0:
            s += d + (n // d if d * d != n else 0)
    return s


def test_sigma_sieve_matches_brute_force():
    import numpy as np
    pr = opn.small_primes(2000)
    rem = np.empty(400, np.int64)
    sg = np.empty(400, np.int64)
    a = 2_000_001
    opn._sigma_chunk(a, 400, pr, rem, sg)
    assert all(sg[i] == _sig(a + 2 * i) for i in range(400))


def test_toth_counts_and_parity_lemma():
    r = opn.odd_pass(10 ** 6, chunk=1 << 12, slots=8, log=lambda *a: None)
    assert sum(1 for n, _ in r["toth"] if n <= 1000) == 7
    assert len(r["toth"]) == 48
    assert all(math.isqrt(n) ** 2 == n for n, x in r["toth"] if x % 2 == 1)
    # the even perfect numbers 28, 496, 8128 reappear as "spoofs" n * 2^alpha
    assert (7, 2, 2) in r["q2"] and (31, 4, 2) in r["q2"] and (127, 6, 2) in r["q2"]
    near = [n for n, s in r["near"] if n > 1 and abs(s - 2 * n) <= math.log(n)]
    assert near == [1155, 8925, 32445, 442365]


def test_descartes_found_by_square_pass():
    r = opn.square_pass(10 ** 4, chunk=1 << 10, slots=4, log=lambda *a: None)
    hits = [s for s, S in r["recs"] if 2 * s * s - S > 0 and S % (2 * s * s - S) == 0]
    assert hits == [1, 3003]
    S = dict(r["recs"])[3003]
    assert S // (2 * 3003 ** 2 - S) == 22021

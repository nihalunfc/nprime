import math
from fractions import Fraction

from nprime.lehmer import three, exact
from nprime.lehmer.carmichael import carmichael_upto, PINCH_COUNTS
from nprime.lehmer.nearmiss import stats


def _korselt(n):
    import sympy
    if n % 2 == 0 or sympy.isprime(n) or n < 3:
        return False
    f = sympy.factorint(n)
    return all(e == 1 for e in f.values()) and all((n - 1) % (p - 1) == 0 for p in f)


def test_carmichael_sieve_matches_korselt_and_pinch():
    c = carmichael_upto(10 ** 6)
    assert list(c[:16]) == [561, 1105, 1729, 2465, 2821, 6601, 8911, 10585, 15841, 29341,
                            41041, 46657, 52633, 62745, 63973, 75361]
    assert len(c) == PINCH_COUNTS[6]
    assert all(_korselt(int(n)) for n in c[:60])
    assert sum(_korselt(n) for n in range(3, 70000, 2)) == int((c < 70000).sum())


def test_lehmer_index_mod3_when_3_divides():
    # (F3): if 3 | n, n squarefree with all other primes = 2 mod 3, then
    # (n-1) = 2 * phi(n) (mod 3) has k = 1 (mod 3) whenever phi | n-1.
    import itertools, sympy
    ps = [p for p in sympy.primerange(5, 60) if p % 3 == 2]
    for r in range(1, 4):
        for S in itertools.combinations(ps, r):
            n = 3 * math.prod(S)
            phi = 2 * math.prod(p - 1 for p in S)
            assert (n - 1) % 3 == 2 and phi % 3 == 2


def test_two_adic_parity_lemma_on_constructed_products():
    # if 2^(sum a_i) | n-1 then the number of p with minimal v2(p-1) is even
    import itertools, sympy
    ps = list(sympy.primerange(3, 80))
    v2 = lambda x: (x & -x).bit_length() - 1
    for r in range(2, 4):
        for S in itertools.combinations(ps, r):
            n = math.prod(S)
            a = [v2(p - 1) for p in S]
            if v2(n - 1) >= sum(a):
                assert a.count(min(a)) % 2 == 0


def test_cyclic_bounds_exact_and_numba_agree():
    e2 = exact.exact_bound(three.SMALL_NO3, False, 2, 10 ** 4)
    assert e2["omega_lower_bound"] == 11
    r = three.run(y_max=int(1e6), chunk=int(1e6), small=three.SMALL_NO3, with3=False, k_min=3, log=lambda s: None)
    e3 = exact.exact_bound(three.SMALL_NO3, False, 3, 10 ** 5)
    assert r["complete"] and r["omega_lower_bound"] == e3["omega_lower_bound"] == 1991


def test_three_divides_bound_grows():
    r = three.run(y_max=int(2e7), chunk=int(1e7), log=lambda s: None)
    assert r["omega_lower_bound"] > 298848  # Hagis 1988 already exceeded at y = 2e7


def test_near_miss_stats():
    s = stats(1729)
    assert s["D"] == 3 and abs(s["E"] - 1729 / 1296) < 1e-12
    assert stats(561)["D"] == 4

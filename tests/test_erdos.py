import math
from nprime.erdos import grimm, lcmgap, lcmblocks, woods


def test_grimm_small_range_matches_brute_force():
    import sympy
    N = 20000
    ps = list(sympy.primerange(2, N + 200))
    runs = sm = 0
    for a, b in zip(ps, ps[1:]):
        if a >= N:
            break
        runs += 1
        k = b - a - 1
        sm += sum(1 for r in range(1, k + 1) if max(sympy.primefactors(a + r)) <= k)
    r = grimm.verify(1, N)
    assert r["runs"] == runs and r["smooth_members"] == sm and r["failures"] == 0


def test_lcmgap_reformulation():
    # lcm(1..p'-1) / lcm(1..p) equals the product J of prime-power bases in the gap
    import sympy
    for p in [7, 23, 113, 2179, 32749]:
        q = sympy.nextprime(p)
        ratio = math.lcm(*range(1, q)) // math.lcm(*range(1, p + 1))
        _, _, pw, J = lcmgap.analyse_gap(p + 1)
        assert ratio == J and J < p


def test_exponent_budget():
    m = lcmgap.min_powers_needed()
    assert m["any"] == 3 and m["without_square_and_cube_together"] == 5


def test_lcmblocks_known_solutions():
    hits = lcmblocks.search(10**7)["hits"]
    vals = {(h["n"], h["k"], h["m"], h["l"]) for h in hits}
    assert (4, 3, 13, 2) in vals and (3, 4, 19, 2) in vals and (8, 4, 43, 2) in vals


def test_woods_pairs_reproduce_known():
    r = woods.search(1, 10**5, 2)
    assert (75, 1215) in [tuple(h) for h in r["hits"]]
    assert (14, 224) in [tuple(h) for h in r["hits"]]
    assert woods.search(1, 10**5, 3)["hits"] == []


def test_blockrad_matches_brute_force():
    import sympy
    from nprime.erdos import blockrad
    N, k = 3000, 3
    sig = {}
    for n in range(N):
        s = frozenset().union(*[sympy.primefactors(n + i) for i in range(1, k + 1)])
        sig.setdefault(s, []).append(n)
    brute = sorted((a, b) for ns in sig.values() for i, a in enumerate(ns) for b in ns[i + 1:] if b >= a + k)
    got = sorted((a, b) for a, b, _ in blockrad.search(N, k)["hits"])
    assert got == brute


def test_grimm_finds_smooth_members_high_up_and_refuses_overflow():
    # gaps with two competing members, near 1e15 and 1e16 (from Goymer's census, doi 10.5281/zenodo.24638529)
    import pytest
    for p in (1000000244318407, 9999961026739969):
        r = grimm.verify(p, p + 1)
        assert r["runs"] == 1 and r["runs_needing_matching"] == 1 and r["failures"] == 0
    with pytest.raises(ValueError):
        grimm.verify(10**19, 10**19 + 1)

import numpy as np
import sympy

from nprime.sieve import prime_pi, pi_checkpoints, primes_between, is_prime_array
from nprime.known import PI_POW10
from nprime.layouts import ulam_xy
from nprime.formulas.counting import lucy_pi
from nprime.formulas import generators as G


def test_pi_small_matches_sympy():
    for x in [0, 1, 2, 3, 10, 97, 1000, 2**21 - 1, 2**21, 2**21 + 1, 10**6 + 3]:
        assert prime_pi(x) == sympy.primepi(x)


def test_pi_powers_of_ten():
    got = pi_checkpoints([10**k for k in range(1, 9)])
    assert all(got[10**k] == PI_POW10[k] for k in range(1, 9))


def test_primes_between_window():
    p = primes_between(999_000, 1_001_000)
    assert all(sympy.isprime(int(q)) for q in p)
    assert len(p) == sympy.primepi(1_000_999) - sympy.primepi(998_999)


def test_miller_rabin_64bit():
    v = np.array([2**61 - 1, 2**61 + 1, 10**18 + 9, 561, 1, 0, 2], dtype=np.int64)
    assert is_prime_array(v).tolist() == [sympy.isprime(int(a)) and a > 1 for a in v]


def test_lucy_agrees():
    assert lucy_pi(10**7) == PI_POW10[7]


def test_ulam_first_ring():
    x, y = ulam_xy(np.arange(1, 10, dtype=np.int64))
    assert list(zip(x, y)) == [(0, 0), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]


def test_euler_first_failure():
    v = G.euler(41)
    ok = is_prime_array(v)
    assert ok[:40].all() and not ok[40] and v[40] == 41 * 41


def test_willans_exact():
    assert G.willans(8).tolist() == [2, 3, 5, 7, 11, 13, 17, 19]


def test_manifold_estimators_on_known_shapes():
    from nprime.manifolds import twonn, corr_dim, embed
    rng = np.random.default_rng(0)
    plane = np.c_[rng.random((4000, 2)), np.zeros(4000)]          # a 2D sheet in 3D
    assert 1.7 < twonn(plane) < 2.3
    t = rng.random(4000) * 2 * np.pi                                # a circle (1D manifold) in 3D
    circle = np.c_[np.cos(t), np.sin(t), np.zeros_like(t)]
    assert 0.8 < twonn(circle) < 1.2
    d2, _ = corr_dim(rng.random((20000, 3)), np.geomspace(0.05, 0.2, 6))
    assert 2.6 < d2 < 3.2                                           # filled cube
    assert embed(np.arange(10.0), 3).shape == (8, 3)


def test_residue_torus_and_jacobi():
    from nprime.manifolds import m5_residue_torus, m6_sanity
    r = m5_residue_torus(10**6)
    assert r["unit_cells"] == 48 and r["non_unit_primes_list"] == [2, 3, 5, 7]
    assert m6_sanity(500)["all_match_8(p+1)"]


def test_stats_pass_twins_and_records():
    from nprime import stats_pass as S
    from nprime.atlas2 import checkpoints_from_segments
    from nprime.known import TWINS_POW10, MAXIMAL_GAPS
    r = S.run(10**8)
    cps = checkpoints_from_segments(r["per_segment"], r["segment"])
    assert {c["k"]: c["twins"] for c in cps} == {7: TWINS_POW10[7], 8: TWINS_POW10[8]}
    assert [tuple(g) for g in r["maximal_gaps"]] == [g for g in MAXIMAL_GAPS if g[1] < 10**8]
    assert [v for v in r["race_mod4_sign_changes"] if v > 0][0] == 26861


def test_goldbach_small():
    from nprime.experiments import goldbach_comet
    res, d = goldbach_comet(20_000)
    assert res["counterexamples"] == 0
    assert d["r"][d["evens"] == 100][0] == 6


def test_creative_layouts():
    import numpy as np
    from nprime.creative import hilbert_d2xy, ulam_coords
    x, y = hilbert_d2xy(4, np.arange(256))
    assert len(set(zip(x.tolist(), y.tolist()))) == 256          # visits every cell once
    assert np.all(np.abs(np.diff(x)) + np.abs(np.diff(y)) == 1)   # each step moves to a neighbour
    ux, uy = ulam_coords(25)
    assert (ux[0], uy[0]) == (0, 0) and (ux[1], uy[1]) == (1, 0)
    assert len(set(zip(ux.tolist(), uy.tolist()))) == 25


def test_explained_gallery_figure(tmp_path):
    from nprime import explained as E
    out = E.gaps(str(tmp_path / "gaps.jpg"), N=10**5)
    from PIL import Image
    assert Image.open(out).size[0] > 1000


def test_constants_links_and_null():
    import math
    from nprime import constants as K
    rows = {r["key"]: r for r in K.prime_products(10**5)}
    assert rows["zeta2"]["relerr"][-1] < 1e-5          # Euler product -> pi^2/6
    assert rows["mertens3"]["relerr"][-1] < 1e-2       # Mertens' third theorem
    assert K.fibonacci_law(3000)["failures"] == []     # p | F(p - (5|p))
    cat = K.catalogue()
    q = K.qed_electron_anomaly(K.by_sym(cat)["α⁻¹"]["value"])
    ae = K.by_sym(cat)["aₑ"]
    assert abs(q["value"] - ae["value"]) < 5 * ae["unc"]
    vals, dec = K.formula_space(["π"], 4)
    i, d = K._nearest(vals, __import__("numpy").array([math.log(math.pi**2 / 6)]))
    assert d[0] < 1e-12 and dec(int(i[0])) == "1/6 · π^2"


def test_lucy_compiled_matches_published_and_python():
    from nprime.lucy import prime_pi as lpi
    assert [lpi(n) for n in range(30)] == [prime_pi(n) for n in range(30)]
    assert all(lpi(10**k) == PI_POW10[k] for k in range(1, 12))
    assert lpi(123456789) == lucy_pi(123456789)


def test_window_matches_sieve():
    from nprime.windows import window
    P = primes_between(10**6, 3 * 10**6)
    w = window(10**6, 2 * 10**6, seg=2 * 10**5)
    g = np.diff(P)
    assert w["count"] == len(P) and w["twin_pairs"] == int((g == 2).sum())
    assert w["max_gap"] == int(g.max()) and sum(w["gap_hist"].values()) == len(P) - 1
    assert w["race_mod4"] == int((P % 4 == 3).sum() - (P % 4 == 1).sum())
    assert sum(map(sum, w["last_digit_transitions"])) == len(P) - 1


def test_race_reproduces_A007350():
    from nprime import stats_pass as SP
    from nprime.race import mod4_race
    from nprime.known import RACE_A007350_FIRST
    st = SP.run(10**8)
    r = mod4_race(st["per_segment"], st["segment"])
    assert r["leader_change_first_terms"][:33] == RACE_A007350_FIRST

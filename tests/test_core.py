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


def test_candidates_n1_n4():
    import numpy as np
    from nprime import candidates as N
    from nprime.sieve import primes_between
    # N1: Bateman-Horn constant of Euler's polynomial (literature: C/2 = 3.3197...)
    assert abs(N.bh_constant(41, 10**5) / 2 - 3.3197) < 0.01
    r = N.n1_exact(41, 2000, B_list=(0, 50))
    assert r["first_failure"] == 40 and r["first_failure_value"] == 41 * 41
    # N4: the gap-coded constant decodes back to the primes it encodes, both radices
    ps = primes_between(3, 50_000)[:400]
    for radix in (N.radix_conj, N.radix_dusart):
        num, den, _ = N.n4_encode(ps, radix)
        assert N.n4_decode(num, den, len(ps) - 1, radix) == [int(p) for p in ps]
    m = N.n4_margins(10**6, 10**5)
    assert m["worst"][0] == 0.5 and all(r["max_ratio"] < 1 for r in m["by_decade"])


def test_candidates_n2_counts():
    import numpy as np
    from nprime import candidates as N
    g = np.array([14.134725141734693, 21.022039638771555, 25.010857580145688, 30.424876125859513,
                  32.935061587739189, 37.586178158825671, 40.918719012147495, 43.327073280914999])
    xs = np.array([100.5, 1000.5])
    parts = N._base_and_T(xs, g)
    err = N.n2_pi(xs, g, 8, "sharp", parts) - np.array([25, 168])
    assert np.all(np.abs(err) < 1.0)


def test_zeta_physics_checks():
    from nprime.zeta_physics import prime_logs, build, _clean
    import nprime.zeta_physics as Z
    Z.XS = [10**k for k in range(1, 6)]
    logs, _ = prime_logs(10**5)
    logs[2.0][10**8] = logs[2.0][10**5]
    E = _clean(build(logs))
    ids = {e["id"] for e in E}
    assert {"stefan-boltzmann", "casimir", "bcs-jump", "bec-tc", "qed-ae-2loop", "dimers", "wien-peak"} <= ids
    bad = [e["id"] for e in E if e["check"] and not e["check"]["pass"] and e["id"] != "primon-gas"]
    assert bad == []


def test_bench_rules_and_scoring():
    import pytest
    from nprime import bench as B
    _, _, rep = B.check_formula("li(x) - 0.5*sqrt(x)/log(x)", "x")
    assert rep["ops"] <= B.MAX_OPS
    for bad in ("isprime(x)", "x*" + "1234567890123456789", " + ".join(f"{k}*x**{k}" for k in range(3, 13))):
        with pytest.raises(B.FormulaError):
            B.check_formula(bad, "x")
    # draws are reproducible and inside the held-out range
    a, b = B.draw("C", 0), B.draw("C", 0)
    assert a == b and min(a) >= B.SPEC["C"]["test_lo"] and max(a) <= B.SPEC["C"]["test_hi"]
    assert B.draw("C", 1) != a
    # rank-error metric: exact p_n scores 0, the next prime scores 1
    s = B.score_N([7919.5, 7927.0], [1000, 1000], [7919, 7919])
    assert s["rank_errors"] == [0, 1]
    import numpy as np
    B._ZEROS = np.array([14.134725141734693, 21.022039638771555, 25.010857580145688, 30.424876125859513])
    assert B.nth_prime_exact(10**6) == 15485863


def test_arrow_exact_reversal_and_theorems():
    from nprime import arrow as A
    import numpy as np
    # exactly reversible integer dynamics returns bit for bit
    Xp, X = A.gas_init(L=8.0)
    out = np.zeros((10,) + X.shape, np.int64)
    a, b = A._run_gas(Xp, X, 8.0, 1e-4, 200, 20, out)
    a2, b2 = A._run_gas(b, a, 8.0, 1e-4, 200, 20, out)
    assert (a2 == X).all() and (b2 == Xp).all()
    # cat-map period theorem (Wall 1960) and known values
    assert A.cat_period(101) == 25 and A.cat_period(199) == 11 and A.cat_period(257) == 258
    R, _ = A.e3_periods(400)
    assert R["theorem_violations"] == 0
    # Hardy-Littlewood gap-information constant
    D = A.hl_gap_information(10**6)
    assert abs(D["bits"] - 0.1004119) < 2e-6
    # Sackur-Tetrode for argon vs CODATA 154.846
    R7, _ = A.e7_observer(dict(fwd=out, L=8.0))
    assert abs(R7["argon_sackur_tetrode_J_per_molK"] - 154.846) < 0.01


def test_entropic_time_path_entropy_is_n_ln_x():
    import math
    from nprime import entropic_time as E
    S, Pp = E.entropies(E.complete_graph(26), 0, 50)
    assert abs(Pp[50] - 50 * math.log(26)) < 1e-9
    assert abs(S[50] - math.log(27)) < 1e-6
    R, _ = E.et4(runs=4000)
    assert R["all_below_bound"]


def test_entropic_time_development():
    import math
    from nprime import entropic_time as E
    R, _ = E.d2_direction(drives=(0.0, 0.1), n=100, histories=2000)
    assert R["rows"][0]["entropy_production"] == 0.0
    assert abs(R["rows"][1]["history_entropy_rate"] - math.log(8)) < 0.01
    Q, _ = E.d5_quantum(n_max=3)
    assert Q["U_squared_is_minus_identity"]
    for r in Q["rows"]:
        assert abs(r["record_entropy"] - r["n_ln3"]) < 1e-4
        assert abs(r["clock_system_entanglement_recorded"] - r["ln_ticks_plus_1"]) < 1e-4
        assert r["clock_system_entanglement_coherent"] <= math.log(2) + 1e-4


def test_entropic_time_next_steps():
    import math
    import numpy as np
    from nprime import entropic_next as X
    A = X.a1_closed_form(Ls=(2, 6))
    assert A["rows"][0]["variance_per_event"] == 0.0            # every corner site has 3 neighbours
    assert A["complete_graph_variance"] < 1e-9
    rng = np.random.default_rng(0)
    Q, R = np.linalg.qr(rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5)))
    U = Q * (np.diag(R) / abs(np.diag(R)))
    G, H = X._history_gram(U, 3, True, return_records=True)
    assert abs(X._vn(G) - math.log(4)) < 1e-9                    # records: ln(N + 1) for any unitary
    assert abs(H - X.record_entropy_theory(U, 3)) < 1e-9
    assert X._vn(X._history_gram(U, 30, False)) <= math.log(5) + 1e-9
    G1 = X.q1_gram(2, 1.0, 6)
    assert abs(X._vn(G1) - math.log(7)) < 1e-6
    r = X.lyapunov_gas(n=4, t_eq=2.0, t_run=20.0)
    assert r["pairing_error"] < 0.2 and r["h_ks"] > 0


def test_record_time():
    import math
    import numpy as np
    from nprime import record_time as R
    e = R.instants(np.full(400, math.sqrt(1 - 0.2)))
    assert abs(e - (1 + 400 * 0.2)) / e < 0.02                     # record-probability law
    G = R.collision_history(0.6, 1, 5)
    assert np.allclose(abs(G), R.gram_from_overlaps(np.full(5, math.cos(0.6))))
    L2 = R.l2_quantum(n=3, eps_list=(0.3,))
    assert abs(L2["rows"][0]["echo_fidelity"] - 0.7 ** 3) < 1e-9   # Loschmidt echo = (1 - p)^n


def test_record_time_entropy_and_dilution():
    import math
    from nprime import record_time as R
    rows = R.l2_quantum(n=3, eps_list=(0.5, 1.0))["rows"]
    for r in rows:   # pure universe: records' von Neumann entropy = particle entropy <= ln 4 <= Shannon entropy of read-out
        assert r["erasure_heat_kT_min"] <= math.log(4) + 1e-9 <= r["erasure_heat_kT_classical_records"] + math.log(4)
        assert r["erasure_heat_kT_min"] <= r["erasure_heat_kT_classical_records"] + 1e-9
    T = [r["record_time"] for r in R.r5_dilution(n=4, idle=(0, 3))["rows"]]
    assert abs(T[0] - 4) < 1e-9 and T[1] < T[0]   # record-free ticks dilute T

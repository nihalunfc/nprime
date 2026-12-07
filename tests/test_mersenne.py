import math

from nprime import mersenne as mf


def test_lucas_lehmer_small():
    got = [p for p in [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 61, 89, 107, 127] if mf.lucas_lehmer(p)]
    assert got == [2, 3, 5, 7, 13, 17, 19, 31, 61, 89, 107, 127]


def test_wagstaff_a():
    assert mf.w4(11) < mf.w4(13)  # a = 2 for p = 3 mod 4, a = 6 for p = 1 mod 4
    assert abs(mf.w0(1000) - mf.EG * math.log2(2000) / 1000) < 1e-15


def test_mersenne_factor_law_small():
    r = mf.m6_mersenne_factors(1000, 1300, 1 << 12)
    assert r["wrong_residue_divisors"] == 0        # every divisor is +-1 mod 8
    assert 0.6 < r["ratio"] < 1.6


def test_fermat_census_known_factors():
    r = mf.f1_fermat(K=64, N=40, workers=1)
    got = {(f["k"], f["n"], f["m"]) for f in r["found"]}
    # 641 = 5*2^7+1 | F5 (Euler), 114689 = 7*2^14+1 | F12, 13*2^20+1 | F18, 5*2^25+1 | F23, 5*2^39+1 | F36
    for t in [(5, 7, 5), (7, 14, 12), (13, 20, 18), (5, 25, 23), (5, 39, 36), (1, 16, 4)]:
        assert t in got
    assert all(n - m >= 2 for (k, n, m) in got)


def test_fermat_prime_estimate():
    r = mf.f2_fermat_primes()
    assert 1e-9 < r["expected_new_sieve"] < 1e-7
    assert abs(r["prob_all_F5_F32_composite"] - math.exp(-r["prior_expected_F5_F32"])) < 1e-12


def test_round2_repunit_scan_small():
    from nprime import mersenne_round2 as r2
    out, lim = r2.scan_repunits(workers=1, bits=1200, pmin=30)
    assert out[3] == [71, 103, 541]      # known base-3 repunit prime exponents in [30, 757)
    assert out[10] == [317]              # R317

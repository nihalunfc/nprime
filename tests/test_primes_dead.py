import math

import numpy as np

from nprime import primes_dead as pd
from nprime.sieve import simple_sieve


def test_buchstab_values():
    g = pd.buchstab(umax=6)
    assert abs(pd.buchstab_at(1.5, g)[0] - 1 / 1.5) < 1e-6
    assert abs(pd.buchstab_at(2.5, g)[0] - (1 + math.log(1.5)) / 2.5) < 1e-4
    assert abs(pd.buchstab_at(5.9, g)[0] - math.exp(-pd.GAMMA)) < 1e-3


def test_singular_series():
    ps = simple_sieve(10 ** 6)
    assert abs(pd.singular_series(2, ps) - 2 * pd.C2) < 1e-5
    assert abs(pd.full_singular_series(6) - 4 * pd.C2) < 1e-12
    assert abs(pd.full_singular_series(30) - 2 * pd.C2 * 2 * 4 / 3) < 1e-12


def test_iid_differencing_theory():
    rng = np.random.default_rng(0)
    r = rng.integers(1, 3, 2_000_000)
    d = (r[1:] - r[:-1]) % 3
    rows = pd.collective(d, 3, kmax=6)
    for row in rows:
        k = row["k"]
        assert abs(row["C"] - (0.5 * k - 1 + 2.0 ** -k) * math.log(2)) < 0.01


def test_real_windows_legal_and_lpf_correct():
    ps = simple_sieve(2_000_000)
    ps = ps[ps > 1_000_000]
    rng = np.random.default_rng(1)
    S, p0 = pd._offsets(ps, 200, 64, rng)
    for q in pd.QS:
        assert (pd.consistent_sets(S, q).sum(1) >= 1).all()
    frac, wrong = pd.lpf_recovery(S, p0)
    assert wrong == 0 and 0.5 < frac < 1


def test_pin_times_match_direct():
    ps = simple_sieve(3_000_000)
    ps = ps[ps > 1_000_000]
    rng = np.random.default_rng(2)
    S, _ = pd._offsets(ps, 100, 300, rng)
    for q in (5, 13, 31):
        t = pd.pin_times(S, q)
        for i in range(0, 100, 17):
            direct = next((k for k in range(301) if pd.consistent_sets(S[i:i + 1, :k + 1], q).sum() == 1), 301)
            assert t[i] == direct

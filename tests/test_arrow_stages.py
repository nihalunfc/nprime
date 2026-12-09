import math

import numpy as np

from nprime import arrow_stages as a


def test_ledger_exact_and_monotone():
    r = a.e1_ledger(quick=True)
    assert r["exact_check_states"] < 1e-10
    assert r["monotone"]
    assert all(h >= -1e-12 for h in r["hidden_between_levels"])


def test_rotation_closed_form_and_scalar_reversible():
    g, w, d = 0.4, 3.0, 0.5
    B = a.rotation(g, w)
    D = d * np.eye(2)
    assert abs(a.ou_sigma(B, D) - 2 * w * w / g) < 1e-9
    assert abs(a.ou_projection_rate(B, D, np.eye(2)) - 2 * w * w / g) < 1e-6
    assert abs(a.ou_projection_rate(B, D, np.eye(2)[:1])) < 1e-12


def test_ring_uniform_and_bound():
    n, A = 5, 3.0
    J, D = a.ring_JD(np.full(n, 1.0), np.full(n, math.exp(-A / n)))
    assert abs(J / D - 2 * n * math.tanh(A / (2 * n))) < 1e-9
    rng = np.random.default_rng(0)
    for _ in range(200):
        m = int(rng.integers(2, 8))
        kf, kb = np.exp(rng.normal(0, 1.5, m)), np.exp(rng.normal(0, 1.5, m))
        A = float(np.sum(np.log(kf / kb)))
        if A < 0:
            kf, kb, A = kb, kf, -A
        J, D = a.ring_JD(kf, kb)
        assert J / D <= 2 * m * math.tanh(A / (2 * m)) * (1 + 1e-8)


def test_shuffle_pool_and_randomness():
    rng = np.random.default_rng(1)
    seqs = [rng.gamma(10, 1, size=k) for k in (5, 9, 30)]
    sh = a.shuffle_pool(seqs, rng)
    assert [len(x) for x in sh] == [len(x) for x in seqs]
    assert np.allclose(np.sort(np.concatenate(sh)), np.sort(np.concatenate(seqs)))
    big = [rng.gamma(25, 1, size=20000)]
    T, rn = a.randomness_curve(big, [1, 4])
    assert abs(rn[0] - 1 / 25) < 0.004 and abs(rn[1] - 1 / 25) < 0.006


def test_pooling_inequality():
    rng = np.random.default_rng(2)
    for _ in range(100):
        mu, s2 = rng.uniform(0.1, 2, 4), rng.uniform(0.01, 1, 4)
        assert 2 * mu.sum() ** 2 / s2.sum() <= np.sum(2 * mu ** 2 / s2) + 1e-12


def test_annotation_reader():
    # two beats at samples 100 and 400 (type 1), a SKIP, then one at +70000, end
    words = [(1 << 10) | 100, (1 << 10) | 300, 59 << 10, 1, 4464, (1 << 10) | 0, 0]
    s, t = a._read_ann(np.array(words, dtype="<u2").tobytes())
    assert list(s) == [100, 400, 400 + 65536 + 4464] and list(t) == [1, 1, 1]

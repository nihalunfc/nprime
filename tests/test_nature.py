"""Fast checks for phase 7 (nature.py, prime_uses.py)."""
import math

import numpy as np

from nprime import nature as N
from nprime import prime_uses as U
from nprime.sieve import is_prime_table


def test_pillai_cicada_function_is_exact():
    isp = is_prime_table(301)
    for c in range(2, 301):
        excess = int(np.sum(np.gcd(c, np.arange(2, c)) - 1))
        assert (excess == 0) == bool(isp[c])


def test_lps_graph_is_ramanujan():
    A, info = U.lps_graph(5, 13)
    assert info["n"] == 13 * (13 * 13 - 1)          # PGL(2,13), bipartite
    assert np.all(np.asarray(A.sum(axis=1)).ravel() == 6)
    ev = np.sort(np.abs(np.linalg.eigvalsh(A.toarray())))
    assert abs(ev[-1] - 6) < 1e-9 and abs(ev[-2] - 6) < 1e-9   # +-6 (bipartite)
    assert ev[-3] <= 2 * math.sqrt(5) + 1e-9


def test_mura_psf_is_perfect():
    A, G = U.mura(13)
    P = U.psf(A, G)
    side = np.abs(P[P < P.max() - 1e-9])
    assert side.max() < 1e-9


def test_qr_diffuser_flat_for_primes_only():
    qr = lambda n, M: (n * n) % M
    for p in (7, 11, 13):
        E = U.diffuser_lobes(p, qr)
        assert np.allclose(E, 1 / p)
    E = U.diffuser_lobes(12, qr)
    assert not np.allclose(E, 1 / 12)


def test_gauss_amp_true_factor_is_one():
    a = N.gauss_amp(91, np.array([7, 13, 5]), 8)
    assert abs(a[0] - 1) < 1e-12 and abs(a[1] - 1) < 1e-12 and a[2] < 0.9


def test_bragg_series_small_q_is_rough_detector():
    x4, _, _ = N.x4_bragg(N=2000, Qs=(30,))
    assert x4["rows"]["30"]["first_rough_composite"] == 31 * 31


def test_welch_costas_is_costas():
    for p in (7, 11, 13, 31):
        assert U.is_costas(U.welch_costas(p))
    assert not U.is_costas(np.arange(10))


def test_zadoff_chu_prime_length_is_ideal():
    w, k = U.zc_max_cross(31)
    assert k == 30 and abs(w - 1 / math.sqrt(31)) < 1e-9
    w, _ = U.zc_max_cross(33)
    assert w > 1 / math.sqrt(33) + 0.1


def test_lps_girth_beats_random():
    A, _ = U.lps_graph(5, 13)
    assert U.girth(A) >= 8

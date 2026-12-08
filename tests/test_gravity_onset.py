import math

import numpy as np

from nprime import gravity_onset as G
from nprime.emergent_gravity import S2_strip


def test_kac_ward_matches_brute_force_and_transfer_matrix():
    r = G.r1_validation()
    assert r["max_abs_diff"] < 1e-9


def test_strip_annealed_equals_g2():
    assert abs(G.strip_S2_annealed(5, 10, 3.0) - S2_strip(5, 10, 3.0)) < 1e-9


def test_wedge_mps_equals_dense():
    rng = np.random.default_rng(3)
    for n0, K in ((2, 2), (1, 3)):
        Ts = G.wedge_tensors(n0, K, lambda *a: 2, rng, lam=lambda d: np.array([1.0, 0.6])[:d])
        psi = G.wedge_dense(Ts)
        psi = psi / np.linalg.norm(psi)
        n = len(psi).bit_length() - 1
        s = np.linalg.svd(psi.reshape(2 ** (n // 2), -1), compute_uv=False) ** 2
        s = s[s > 1e-300]
        A, _ = G.wedge_mps(Ts, 4096)
        assert abs(-(s * np.log(s)).sum() - G.mps_cut_entropy(A, len(A) // 2)[0]) < 1e-9


def test_hyperbolic_threshold_below_flat():
    # entropy added per layer: zero-ish well below 1.78, clearly positive at 2.0
    lo = [G.wedge_S2(2, K, 1.6) for K in (6, 7, 8)]
    hi = [G.wedge_S2(2, K, 2.0) for K in (6, 7, 8)]
    assert lo[2] - lo[1] < 0.01
    assert hi[2] - hi[1] > 0.25
    assert 2.0 < G.DC_ANNEALED_FLAT


def test_strip_state_shapes_and_purity():
    rng = np.random.default_rng(0)
    psi = G.strip_state(3, 3, np.full((3, 3), 2), np.full((3, 3), 2), 2, rng)
    assert psi.shape == (8, 8)
    assert abs(np.linalg.norm(psi) - 1) < 1e-12
    S1, S2 = G.entropies(psi)
    assert 0 <= S2 <= S1 <= 3 * math.log(2) + 1e-12

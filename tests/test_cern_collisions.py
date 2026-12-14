import math

import numpy as np

from nprime import cern_aod as A
from nprime import cern_collisions as C


def test_flow_onset_is_two_nats_chi2():
    assert abs(C.flow_onset_chi2(1.0) - 2.05) < 0.04
    assert abs(C.flow_tc(1.0)[0] - 0.32) < 0.02


def test_bit_clock_universal():
    r = C.decay_bit_clock()
    assert abs(r["N_T"] - 1.1966) < 1e-3
    assert abs(r["T_star_lifetimes"] - 5.49) < 0.05


def test_bit_clock_from_exponential_survival():
    t = np.linspace(0, 20, 4000)
    I, T = C.bit_clock_from_survival(np.exp(-t), t)
    assert abs(math.exp(I) - 1.1966) < 2e-3


def test_cp_arrow_numbers():
    r = C.cp_arrow()
    assert abs(r["kaon"]["nats_per_event"] - 8.71e-5) < 1e-6
    assert 0.3 < r["B0"]["nats_per_tagged_pair_perfect"] < 0.45


def _flow_events(n_ev, N, v2, rng):
    phis, evs = [], []
    for e in range(n_ev):
        psi = rng.uniform(0, np.pi)
        out = []
        while len(out) < N:
            x = rng.uniform(0, 2 * np.pi, 4 * N); u = rng.uniform(0, 1 + 2 * v2, 4 * N)
            out.extend(x[u < 1 + 2 * v2 * np.cos(2 * (x - psi))])
        phis.append(np.array(out[:N])); evs.append(np.full(N, e))
    return np.concatenate(phis), np.concatenate(evs)


def test_flow_classes_recover_v2_and_information():
    rng = np.random.default_rng(3)
    N, v2, n_ev = 300, 0.1, 1200
    phi, ev = _flow_events(n_ev, N, v2, rng)
    eta = rng.uniform(-0.8, 0.8, len(phi))
    E = dict(cent=np.zeros(n_ev), run=np.zeros(n_ev, int))
    T = dict(phi=phi, eta=eta, ev=ev)
    cls = C.flow_classes(E, T, np.ones(n_ev, bool), rng, nboot=20)
    assert len(cls) == 1
    c = cls[0]
    assert abs(c["v2_gap"] - v2) < 0.01
    assert c["c24"] < 0 and abs(c["c24"] + v2 ** 4) < 3e-5
    th = C.flow_tc(N * v2 * v2)[0]                       # 1.75 nats
    assert abs(c["C_DV"] - th) < 0.4


def test_helix_meet_two_crossing_tracks():
    # two straight-ish tracks from a common vertex at (5, 0): back-propagated to x = 0 they must meet again
    R = 1000.0
    x, y, d, g1, g2 = A._helix_meet(np.array([0.0]), np.array([1.0]), np.array([-0.2]), np.array([R]), np.array([1.0]),
                                    np.array([0.0]), np.array([-1.0]), np.array([0.2]), np.array([R]), np.array([-1.0]))
    assert d[0] < 1e-6
    assert abs(x[0] - 1 / math.tan(0.2)) < 0.1 and abs(y[0]) < 0.1

import math

import numpy as np

from nprime import cosmo_opt as O


P = [0.303, 0.683, 0.0225]


def test_replicator_fisher_kl_identities():
    r = O.r1_identity(P)
    assert r["max_err_replicator"] < 1e-5
    assert r["max_err_fisher_theorem"] < 1e-3
    assert r["max_err_shahshahani"] < 1e-3
    assert r["q_monotone"] and r["kl_monotone"]
    assert r["max_err_kl_equals_entropy_deficit"] < 1e-12


def test_price_equation_matches_dq():
    lna = np.linspace(-1.5, 0.0, 3001)
    for m, p in (("w0wa", P + [-0.85, -0.55]), ("wcdm", P + [-0.9]), ("lcdm", P)):
        c = O.composition(m, p, lna)
        sel, drift = O.price_terms(c)
        dq = np.gradient(c["q"], lna)
        assert np.max(np.abs((sel + drift - dq)[5:-5])) < 1e-4
        assert np.all(sel <= 1e-15)


def test_lcdm_entropy_inflection_is_acceleration_onset():
    z_q, z_s, od = O.inflection_and_onset("lcdm", P)
    assert abs(z_q - z_s) < 2e-3          # radiation shifts it by ~4e-4
    assert abs(od - 1 / 3) < 2e-3


def test_greedy_versus_bounded():
    r, _ = O.r4_greedy(P)
    ten = [r[k]["lnS_at_+10Gyr"] for k in sorted(r, key=float)]
    assert all(np.diff(ten) > 0)          # larger w -> more horizon entropy at fixed time
    assert r["-1.000"]["S_end_finite"] and not r["0.000"]["S_end_finite"]


def test_fisher_rao_length_lcdm():
    fr = O.fisher_rao("lcdm", P)
    assert abs(fr["geodesic"] - math.pi) < 1e-6
    assert 1.8 * math.pi < fr["length_total"] < 2.0 * math.pi


def test_ledger_ticks_match_horizon_entropy():
    L = O.r7_ledger(P)
    assert abs(L["planck_ticks_per_hubble_time_today"] / L["check_ticks"] - 1) < 1e-5
    assert 122 < math.log10(L["S_dS"]) < 123

"""Checks for study QU (entropy below the uncertainty border). Exact identities to machine precision."""
import math

import numpy as np

from nprime import quantum_uncertainty as qu


def test_memory_identity_and_bounds():
    m = qu.u3_memory(n_random=60, seed=7)
    assert m["identity_max_err"] < 1e-10                 # ln N_T^{A|B} = H(E|B) - S(A|B)
    assert m["upper_HE_min_gap"] > -1e-10                # <= H(E)
    assert m["lower_clock_alone_min_gap"] > -1e-10       # >= clock alone
    assert m["separable_bound_min_gap"] > -1e-10         # separable: <= H(E|B)
    assert m["finiteT_monotone_violations"] == 0
    assert m["purifier_err"] < 1e-10                     # purifier restores H(E)
    iso = m["isotropic"]
    assert all(abs(r["lnNT_alone"]) < 1e-12 for r in iso)          # maximally mixed clock is stationary
    assert abs(iso[-1]["lnNT_memory"] - math.log(4)) < 1e-10        # ... but with memory gives ln d
    assert abs(iso[-1]["H_E_given_B"]) < 1e-10                      # while energy is known exactly


def test_entropic_uncertainty():
    u = qu.u1_eur(n_random=60, seed=3)
    assert u["MU_min_gap"] > -1e-10 and u["BCCRR_min_gap"] > -1e-10 and u["Robertson_min_gap"] > -1e-10
    assert abs(u["werner"][-1]["with_memory"]) < 1e-10


def test_bbm():
    b = qu.u2_bbm(nmax=3, npts=4001)
    assert abs(b["fock"][0]["bbm_gap"]) < 1e-6
    assert all(r["bbm_gap"] > 0.5 for r in b["fock"][1:])


def test_qubit_clocks():
    r = qu.u4_qubits(Ns=(4, 16, 64))
    for row in r["rows"]:
        N = row["N"]
        assert abs(row["uniform"]["lnNT"] - math.log(N + 1)) < 1e-12
        assert abs(row["ghz"]["lnNT"] - math.log(2)) < 1e-12
        assert row["product"]["lnNT"] <= row["product_bound"] + 1e-12
        assert abs(row["ghz"]["QFI"] - N ** 2) < 1e-8 and abs(row["product"]["QFI"] - N) < 1e-8


def test_chi_window_limits():
    rng = np.random.default_rng(0)
    rho = qu.rand_state(5, 2, rng)
    E = np.arange(5.0)
    assert abs(qu.chi_window(rho, E, 1e-9)) < 1e-6
    full = qu.vn(qu.pinch(rho, range(5), 5)) - qu.vn(rho)
    assert abs(qu.chi_window(rho, E, 2 * math.pi) - full) < 1e-10   # integer spectrum: full period = pinching


def test_no_signalling_and_cone():
    assert qu.u5_nosignal(n=30)["max_change_in_rho_B"] < 1e-12
    L = qu.u5_lightcone(L=6, K=6, n_t=11, tmax=4.0)
    assert L["bound_violations"] == 0 and L["chi_t0_offsite_max"] < 1e-12

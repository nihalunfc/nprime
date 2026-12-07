from nprime.ramanujan_open import run, tau_exact, crt_values
import numpy as np


def test_tau_ntt_matches_known():
    res = tau_exact(64)
    assert crt_values(res, np.arange(0, 6)) == [1, -24, 252, -1472, 4830, -6048]


def test_quick_parts(tmp_path):
    d = run(str(tmp_path), quick=True, parts=["tau", "robin", "brocard", "parity"])
    assert d["tau"]["lehmer_primes_ok"]
    assert d["tau"]["nonordinary"] == [2, 3, 5, 7, 2411]
    assert all(d["tau"]["congruences"].values())
    assert d["robin"]["holds"]
    assert d["brocard"]["solutions"] == [4, 5, 7]
    assert d["parity"]["progressions_all_mixed"]

import math

from nprime import quantity as Q


def test_skellam_two_methods():
    import numpy as np
    k = np.arange(-20, 40)
    a = Q.skellam_fft(0.6, 0.4, 50.0, -20, 39)
    b = Q.skellam_direct(k, 0.6, 0.4, 50.0)
    assert np.max(np.abs(a - b)) < 1e-10


def test_counter_law_and_tur():
    u = 0.5
    a, b = (1 + u) / 2, (1 - u) / 2
    A = 1e4
    nt = Q.counter_NT(a, b, A, G=800)
    asym = u * math.sqrt(A / (2 * math.pi))
    sig = (a - b) * A * math.log(a / b)
    assert abs(nt / asym - 1) < 0.05
    assert asym <= math.sqrt(sig / (4 * math.pi))


def test_equilibrium_counter_constant():
    assert abs(Q.counter_NT(0.5, 0.5, 1e3, G=800) - 1.142) < 0.003


def test_records():
    assert abs(Q.record_NT_classical(200, 1.0) - 201) < 1e-6
    c = Q.record_NT_classical(1000, 0.5)
    assert abs(c / (1001 * math.exp(-Q.hb(0.5) / 0.5)) - 1) < 0.01
    assert abs(Q.record_NT_quantum(300, 0.2) / (1 + 300 * 0.2) - 1) < 0.02


def test_arrow_threshold():
    r = Q.exp_arrow(quick=True)
    for row in r["rows"][:2]:
        assert abs(row["Sigma90"] - 3.285) < 0.05


def test_prime_clock_identity():
    rows = Q.prime_clock((10**5,))
    assert 0.7 < rows[0]["NT_over_pi"] < 0.8

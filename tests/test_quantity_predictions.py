import math

from nprime import quantity_predictions as qp


def test_scale_free_counter_constant():
    # alpha = 1 is the unbiased counter of law L0: 1.142 (continuum 1.14218)
    assert abs(qp.NT_scale_free(1.0) - 1.1422) < 2e-3
    assert qp.NT_scale_free(0.5) < qp.NT_scale_free(1.0) < qp.NT_scale_free(2.0)


def test_motor_randomness_and_count():
    ks = qp.motor_rates_for(0.39)
    assert abs(qp.randomness(ks) - 0.39) < 1e-9
    nt = qp.NT_motor(60, ks, G=200)
    assert abs(nt / math.sqrt(60 / (2 * math.pi * 0.39)) - 1) < 0.15


def test_wrapped_phase_forgets_days():
    assert qp.NT_wrapped_phase(30, 166, G=1500, B=360) < qp.NT_wrapped_phase(3, 166, G=1500, B=360)
    assert abs(qp.NT_wrapped_phase(1, 166, G=1500, B=360) - qp.NT_unwrapped_phase(1, 166)) < 1.0


def test_resonator_two_q():
    r = qp.resonator_check(Q=20.0, M=1500, T=400.0)
    assert abs(r["ratio"] / r["two_Q"] - 1) < 0.08


def test_quantum_records_floor():
    for row in qp.quantum_records(Ns=(3, 7), ps=(0.25, 0.5, 0.75)):
        assert row["eE"] >= row["renyi2"] - 1e-9 >= row["renyi2_floor"] - 1e-9


def test_emergence_hyperscaling():
    for row in qp.emergence_table():
        if row["d_nu"]:
            assert abs(row["onset_exponent"] - row["d_nu"]) < 0.01


def test_cosmology_half():
    c = qp.cosmology()
    assert abs(c["counter_ceiling_dS"] / c["planck_per_hubble"] - 0.5) < 1e-12


def test_prime_clock_small():
    r = qp.prime_clock_ratio(10**6, seg=200_000)
    assert abs(r["NT_over_pi"] - 0.7557088782773467) < 1e-9

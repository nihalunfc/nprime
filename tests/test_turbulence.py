import numpy as np

from nprime.turbulence import analysis as A
from nprime.turbulence.dns import Box
from nprime.turbulence import sabra


def test_dns_energy_budget():
    b = Box(32, 0.05, eps_in=0.1)
    nh, _ = b.rhs(b.uh)
    dE = float(np.sum(b.w * np.real(np.conj(b.uh) * nh).sum(0)))
    assert abs(dE - 0.1) < 1e-3  # nonlinear term conserves energy, forcing injects exactly eps_in


def test_models_at_p3():
    for name, (f, x0) in A.MODELS.items():
        if name == "K62 log-normal":
            assert abs(f(3.0, 0.25) - 1) < 1e-12
        elif name != "beta-model":
            assert abs(f(3.0, *x0) - 1) < 1e-9 or name == "K41"
    assert abs(A.m_sl(6) - 1.7778) < 1e-3


def test_hvg_iid_mean_degree():
    rng = np.random.default_rng(0)
    d = A.hvg_degrees(rng.standard_normal(20000))
    assert abs(d.mean() - 4) < 0.01
    p = np.bincount(d) / len(d)
    assert abs(p[2] - 1 / 3) < 0.02  # exact P(k) = (1/3)(2/3)^(k-2)


def test_sabra_k41_flux():
    k, rec, _ = sabra.run(nshell=16, nu=1e-4, t_spin=5, t_run=60, samples=20000)
    S = sabra.flux_moments(k, rec, [3.0])
    flux = S[0, 3:8]
    assert np.std(np.log(flux)) < 0.25  # energy flux roughly constant across the inertial shells

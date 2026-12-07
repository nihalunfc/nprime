import numpy as np

from nprime.ns_models import gclm_run, hl_run, tg_run
from nprime.ns_analysis import fit_blowup, predicted_arrest_exponent


def test_clm_matches_exact_blowup_time():
    # CLM (a=0) with w0 = -sin x has the exact solution blowing up at T = 2 / max(H w0) = 2
    r = gclm_run(a=0.0, N=4096, tmax=3)
    assert r["status"] == "resolution"
    f = fit_blowup(r["t"], r["winf"], r["ell"], frac=0.3)
    assert abs(f["T"] - 2.0) < 0.02 and abs(f["c_w"] - 1) < 0.1


def test_de_gregorio_stays_bounded_on_short_time():
    r = gclm_run(a=1.0, N=1024, tmax=1.0)
    assert r["status"] == "tmax" and r["winf"].max() < 2


def test_hou_luo_model_collapses_and_viscosity_stops_it():
    N = 2048
    x = 2 * np.pi * np.arange(N) / N - np.pi
    inv = hl_run(N=N, tmax=4, theta0=-np.cos(x))
    vis = hl_run(nu=1e-2, N=N, tmax=4, theta0=-np.cos(x))
    assert inv["status"] == "resolution"
    assert vis["status"] == "tmax" and vis["winf"].max() < 5


def test_taylor_green_energy_balance():
    nu = 0.05
    r = tg_run(nu=nu, N=32, tmax=1.0, save_dt=0.05)
    dE = np.gradient(r["E"], r["t"])
    assert np.allclose(dE[2:-2], -2 * nu * r["Z"][2:-2], rtol=0.03)
    assert abs(r["E"][0] - 0.125) < 1e-9


def test_arrest_exponent():
    assert abs(predicted_arrest_exponent(3.0) - 0.2) < 1e-12
    assert predicted_arrest_exponent(0.4) == np.inf

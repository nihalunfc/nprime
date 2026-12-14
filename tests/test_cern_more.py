import math

import numpy as np

from nprime import cern_more as cm


def test_r_reference_values():
    assert abs(cm.R_POI - 0.3863) < 1e-4 and abs(cm.R_GOE - 0.5359) < 1e-4 and abs(cm.R_GUE - 0.6027) < 1e-4
    rng = np.random.default_rng(1)
    poi = np.cumsum(rng.exponential(1, 20000))
    r, e, n = cm.r_stat([poi])
    assert abs(r - cm.R_POI) < 4 * e
    goe = []
    for _ in range(3000):  # 3x3 GOE: the surmise is exact
        a = rng.normal(size=(3, 3)); goe.append(np.linalg.eigvalsh(a + a.T))
    r, e, n = cm.r_stat(goe)
    assert abs(r - cm.R_GOE) < 4 * e


def test_geometric_is_max_entropy():
    mu = 6.0
    n = np.arange(400)
    p = (1 / (mu + 1)) * (mu / (mu + 1)) ** n
    S, m, _ = cm.shannon_binned(n, n - 0.5, n + 0.5, p)
    assert abs(m - mu) < 1e-6 and abs(S - cm.s_geo(mu)) < 1e-6
    q = cm.nbd_pmf(399, mu, 3.0)
    assert -(q * np.log(q)).sum() < cm.s_geo(mu)


def test_benford_mad_small_for_benford_sample():
    rng = np.random.default_rng(2)
    x = 10 ** rng.uniform(0, 6, 200000)
    mad, obs, dec = cm.benford_mad(x)
    assert mad < 0.003 and dec > 5


def test_hepdata_parser(tmp_path):
    f = tmp_path / "t.csv"
    f.write_text("#: name: T\n#: SQRT(S),,,7000\nx,LOW,HIGH,y\n1,0.5,1.5,2\n2,1.5,2.5,3\n\n#: N_ch,12-16\nx,y\n5,6\n")
    b = cm.hep_blocks(f)
    assert len(b) == 2 and b[0]["rows"][1][3] == "3" and b[1]["meta"]["N_ch"] == "12-16"


def test_tsallis_fit_recovers_parameters():
    pt = np.linspace(0.15, 3, 40)
    y = cm.tsallis(pt, 50.0, 0.12, 6.5, cm.MASS["pi"])
    popt, perr, chi2, dof = cm._fit_tsallis(pt, y, 0.01 * y, cm.MASS["pi"])
    assert abs(popt[1] - 0.12) < 1e-3 and abs(popt[2] - 6.5) < 0.05


def test_muon_literature_check():
    r = cm.cm9()
    assert abs(r["ratio"] - 1) < 2e-3 and r["pass_"]

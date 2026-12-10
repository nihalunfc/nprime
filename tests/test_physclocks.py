import math

import numpy as np

from nprime import physclocks as PC


def test_free_diffusion_count_is_1142():
    rng = np.random.default_rng(0)
    z = np.cumsum(rng.normal(size=300000))
    v = PC.count_curve(z, [3000], drift=False)[0]
    assert abs(v - 1.142) < 0.01


def test_stationary_trap_forgets():
    rng = np.random.default_rng(1)
    a = 0.9
    z = np.zeros(200000)
    for i in range(1, len(z)):
        z[i] = a * z[i - 1] + rng.normal()
    v = PC.count_curve(z, [5000], drift=False)[0]     # T = 500 relaxation times
    assert v < 1.02


def test_ar1_entropy_production_matches_rotation():
    # 2D linear diffusion with rotation: sigma = 2 w^2 / k per unit time (gamma = 1, D = 1)
    from scipy.linalg import expm
    k, w, dt = 1.0, 0.5, 0.05
    A = np.array([[-k, -w], [w, -k]])
    M = expm(A * dt)
    C = np.eye(2) / k
    Q = C - M @ C @ M.T
    s, *_ = PC.sigma_continuous(M, Q)
    assert abs(s - 2 * w * w / k * dt) < 1e-9


def test_llr_mean_is_sigma_disc_and_ft_holds_for_exact_model():
    from scipy.linalg import expm
    A = np.array([[-1.0, -0.6], [0.6, -1.0]])
    M = expm(A * 0.1)
    C = np.eye(2)
    Q = C - M @ C @ M.T
    rng = np.random.default_rng(2)
    L = np.linalg.cholesky(Q)
    n = 200000
    r = np.zeros((n, 2))
    e = rng.normal(size=(n, 2)) @ L.T
    for i in range(1, n):
        r[i] = M @ r[i - 1] + e[i]
    llr = PC.step_llr(r, M, Q, C)
    s_cont, *_ = PC.sigma_continuous(M, Q)
    assert 0 < llr.mean() <= s_cont * 1.02
    cs = np.concatenate([[0], np.cumsum(llr)])
    lam = cs[16::16] - cs[:-16:16][: len(cs[16::16])]
    assert abs(np.mean(np.exp(-lam)) - 1) < 0.1


def test_read_clk_and_screening(tmp_path):
    lines = ["     3.04           C                                       RINEX VERSION / TYPE",
             "                                                            END OF HEADER"]
    for k in range(2880):
        h, rem = divmod(k * 30, 3600)
        m, s = divmod(rem, 60)
        b = 1e-4 + 1e-11 * k
        lines.append(f"AS G01  2024 05 07 {h:02d} {m:02d} {s:9.6f}  2   {b:.12e}  1.0e-11")
    p = tmp_path / "t.clk"
    p.write_text("\n".join(lines) + "\n")
    sats, recs = PC.read_clk(str(p))
    t, b = sats["G01"]
    assert len(t) == 2880 and abs(t[-1] - 86370) < 1e-6
    res, info = PC.screen_and_detrend(t, b, 30.0, 2880)
    assert res is not None and np.nanmax(np.abs(res)) < 1e-15
    res2, info2 = PC.screen_and_detrend(t[:2000], b[:2000], 30.0, 2880)
    assert res2 is None and "95%" in info2["reject"]

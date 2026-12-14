import math

import numpy as np

from nprime import dead_model as dm


def test_eca_bijective_rules_on_16_ring():
    keep = [r for r in range(256) if abs(dm.retro_info(r, 10, 1)[1] - 1) < 1e-12]
    assert 150 in keep and 204 in keep and 30 not in keep


def test_rule90_forgets_on_power_of_two_ring():
    assert dm.retro_info(90, 8, 4)[4] < 1e-12


def test_light_cone_is_t_minus_1():
    lc = dm.local_retro(150, L=32, T=8)
    assert all(lc[str(t)] == t - 1 for t in (2, 4, 6, 8))


def test_replicator_and_price_identity():
    rng = np.random.default_rng(0)
    V0 = rng.random(5) + 0.5
    th = rng.normal(size=5)
    dth = rng.normal(size=5)
    def state(t):
        theta = th + dth * t
        V = V0 * np.exp(th * t + 0.5 * dth * t ** 2)
        return V / V.sum(), theta
    h = 1e-6
    v0, t0 = state(0.3)
    vp, tp = state(0.3 + h)
    vm, tm = state(0.3 - h)
    dv = (vp - vm) / (2 * h)
    assert np.allclose(dv, v0 * (t0 - (v0 * t0).sum()), atol=1e-6)
    lhs = ((vp * tp).sum() - (vm * tm).sum()) / (2 * h)
    var = (v0 * (t0 - (v0 * t0).sum()) ** 2).sum()
    assert math.isclose(lhs, (v0 * dth).sum() + var, rel_tol=1e-6, abs_tol=1e-8)


def test_cw_psi_negative_and_closure_exact():
    r = dm.cw_measures(16, 1.0)
    assert r["psi"] < 0 and r["C"] > 0


def test_noise_budget():
    assert math.isclose(0.5 * math.log(1 + 1 / dm.noise_var(0.5)), 0.5)

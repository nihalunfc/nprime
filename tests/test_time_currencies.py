import numpy as np

from nprime.sleep_time import SleepSession
from nprime.time_currencies import drift_index, pooled_basis


def _fake(tmp_path, drift):
    rng = np.random.default_rng(1)
    nU, T = 25, 1200.0
    sp = {}
    for u in range(nU):
        t = np.arange(0, T, 0.01)
        rate = 4.0 * (1 + (drift * np.sin(2 * np.pi * t / 240.0 + u) if drift else 0))
        keep = rng.random(t.size) < rate * 0.01
        sp[f"s_{u}"] = t[keep]
    p = tmp_path / ("000939_d%d.npz" % int(drift * 10))
    np.savez_compressed(p, area=np.array(["PoSub"] * nU), n_units=nU, st_label=np.array(["wake"]),
                        st_start=np.array([0.0]), st_stop=np.array([T]), **sp)
    return SleepSession(str(p))


def test_drift_index_sees_slow_change(tmp_path):
    rng = np.random.default_rng(0)
    out = []
    for drift in (0.0, 0.8):
        S = _fake(tmp_path, drift)
        units = list(range(25))
        W = pooled_basis(S, units, ["wake"])
        d, n, _ = drift_index(S, units, "wake", rng, W=W)
        assert n == 4
        out.append(d)
    assert abs(out[0]) < 0.02 and out[1] > 0.1

import numpy as np

from nprime.sleep_emergence import grade_fit, culture_matrix


def test_grade_fit_extensive_vs_independent():
    rng = np.random.default_rng(0)
    T, n = 4000, 30
    lab = np.array([f"p{i // 10}" for i in range(n)])
    parts = ["p0", "p1", "p2"]
    ind = (rng.random((n, T)) < 0.2).astype(np.int8)
    up = rng.random(T) < 0.5
    col = (rng.random((n, T)) < np.where(up, 0.35, 0.05)).astype(np.int8)
    gi = grade_fit(ind, lab, parts, np.random.default_rng(1), reps=2)
    gc = grade_fit(col, lab, parts, np.random.default_rng(1), reps=2)
    assert gc["k"] > gi["k"]
    assert gc["N1"] < gi["N1"]


def test_culture_matrix_tiles():
    rng = np.random.default_rng(0)
    nch = 200
    ch = rng.integers(0, nch, 20000).astype(np.int32)
    t = np.sort(rng.uniform(0, 600, 20000))
    z = dict(ch=ch, t=t, map_ch=np.arange(nch), map_x=rng.uniform(0, 1000, nch), map_y=rng.uniform(0, 1000, nch))
    X, lab, parts, pos, T = culture_matrix(z)
    assert X.shape[0] == len(lab) and len(parts) >= 3
    assert all((lab == p).sum() <= 40 for p in parts)

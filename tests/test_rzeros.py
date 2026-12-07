import math
import numpy as np
import mpmath as mp
from nprime.rzeros.theory import density, entropy
from nprime.rzeros.rs import window
from nprime.rzeros.stats import unfold


def test_gue_spacing_entropy_and_moments():
    H, norm, mean = entropy(density(None))
    assert abs(norm - 1) < 1e-8 and abs(mean - 1) < 1e-8
    assert abs(H - 0.5330309976) < 1e-8


def test_cue_finite_N_deficit_coefficient():
    H0 = entropy(density(None))[0]
    d = 40 ** 2 * (entropy(density(40.0))[0] - H0)
    assert -0.4110 < d < -0.4100


def test_riemann_siegel_window_matches_mpmath():
    t0, d, info = window(100000, 60)
    z = t0 + d
    ref = [float(mp.zetazero(k).imag) for k in range(100000, 100006)]
    err = [np.min(np.abs(z - r)) for r in ref[1:]]
    assert max(err) < 1e-4


def test_unfolded_spacings_have_unit_mean():
    t0, d, info = window(1000000, 2000)
    s = np.diff(unfold(t0, d))
    assert abs(s.mean() - 1) < 0.01 and s.min() > 0

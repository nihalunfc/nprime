import math

import numpy as np

from nprime.archives import fit_increments
from nprime.archives_theory import closed_form, time_count


def test_sharp_records_every_year_distinct():
    assert abs(math.exp(time_count(500, lambda t: 0.05 + 0 * t)) - 500) < 1


def test_regimes_match_closed_forms():
    assert abs(math.exp(time_count(10000, lambda t: 5 + 0 * t)) / closed_form("R", 10000, 5) - 1) < 0.01
    assert abs(math.exp(time_count(20000, lambda t: np.sqrt(0.1 * t))) / closed_form("C", 20000, 0.1) - 1) < 0.01
    assert abs(math.exp(time_count(20000, lambda t: 0.01 * t)) / closed_form("S", 20000, 0.01) - 1) < 0.03


def test_random_walk_detected_and_drift_not_mistaken():
    rng = np.random.default_rng(1)
    t = np.sort(rng.uniform(0, 10000, 80))
    rw = np.cumsum(rng.normal(0, np.sqrt(0.2 * np.diff(np.r_[0, t]))))
    assert fit_increments(t, rw)["pass"]
    drift = 0.01 * t + rng.normal(0, 1, len(t))
    assert not fit_increments(t, drift)["pass"]

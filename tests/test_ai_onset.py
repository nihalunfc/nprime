import math

import numpy as np

from nprime.ai_onset import all_or_none_C, bb_parts, measure, poisson_binomial


def test_poisson_binomial_sums_to_one():
    p = poisson_binomial([0.1, 0.5, 0.9])
    assert abs(p.sum() - 1) < 1e-12
    assert abs(p[3] - 0.045) < 1e-12


def test_independent_parts_give_zero():
    r = np.random.default_rng(0)
    z = (r.random((4000, 5)) < [0.9, 0.7, 0.5, 0.6, 0.3]).astype(np.int8)
    m = measure(z)
    assert abs(m["C"]) < 0.01
    assert abs(m["gap"]) < 0.02


def test_all_or_none_matches_formula():
    r = np.random.default_rng(1)
    a = r.random(20000) < 0.5
    z = np.repeat(a[:, None], 4, 1).astype(np.int8)
    assert abs(measure(z)["C"] - all_or_none_C(4, 0.5)) < 0.01
    assert abs(all_or_none_C(4, 0.5) - 3 * math.log(2)) < 1e-12


def test_bb_parts_alignment():
    assert bb_parts("123", "123", 3) == [1, 1, 1]
    assert bb_parts("23", "123", 3) == [1, 1, 0]
    assert bb_parts("", "7", 2) == [0, 1]

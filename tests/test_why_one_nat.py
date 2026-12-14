import math

from nprime.why_one_nat import onset_N, psi
from nprime.arrow_modelfree import floor, wilson_lower


def test_threshold_only_sets_prefactor():
    for c in (0.25, 1.0, 4.0):
        n1, n2 = onset_N(0.05, c), onset_N(0.025, c)
        assert abs(math.log(n2 / n1) / math.log(2) - 2) < 0.15


def test_psi_negative_mmi_positive():
    p, imm, ism = psi(16, 1.2)
    assert p < 0 and imm - ism > 0


def test_floor():
    assert abs(floor(0.9) - 0.8 * math.log(9)) < 1e-12
    assert wilson_lower(0.5, 100) == 0.5

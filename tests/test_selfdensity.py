from fractions import Fraction as F
from nprime.selfdensity import pair_density, p_two_digit, formula, run


def test_two_digit_terms_and_refutation():
    assert all(pair_density(j * 9, 10) == p_two_digit(j, 10) for j in range(1, 11))
    assert sum((p_two_digit(j, 10) for j in range(1, 200)), F(0)) - formula(10) < F(1, 10**150)
    r = run(bases=(10,), J=40, JT=10)[0]
    assert r["formula_refuted"]
    assert r["lower"].startswith("0.09777777778")

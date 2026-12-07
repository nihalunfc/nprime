from nprime.kaprekar import run, two_digit_prediction, kaprekar_numbers, self_density_formula
from nprime.kaprekar_core import cycles, value_of


def test_base10_constants():
    c, _, _ = cycles(10, 4)
    assert [(L, value_of(r, 10, 4)) for L, r in c] == [(1, 6174)]
    c, _, _ = cycles(10, 3)
    assert [(L, value_of(r, 10, 3)) for L, r in c] == [(1, 495)]
    assert two_digit_prediction(10) == {5: 1}
    assert kaprekar_numbers(10, 2)[0] == [1, 45, 55, 99]
    assert abs(self_density_formula(10) - 22 / 225) < 1e-15


def test_quick_run_all_checks_pass(tmp_path):
    d = run(str(tmp_path), quick=True)
    failed = [k for k, ok in d["passed"].items() if not ok]
    assert not failed, failed
    assert d["n_checks"] >= 10

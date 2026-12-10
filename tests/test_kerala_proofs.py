from nprime.kerala_proofs import check


def test_speed_formula_and_diagonal():
    r = check()
    assert r['phi_max_abs_diff'] < 1e-30
    assert r['ratio_ok'] and r['prefactor_ok'] and r['c_ok']

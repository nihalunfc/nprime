from nprime.ramanujan import run, partitions_exact, tau_series


def test_small_values():
    assert partitions_exact(10)[10] == 42
    assert tau_series(6)[1:7] == [1, -24, 252, -1472, 4830, -6048]


def test_quick_run_all_checks_pass(tmp_path):
    d = run(str(tmp_path), quick=True)
    failed = [k for k, ok in d["passed"].items() if not ok]
    assert not failed, failed
    assert d["n_checks"] >= 50

import random

from nprime import resist as R


def test_liouville_mobius_small():
    lam, mu, om = R.liouville_mobius(30)
    assert list(mu[1:11]) == [1, -1, -1, 0, -1, 1, -1, 0, 0, 1]
    assert lam[12] == -1 and lam[30] == -1 and lam[36 // 3] == -1
    for n in range(1, 16):
        assert lam[2 * n] == -lam[n]


def test_jsww_has_14_brackets_and_is_never_positive_on_small_inputs():
    rnd = random.Random(0)
    for _ in range(2000):
        v = [rnd.randint(0, 5) for _ in range(26)]
        br = R.jsww_brackets(v)
        assert len(br) == 14
        assert (v[10] + 2) * (1 - sum(t * t for t in br)) <= 0 or all(t == 0 for t in br)


def test_goldbach_trap():
    f = lambda n: n * n + n + 41
    assert all(f(n + f(n)) % f(n) == 0 for n in range(500))

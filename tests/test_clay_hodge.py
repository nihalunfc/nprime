from math import gcd

from nprime import clay_hodge as H


def test_hypersurface_hodge_numbers():
    assert H.hypersurface_hodge(2, 4)["h"] == [1, 20, 1]          # K3 surface
    assert H.hypersurface_hodge(2, 3)["h"] == [0, 7, 0]           # cubic surface
    assert H.hypersurface_hodge(3, 5)["h"] == [1, 101, 101, 1]    # quintic threefold
    assert H.hypersurface_hodge(4, 3)["h"] == [0, 1, 21, 1, 0]    # cubic fourfold
    assert H.hypersurface_hodge(1, 4)["h"] == [3, 3]              # plane quartic, genus 3
    for n in (1, 2, 3, 4):
        for d in range(1, 9):
            h = H.hypersurface_hodge(n, d)["h"]
            assert h == h[::-1]
            assert H.euler_char_hypersurface(n, d) == H.chi_from_hodge(n, d)


def test_primitive_count_matches_brute_force():
    for m in range(2, 8):
        assert H.brute_force(m, 2)["prim"] == H.primitive_count(m, 2)
    assert H.brute_force(5, 4)["prim"] == H.primitive_count(5, 4)


def test_fermat_surface_picard_numbers():
    # cubic surface 7, Fermat quartic 20, published values for m = 5..13
    want = {3: 7, 4: 20, 5: 37, 6: 86, 7: 91, 8: 176, 9: 217, 11: 271, 13: 397}
    for m, rho in want.items():
        s = H.surface_stats(m)
        assert s["rho"] == rho
        assert s["pairs"] + 1 == s["rho_lines_formula"]          # 3(m-1)(m-2)+1+[m even]
        assert (s["exceptional"] == 0) == (m <= 4 or gcd(m, 6) == 1)
    for m in (4, 6, 8):
        assert H.brute_force(m, 2)["hodge"] == H.surface_stats(m)["hodge"]


def test_fermat_fourfolds():
    for m in (3, 5, 7, 11):          # primes: every Hodge class is a product of pairs
        f = H.fourfold_stats(m)
        assert f["hodge"] == f["pairs"]
    assert H.fourfold_stats(4)["hodge"] == H.fourfold_stats(4)["pairs"]
    assert H.fourfold_stats(6)["hodge"] == H.brute_force(6, 4)["hodge"] == 1751
    f25 = H.fourfold_stats(25)
    assert f25["residual"] == 144 * (25 - 5) == 2880
    assert H.fourfold_stats(21)["residual"] == 0

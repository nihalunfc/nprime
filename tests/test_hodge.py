import numpy as np
import pytest

from nprime import hodge as H


def test_hodge_numbers_calabi_yau():
    assert H.hodge_numbers(5, 3) == [1, 101, 101, 1]           # quintic threefold
    assert H.hodge_numbers(6, 4) == [1, 426, 1751, 426, 1]     # sextic fourfold (primitive)
    assert H.hodge_numbers(4, 2) == [1, 19, 1]                 # quartic K3 (primitive)


def test_fermat_sextic_fourfold_split():
    c = H.fermat_census(6, 4)
    # Braun, Fortin, Lopez Garcia, Villaflor Loyola (2024): 1001 linear + 720 Aoki-Shioda + 30
    assert c["hodge_prim"] == 1751
    assert c["by_width"] == {2: 1001, 4: 720, 6: 30}


@pytest.mark.parametrize("d,rho", [(4, 20), (5, 37), (6, 86), (7, 91)])
def test_fermat_surface_picard(d, rho):
    assert H.fermat_census(d, 2)["hodge_prim"] + 1 == rho


def test_line_rank_formula():
    for d in range(3, 60):
        c = H.fermat_census(d, 2)
        assert c["by_width"][2] + 1 == 3 * (d - 1) * (d - 2) + 1 + (d % 2 == 0)


def test_prime_degree_only_linear():
    for d in (5, 7, 11, 13):
        c = H.fermat_census(d, 4)
        assert c["by_width"][4] == c["by_width"][6] == 0


def test_tate_classes():
    # supersingular: -1 in <p>  =>  all of H^2 is Tate (b2 of quintic surface = 53)
    assert H.tate_count(5, 2, 2) + 1 == 53
    # p = 1 mod d: Tate = Hodge
    assert H.tate_count(7, 2, 29) + 1 == 91
    assert H.tate_count(6, 4, 7) == 1751


def test_k3_diagonal():
    ks = H.egyptian4()
    assert len(ks) == 14
    assert H.diagonal_k3_rho((4, 4, 4, 4))[2] == 20
    assert H.diagonal_k3_rho((2, 3, 7, 42))[2] == 10


def test_cm_sixfold_exceptional():
    rows = H.cm_census(21, {11, 13, 16, 17, 19, 20})
    assert [r["exceptional"] for r in rows] == [0, 0, 2, 0, 0]
    assert H.is_primitive_cm(21, (11, 13, 16, 17, 19, 20))


def test_hilbert_basis_small():
    pytest.importorskip("PyNormaliz")
    assert H.hodge_monoid_hilbert(7)["A"] == 2
    r = H.hodge_monoid_hilbert(6)
    assert r["by_length"] == {2: 3, 4: 2, 6: 2}
    assert H.hodge_monoid_hilbert(12)["A"] == 10


@pytest.mark.parametrize("p,m", [(5, 25), (5, 35), (5, 55), (5, 77), (7, 49)])
def test_coset_law(p, m):
    c = H.fermat_census(m, p - 1)
    assert c["hodge_prim"] - c["by_width"][2] == H.coset_law(p, m)
    U = H.units(m)
    for a in (H.coset_characters(p, m) if m % p == 0 else []):
        arr = np.array(a, dtype=np.int64)
        assert H._is_hodge(arr, p + 1, m, U, (p + 1) // 2 * m)


def test_prime_power_theorem():
    # Theorem (paper v1.2): exact for m = p^k; and all linear when n + 2 <= q
    c = H.fermat_census(125, 4)
    assert c["hodge_prim"] - c["by_width"][2] == 144 * (125 - 5)
    c = H.fermat_census(49, 4)
    assert c["hodge_prim"] == c["by_width"][2]

import math

from nprime import gaprate as gr


def test_constants_closed_forms():
    k = gr.constants(N=10**6)
    assert abs(k["Bs"] - k["Bs_closed"]) < 1e-12          # residue structure of D_s at z = 0
    assert abs(k["lnG"][0] - math.log(2)) < 1e-15          # G'(0)/G(0) = ln 2
    assert abs(k["R1"] - 1.5760058381) < 2e-6
    assert abs(k["c1"] - (gr.GAMMA - 2 - math.log(2) - gr.D)) < 1e-15


def test_rate_against_exact_model():
    k = gr.constants(N=10**6)
    E = gr.ExactModel(4 * 10**5)
    for L in (1e3, 1e4):
        d, Z = E.deficit(L)
        gap = gr.D - d
        assert abs((Z - 1) - gr.Z_formula(L)) * L < 5e-3
        assert abs(gap / gr.rate_formula(L, k, 6) - 1) < 0.02
    # the ln g tilt of the three-point model moves the deficit by far less than 1/L
    d0, _ = E.deficit(1e4)
    d1, _ = E.deficit(1e4, tilt=1.0)
    assert abs(d1 - d0) * 1e4 < 0.01

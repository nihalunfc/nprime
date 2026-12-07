import math
import numpy as np

from nprime import hatgen
from nprime.shapes_tiling import penrose, subgraph, adjacency_matrix
from nprime.shapes_e8 import pf_ratios, golay_code, leech_min_vectors, dec_E8, e8_roots


def test_hat_patch_is_a_tiling():
    hs = hatgen.hats(3)
    areas = np.array([hatgen.poly_area(h[0]) for h in hs])
    assert np.allclose(np.abs(areas), 2 * math.sqrt(3))
    # mirror hats have the opposite orientation and are rare (ratio -> phi^4)
    refl = np.array([h[1] for h in hs])
    assert np.all(areas[refl] < 0) and np.all(areas[~refl] > 0)
    assert abs((len(hs) - refl.sum()) / refl.sum() - ((1 + 5 ** 0.5) / 2) ** 4) < 0.05
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    ps = [Polygon(h[0]) for h in hs[:400]]
    assert abs(sum(p.area for p in ps) - unary_union(ps).area) < 1e-6


def test_penrose_vertex_degrees():
    v, e, _ = penrose(R=12, seed=3)
    keep = np.hypot(*v.T) < 8
    E2, n = subgraph(e, keep)
    deg = adjacency_matrix(E2, n).sum(1)
    assert deg.max() <= 7 and np.median(deg) >= 3


def test_e8_golden_ratio():
    r = pf_ratios("E8")
    assert abs(r[1] - (1 + 5 ** 0.5) / 2) < 1e-9


def test_e8_roots_decode_to_themselves():
    R = e8_roots()
    assert len(R) == 240
    assert np.allclose(dec_E8(R), R)

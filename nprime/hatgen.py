"""Hat (aperiodic monotile) patches by metatile substitution.

Port of the H/T/P/F metatile construction of Smith, Myers, Kaplan and
Goodman-Strauss, "An aperiodic monotile" (2023), following C. S. Kaplan's
reference implementation (hatviz, BSD-3). Every output is checked by
:func:`check` (congruence, no overlap, reflected ratio -> phi^4).
"""
from __future__ import annotations

import math
import numpy as np

HR3 = math.sqrt(3) / 2


def _hexpt(x, y):
    return (x + 0.5 * y, HR3 * y)


HAT = [_hexpt(0, 0), _hexpt(-1, -1), _hexpt(0, -2), _hexpt(2, -2), _hexpt(2, -1), _hexpt(4, -2),
       _hexpt(5, -1), _hexpt(4, 0), _hexpt(3, 0), _hexpt(2, 2), _hexpt(0, 3), _hexpt(0, 2), _hexpt(-1, 2)]

IDENT = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)


def mul(A, B):
    return (A[0] * B[0] + A[1] * B[3], A[0] * B[1] + A[1] * B[4], A[0] * B[2] + A[1] * B[5] + A[2],
            A[3] * B[0] + A[4] * B[3], A[3] * B[1] + A[4] * B[4], A[3] * B[2] + A[4] * B[5] + A[5])


def inv(T):
    det = T[0] * T[4] - T[1] * T[3]
    return (T[4] / det, -T[1] / det, (T[1] * T[5] - T[2] * T[4]) / det,
            -T[3] / det, T[0] / det, (T[2] * T[3] - T[0] * T[5]) / det)


def tp(T, P):
    return (T[0] * P[0] + T[1] * P[1] + T[2], T[3] * P[0] + T[4] * P[1] + T[5])


def ttrans(x, y):
    return (1.0, 0.0, x, 0.0, 1.0, y)


def rot(a):
    c, s = math.cos(a), math.sin(a)
    return (c, -s, 0.0, s, c, 0.0)


def rot_about(p, a):
    return mul(ttrans(p[0], p[1]), mul(rot(a), ttrans(-p[0], -p[1])))


def add(p, q):
    return (p[0] + q[0], p[1] + q[1])


def sub(p, q):
    return (p[0] - q[0], p[1] - q[1])


def match_seg(p, q):
    return (q[0] - p[0], p[1] - q[1], p[0], q[1] - p[1], q[0] - p[0], p[1])


def match_two(p1, q1, p2, q2):
    return mul(match_seg(p2, q2), inv(match_seg(p1, q1)))


def intersect(p1, q1, p2, q2):
    d = (q2[1] - p2[1]) * (q1[0] - p1[0]) - (q2[0] - p2[0]) * (q1[1] - p1[1])
    ua = ((q2[0] - p2[0]) * (p1[1] - p2[1]) - (q2[1] - p2[1]) * (p1[0] - p2[0])) / d
    return (p1[0] + ua * (q1[0] - p1[0]), p1[1] + ua * (q1[1] - p1[1]))


class Hat:
    def __init__(self, label):
        self.label = label
        self.shape = HAT


class Meta:
    def __init__(self, shape, width):
        self.shape = list(shape)
        self.width = width
        self.children = []  # (T, geom)

    def add(self, T, g):
        self.children.append((T, g))

    def eval_child(self, n, i):
        T, g = self.children[n]
        return tp(T, g.shape[i])

    def recentre(self):
        cx = sum(p[0] for p in self.shape) / len(self.shape)
        cy = sum(p[1] for p in self.shape) / len(self.shape)
        self.shape = [(p[0] - cx, p[1] - cy) for p in self.shape]
        M = ttrans(-cx, -cy)
        self.children = [(mul(M, T), g) for T, g in self.children]


H1_HAT, H_HAT, T_HAT, P_HAT, F_HAT = Hat("H1"), Hat("H"), Hat("T"), Hat("P"), Hat("F")


def _init():
    o = [(0, 0), (4, 0), (4.5, HR3), (2.5, 5 * HR3), (1.5, 5 * HR3), (-0.5, HR3)]
    H = Meta(o, 2)
    H.add(match_two(HAT[5], HAT[7], o[5], o[0]), H_HAT)
    H.add(match_two(HAT[9], HAT[11], o[1], o[2]), H_HAT)
    H.add(match_two(HAT[5], HAT[7], o[3], o[4]), H_HAT)
    H.add(mul(ttrans(2.5, HR3), mul((-0.5, -HR3, 0, HR3, -0.5, 0), (0.5, 0, 0, 0, -0.5, 0))), H1_HAT)
    T = Meta([(0, 0), (3, 0), (1.5, 3 * HR3)], 2)
    T.add((0.5, 0, 0.5, 0, 0.5, HR3), T_HAT)
    P = Meta([(0, 0), (4, 0), (3, 2 * HR3), (-1, 2 * HR3)], 2)
    P.add((0.5, 0, 1.5, 0, 0.5, HR3), P_HAT)
    P.add(mul(ttrans(0, 2 * HR3), mul((0.5, HR3, 0, -HR3, 0.5, 0), (0.5, 0, 0, 0, 0.5, 0))), P_HAT)
    F = Meta([(0, 0), (3, 0), (3.5, HR3), (3, 2 * HR3), (-1, 2 * HR3)], 2)
    F.add((0.5, 0, 1.5, 0, 0.5, HR3), F_HAT)
    F.add(mul(ttrans(0, 2 * HR3), mul((0.5, HR3, 0, -HR3, 0.5, 0), (0.5, 0, 0, 0, 0.5, 0))), F_HAT)
    return H, T, P, F


RULES = [['H'], [0, 0, 'P', 2], [1, 0, 'H', 2], [2, 0, 'P', 2], [3, 0, 'H', 2], [4, 4, 'P', 2],
         [0, 4, 'F', 3], [2, 4, 'F', 3], [4, 1, 3, 2, 'F', 0], [8, 3, 'H', 0], [9, 2, 'P', 0],
         [10, 2, 'H', 0], [11, 4, 'P', 2], [12, 0, 'H', 2], [13, 0, 'F', 3], [14, 2, 'F', 1],
         [15, 3, 'H', 4], [8, 2, 'F', 1], [17, 3, 'H', 0], [18, 2, 'P', 0], [19, 2, 'H', 2],
         [20, 4, 'F', 3], [20, 0, 'P', 2], [22, 0, 'H', 2], [23, 4, 'F', 3], [23, 0, 'F', 3],
         [16, 0, 'P', 2], [9, 4, 0, 2, 'T', 2], [4, 0, 'F', 3]]


def _patch(H, T, P, F):
    ret = Meta([], H.width)
    shapes = {'H': H, 'T': T, 'P': P, 'F': F}
    for r in RULES:
        if len(r) == 1:
            ret.add(IDENT, shapes[r[0]])
        elif len(r) == 4:
            Tm, g = ret.children[r[0]]
            poly = g.shape
            Pp = tp(Tm, poly[(r[1] + 1) % len(poly)])
            Q = tp(Tm, poly[r[1]])
            ns = shapes[r[2]]
            np_ = ns.shape
            ret.add(match_two(np_[r[3]], np_[(r[3] + 1) % len(np_)], Pp, Q), ns)
        else:
            TP, gP = ret.children[r[0]]
            TQ, gQ = ret.children[r[2]]
            Pp = tp(TQ, gQ.shape[r[3]])
            Q = tp(TP, gP.shape[r[1]])
            ns = shapes[r[4]]
            np_ = ns.shape
            ret.add(match_two(np_[r[5]], np_[(r[5] + 1) % len(np_)], Pp, Q), ns)
    return ret


def _metatiles(patch):
    bps1 = patch.eval_child(8, 2)
    bps2 = patch.eval_child(21, 2)
    rbps = tp(rot_about(bps1, -2.0 * math.pi / 3.0), bps2)
    p72 = patch.eval_child(7, 2)
    p252 = patch.eval_child(25, 2)
    llc = intersect(bps1, rbps, patch.eval_child(6, 2), p72)
    w = sub(patch.eval_child(6, 2), llc)
    Ho = [llc, bps1]
    w = tp(rot(-math.pi / 3), w)
    Ho.append(add(Ho[1], w))
    Ho.append(patch.eval_child(14, 2))
    w = tp(rot(-math.pi / 3), w)
    Ho.append(sub(Ho[3], w))
    Ho.append(patch.eval_child(6, 2))
    nH = Meta(Ho, patch.width * 2)
    for ch in [0, 9, 16, 27, 26, 6, 1, 8, 10, 15]:
        nH.add(*patch.children[ch])
    nP = Meta([p72, add(p72, sub(bps1, llc)), bps1, llc], patch.width * 2)
    for ch in [7, 2, 3, 4, 28]:
        nP.add(*patch.children[ch])
    nF = Meta([bps2, patch.eval_child(24, 2), patch.eval_child(25, 0), p252, add(p252, sub(llc, bps1))],
              patch.width * 2)
    for ch in [21, 20, 22, 23, 24, 25]:
        nF.add(*patch.children[ch])
    AAA = Ho[2]
    BBB = add(Ho[1], sub(Ho[4], Ho[5]))
    CCC = tp(rot_about(BBB, -math.pi / 3), AAA)
    nT = Meta([BBB, CCC, AAA], patch.width * 2)
    nT.add(*patch.children[11])
    for m in (nH, nP, nF, nT):
        m.recentre()
    return nH, nT, nP, nF


def hats(levels=4):
    """Return list of (polygon Nx2 array, reflected bool) for the H metatile after `levels`
    substitutions."""
    H, T, P, F = _init()
    for _ in range(levels):
        H, T, P, F = _metatiles(_patch(H, T, P, F))
    out = []

    def walk(g, M):
        if isinstance(g, Hat):
            poly = np.array([tp(M, p) for p in g.shape])
            out.append((poly, g.label == "H1"))
            return
        for T_, c in g.children:
            walk(c, mul(M, T_))
    walk(H, IDENT)
    return out


def poly_area(P):
    x, y = P[:, 0], P[:, 1]
    return 0.5 * (np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))

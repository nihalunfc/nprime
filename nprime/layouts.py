"""Layouts: maps from integers n to points (x, y) in the plane.

Every layout is a pure function of n, so any formula's outputs can be placed
on any layout and compared with the primes themselves.
"""
from __future__ import annotations

import math
import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=True)
def ulam_xy(ns: np.ndarray):
    """Square (Ulam) spiral, 1 at the origin, counter-clockwise from +x."""
    x = np.empty(ns.shape[0], np.float64)
    y = np.empty(ns.shape[0], np.float64)
    for i in prange(ns.shape[0]):
        n = ns[i]
        if n <= 1:
            x[i] = 0.0
            y[i] = 0.0
            continue
        k = int(math.ceil((math.sqrt(n) - 1.0) / 2.0))
        # guard float error
        while (2 * k - 1) * (2 * k - 1) >= n:
            k -= 1
        while (2 * k + 1) * (2 * k + 1) < n:
            k += 1
        t = 2 * k
        m = (t + 1) * (t + 1)
        if n >= m - t:
            x[i], y[i] = k - (m - n), -k
        elif n >= m - 2 * t:
            x[i], y[i] = -k, -k + (m - t - n)
        elif n >= m - 3 * t:
            x[i], y[i] = -k + (m - 2 * t - n), k
        else:
            x[i], y[i] = k, k - (m - 3 * t - n)
    return x, y


def sacks_xy(ns):
    r = np.sqrt(ns.astype(np.float64))
    th = 2.0 * np.pi * r
    return r * np.cos(th), r * np.sin(th)


def polar_xy(ns):
    """(r, theta) = (n, n radians): the '3Blue1Brown' spiral."""
    f = ns.astype(np.float64)
    return f * np.cos(f), f * np.sin(f)


def grid_xy(ns, m: int):
    """n laid out in rows of width m (residue classes become columns)."""
    return (ns % m).astype(np.float64), -(ns // m).astype(np.float64)


def wheel_xy(ns, m: int):
    """Residue wheel: angle = 2 pi (n mod m) / m, radius = n."""
    f = ns.astype(np.float64)
    th = 2 * np.pi * (ns % m) / m
    return f * np.cos(th), f * np.sin(th)


def hex_xy(ns):
    """Hexagonal spiral on a triangular lattice (1 at centre, rings outward)."""
    nmax = int(ns.max()) if ns.size else 1
    px = np.zeros(nmax + 1)
    py = np.zeros(nmax + 1)
    _hex_fill(px, py)
    return px[ns], py[ns]


@njit(cache=True)
def _hex_fill(px, py):
    dq = (1, 1, 0, -1, -1, 0)
    dr = (0, -1, -1, 0, 1, 1)
    N = px.shape[0] - 1
    n = 1
    k = 1
    while n < N:
        q = -k
        r = k  # direction 4 times k
        for side in range(6):
            for _ in range(k):
                n += 1
                if n > N:
                    return
                px[n] = q + r / 2.0
                py[n] = r * 0.8660254037844386
                q += dq[side]
                r += dr[side]
        k += 1


LAYOUTS = {
    "ulam": lambda ns, **k: ulam_xy(ns.astype(np.int64)),
    "sacks": lambda ns, **k: sacks_xy(ns),
    "polar": lambda ns, **k: polar_xy(ns),
    "grid": lambda ns, m=30, **k: grid_xy(ns, m),
    "wheel": lambda ns, m=44, **k: wheel_xy(ns, m),
    "hex": lambda ns, **k: hex_xy(ns),
}

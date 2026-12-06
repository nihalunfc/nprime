"""Prime-*counting* formulas (families 6-9 of the taxonomy)."""
from __future__ import annotations

import math
import os
from functools import lru_cache

import mpmath as mp
import numpy as np


# --- approximate counting --------------------------------------------------
def x_over_lnx(x):
    return x / math.log(x)


def legendre_1808(x):
    return x / (math.log(x) - 1.08366)


def li(x):
    return float(mp.li(x))


def Li(x):  # offset integral, Li(x) = li(x) - li(2)
    return float(mp.li(x) - mp.li(2))


def riemann_R(x):
    return float(mp.riemannr(x))


COUNTERS = {
    "x_lnx": ("x / ln x (Gauss, Legendre)", x_over_lnx),
    "legendre": ("x / (ln x - 1.08366) (Legendre 1808)", legendre_1808),
    "li": ("li(x) (Gauss)", li),
    "R": ("R(x) (Riemann)", riemann_R),
}


# --- exact counting: Lucy_Hedgehog / Legendre-phi style O(x^(3/4)) ---------
def lucy_pi(x: int) -> int:
    """Exact pi(x) without listing primes: dynamic programming over the
    O(sqrt x) distinct values floor(x/k). Same family as Legendre / Meissel-
    Lehmer; complexity O(x^(3/4))."""
    x = int(x)
    if x < 2:
        return 0
    r = math.isqrt(x)
    V = [x // i for i in range(1, r + 1)]
    V += list(range(V[-1] - 1, 0, -1))
    S = {v: v - 1 for v in V}
    for p in range(2, r + 1):
        if S[p] > S[p - 1]:
            sp = S[p - 1]
            p2 = p * p
            for v in V:
                if v < p2:
                    break
                S[v] -= S[v // p] - sp
    return S[x]


# --- zeta zeros and the explicit formula ----------------------------------
_ZERO_CACHE = os.path.join(os.path.dirname(__file__), "..", "..", "data", "zeta_zeros.npy")


def zeta_zeros(K: int, cache: str | None = None) -> np.ndarray:
    """Imaginary parts of the first K nontrivial zeta zeros (mpmath.zetazero,
    cached to disk). Cross-checked against Odlyzko's table for the first 10."""
    cache = os.path.abspath(cache or _ZERO_CACHE)
    have = np.load(cache) if os.path.exists(cache) else np.zeros(0)
    if have.size >= K:
        return have[:K]
    mp.mp.dps = 20
    new = [float(mp.zetazero(n).imag) for n in range(have.size + 1, K + 1)]
    out = np.concatenate([have, np.array(new)])
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.save(cache, out)
    return out


def _mobius(n):
    res, m, p = 1, n, 2
    while p * p <= m:
        if m % p == 0:
            m //= p
            if m % p == 0:
                return 0
            res = -res
        p += 1
    return -res if m > 1 else res


def explicit_pi(xs: np.ndarray, gammas: np.ndarray) -> np.ndarray:
    """Riemann's explicit formula truncated to the given zeros:

        J(x)  = li(x) - sum_rho li(x^rho) - ln 2 + int_x^inf dt / (t (t^2-1) ln t)
        pi(x) = sum_{n>=1} mu(n)/n J(x^(1/n))

    li(x^rho) is evaluated as Ei(rho ln x) with scipy's complex exp1, summing
    each conjugate pair as 2 Re. Vectorised over xs and zeros.
    """
    from scipy.special import exp1
    from scipy.integrate import quad

    rho = 0.5 + 1j * np.asarray(gammas)

    def J(y):
        if y < 2:
            return 0.0 if y < 1.0001 else float(mp.li(y)) - math.log(2)  # tail ~ tiny
        L = math.log(y)
        z = rho * L
        ei = -exp1(-z) + 1j * np.pi  # Ei(z) for Im z > 0
        osc = 2.0 * np.real(ei).sum()
        tail = quad(lambda t: 1.0 / (t * (t * t - 1) * math.log(t)), y, np.inf)[0]
        return float(mp.li(y)) - osc - math.log(2) + tail

    out = np.empty(len(xs))
    for i, x in enumerate(xs):
        s, n = 0.0, 1
        while x ** (1.0 / n) >= 2:
            mu = _mobius(n)
            if mu:
                s += mu / n * J(x ** (1.0 / n))
            n += 1
        out[i] = s
    return out


def twin_hl(x: float) -> float:
    """Hardy-Littlewood prediction for #twin pairs (p, p+2) with p <= x."""
    C2 = 0.6601618158468696
    return float(2 * C2 * mp.quad(lambda t: 1 / mp.log(t) ** 2, [2, x]))

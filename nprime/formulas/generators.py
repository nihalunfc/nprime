"""Prime-*generating* formulas (families 1-5 and 10 of the taxonomy)."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Callable

import numpy as np


@dataclass
class Generator:
    key: str
    name: str
    family: str
    expression: str
    fails_by: str          # misses | composites | cost | approximate
    fn: Callable[[int], np.ndarray]
    default_k: int = 10_000
    notes: str = ""
    extra: dict = field(default_factory=dict)


# --- Family: prime-rich polynomials -------------------------------------
def euler(K):
    n = np.arange(K, dtype=np.int64)
    return n * n + n + 41


def legendre(K):
    n = np.arange(K, dtype=np.int64)
    return 2 * n * n + 29


def fung_ruby(K):
    n = np.arange(K, dtype=np.int64)
    return np.abs(47 * n * n - 1701 * n + 10181)


def euler_shift_79(K):
    # n^2 - 79n + 1601 = Euler's polynomial at n-40: prime for n = 0..79 but
    # every prime appears twice, so the 80 "hits" are only 40 distinct primes.
    n = np.arange(K, dtype=np.int64)
    return n * n - 79 * n + 1601


# --- Family: Jones-Sato-Wada-Wiens prime-representing polynomial ---------
def jsww(a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p, q, r, s, t, u, v, w, x, y, z):
    """Positive values of this 26-variable polynomial are exactly the primes."""
    terms = [
        w * z + h + j - q,
        (g * k + 2 * g + k + 1) * (h + j) + h - z,
        2 * n + p + q + z - e,
        16 * (k + 1) ** 3 * (k + 2) * (n + 1) ** 2 + 1 - f * f,
        e ** 3 * (e + 2) * (a + 1) ** 2 + 1 - o * o,
        (a * a - 1) * y * y + 1 - x * x,
        16 * r * r * y ** 4 * (a * a - 1) + 1 - u * u,
        ((a + u * u * (u * u - a)) ** 2 - 1) * (n + 4 * d * y) ** 2 + 1 - (x + c * u) ** 2,
        n + l + v - y,
        (a * a - 1) * l * l + 1 - m * m,
        a * i + k + 1 - l - i,
        p + l * (a - n - 1) + b * (2 * a * n + 2 * a - n * n - 2 * n - 2) - m,
        q + y * (a - p - 1) + s * (2 * a * p + 2 * a - p * p - 2 * p - 2) - x,
        z + p * l * (a - p) + t * (2 * a * p - p * p - 1) - p * m,
    ]
    return (k + 2) * (1 - sum(t * t for t in terms))


def jsww_random(K, hi=8, seed=7):
    rng = random.Random(seed)
    out = np.empty(K, dtype=object)
    for idx in range(K):
        out[idx] = jsww(*[rng.randint(0, hi) for _ in range(26)])
    return out


# --- Family: prime-representing constants --------------------------------
def mills_primes(K):
    """Mills primes p_{n+1} = smallest prime > p_n^3 (Caldwell & Cheng 2005).

    The constant A = lim p_n^(3^-n) can only be written down *after* these
    primes are known: the circularity is the fault this family shows.
    """
    import sympy
    out = [2]
    while len(out) < K:
        out.append(int(sympy.nextprime(out[-1] ** 3)))
    return np.array(out, dtype=object)


def mills_digits_needed(primes):
    """Decimal digits of A needed so that floor(A^(3^n)) is exact, per n.

    d/dA of A^(3^n) is 3^n A^(3^n - 1) ~ 3^n p_n / A, so to keep the error
    below the gap to the next integer we need ~log10(3^n p_n) digits.
    """
    return [math.ceil(n * math.log10(3) + len(str(p))) + 1 for n, p in enumerate(primes, 1)]


# --- Family: indicator-based exact formulas ------------------------------
def willans_nth_prime(n: int, counter: list) -> int:
    """Willans (1964): p_n = 1 + sum_{i=1}^{2^n} floor( (n / sum_{j=1}^{i} F(j))^(1/n) ),
    F(j) = floor(cos^2(pi ((j-1)!+1)/j)) = [j is 1 or prime] (Wilson).

    We evaluate F exactly via the integer form ((j-1)! + 1) % j == 0 and count
    the big-integer operations performed in ``counter[0]``.
    """
    fact = 1  # (j-1)!
    acc = 0
    total = 1
    for i in range(1, 2 ** n + 1):
        j = i
        if j > 1:
            fact *= (j - 1)
        F = 1 if (fact + 1) % j == 0 else 0
        counter[0] += 3  # multiply, add, mod
        acc += F
        # floor((n/acc)^(1/n)) is 1 iff acc <= n, else 0
        total += 1 if acc <= n else 0
        counter[0] += 2
    return total


def willans(K):
    out = []
    ops = []
    for n in range(1, K + 1):
        c = [0]
        out.append(willans_nth_prime(n, c))
        ops.append(c[0])
    arr = np.array(out, dtype=np.int64)
    willans.ops = ops
    return arr


# --- Family: recurrence generators ----------------------------------------
def rowland(K):
    """a(1)=7, a(n)=a(n-1)+gcd(n,a(n-1)); returns the differences a(n)-a(n-1)."""
    a = 7
    d = np.empty(K, dtype=np.int64)
    for n in range(2, K + 2):
        g = math.gcd(n, a)
        a += g
        d[n - 2] = g
    return d


# --- Family: special forms ------------------------------------------------
def lucas_lehmer(p: int) -> bool:
    if p == 2:
        return True
    m = (1 << p) - 1
    s = 4
    for _ in range(p - 2):
        s = (s * s - 2) % m
    return s == 0


def mersenne(K):
    """For the first K primes p, 1 if 2^p-1 is prime else 0."""
    from ..sieve import primes_between
    ps = primes_between(2, 100_000)[:K]
    return np.array([1 if lucas_lehmer(int(p)) else 0 for p in ps], dtype=np.int64), ps


GENERATORS = {
    "euler": Generator("euler", "Euler's polynomial", "Prime-rich polynomials", "n^2 + n + 41",
                       "composites", euler, 100_000, "prime for n = 0..39; n = 40 gives 41^2"),
    "legendre": Generator("legendre", "Legendre's polynomial", "Prime-rich polynomials", "2n^2 + 29",
                          "composites", legendre, 100_000, "prime for n = 0..28"),
    "fung_ruby": Generator("fung_ruby", "Fung-Ruby polynomial", "Prime-rich polynomials",
                           "|47n^2 - 1701n + 10181|", "composites", fung_ruby, 100_000,
                           "prime for n = 0..42"),
    "euler79": Generator("euler79", "Shifted Euler n^2-79n+1601", "Prime-rich polynomials",
                         "n^2 - 79n + 1601", "composites", euler_shift_79, 100_000,
                         "prime for n = 0..79, but each prime twice"),
    "jsww": Generator("jsww", "Jones-Sato-Wada-Wiens (1976)", "Prime-only multivariable polynomials",
                      "26 variables, degree 25", "cost", jsww_random, 200_000,
                      "positive values are exactly the primes; random inputs in 0..8"),
    "mills": Generator("mills", "Mills' constant", "Prime-representing constants",
                       "floor(A^(3^n)), A = 1.30637788...", "misses", mills_primes, 7),
    "willans": Generator("willans", "Willans' formula", "Indicator-based exact formulas",
                         "1 + sum_{i<=2^n} floor((n / sum_{j<=i} F(j))^(1/n))", "cost", willans, 9),
    "rowland": Generator("rowland", "Rowland's sequence", "Recurrence generators",
                         "a(n) = a(n-1) + gcd(n, a(n-1))", "misses", rowland, 1_000_000),
}

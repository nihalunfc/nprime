"""Self numbers: the exact density as a carry series (phase 7, Kaprekar, round 2).

x is a self number when no m has f(m) = m + s_b(m) = x. Two preimages m < m + d of the same x need
s(m + d) = s(m) - d. Adding d to m with c carries gives s(m + d) = s(m) + s(d) - (b - 1) c, so
c = (d + s(d)) / (b - 1): d is a multiple of b - 1 (b even) and the addition must carry exactly c times.

Since every x has on average one preimage, the self density is
    delta_b = sum_k (k - 1) rho_k,  rho_k = density of x with k preimages,
and   P - T <= delta_b <= P,  where P = sum over gaps d of the density of pairs (m, m + d) with equal f
(= sum_k C(k,2) rho_k) and T = density of preimage triples (= sum_k C(k,3) rho_k).
Each pair or triple density is the probability of an exact carry pattern for uniformly random b-adic digits,
a finite exact computation. For j <= b the pair term at gap j(b - 1) is
    P_j = (b - 1) j b^-(j+2) ((b - j) + (j - 1)/b),
and the sum of this expression over ALL j >= 1 is exactly (b-2)(b+1)/(b^2(b-1)) (22/225 in base 10).
The true terms differ for j > b, so the true density is not that rational number.
"""
from __future__ import annotations

from decimal import Decimal, getcontext
from fractions import Fraction as F


def _digits(d, b):
    out = []
    while d:
        out.append(d % b)
        d //= b
    return out


def _s(d, b):
    return sum(_digits(d, b))


def carries_needed(d, b):
    q, r = divmod(d + _s(d, b), b - 1)
    return q if r == 0 else None


def pair_density(d, b):
    """Exact density of m with f(m) = f(m + d)."""
    c = carries_needed(d, b)
    if c is None:
        return F(0)
    dist = {(0, 0): F(1)}
    for dg in _digits(d, b):
        nd = {}
        for (cin, k), p in dist.items():
            pc = F(dg + cin, b)
            for co, pp in ((1, pc), (0, 1 - pc)):
                if pp:
                    nd[(co, k + co)] = nd.get((co, k + co), 0) + p * pp
        dist = nd
    tot = F(0)
    for (cin, k), p in dist.items():
        if cin == 0:
            tot += p if k == c else 0
        elif c - k >= 0:
            tot += p * F(1, b) ** (c - k) * F(b - 1, b)
    return tot


def triple_density(d1, d2, b):
    """Exact density of m with f(m) = f(m + d1) = f(m + d1 + d2)."""
    t1, t2 = carries_needed(d1, b), carries_needed(d2, b)
    if t1 is None or t2 is None:
        return F(0)
    D1, D2 = _digits(d1, b), _digits(d2, b)
    st = {(0, 0, 0, 0): F(1)}
    pos = 0
    tot = F(0)
    while st and pos < 400:
        x1 = D1[pos] if pos < len(D1) else 0
        x2 = D2[pos] if pos < len(D2) else 0
        if pos >= max(len(D1), len(D2)):
            for key in [k for k in st if k[0] == 0 and k[1] == 0]:
                if key[2] == t1 and key[3] == t2:
                    tot += st[key]
                del st[key]
        nd = {}
        for (c1, c2, k1, k2), p in st.items():
            for a in range(b):
                t = a + x1 + c1
                o1, a2 = divmod(t, b)
                o2 = (a2 + x2 + c2) // b
                n = (o1, o2, k1 + o1, k2 + o2)
                if n[2] > t1 or n[3] > t2:
                    continue
                nd[n] = nd.get(n, 0) + p / b
        st = nd
        pos += 1
    return tot


def p_two_digit(j, b):
    return F((b - 1) * j, b ** (j + 2)) * ((b - j) + F(j - 1, b))


def formula(b):
    return F((b - 2) * (b + 1), b * b * (b - 1))


def bounds(b, J=60, JT=20):
    """Rigorous-up-to-tail bounds P - T <= delta_b <= P (tails are below b^-(JT-2))."""
    P = sum((pair_density(j * (b - 1), b) for j in range(1, J + 1)), F(0))
    T = sum((triple_density(i * (b - 1), j * (b - 1), b) for i in range(1, JT + 1) for j in range(1, JT + 1)), F(0))
    return P, T


def run(bases=(8, 10, 12), J=60, JT=20):
    getcontext().prec = 30
    dec = lambda f: Decimal(f.numerator) / Decimal(f.denominator)
    rows = []
    for b in bases:
        P, T = bounds(b, J, JT)
        Fm = formula(b)
        two = all(pair_density(j * (b - 1), b) == p_two_digit(j, b) for j in range(1, b + 1))
        cont = sum((p_two_digit(j, b) for j in range(1, 6 * b + 60)), F(0))
        rows.append(dict(base=b, lower=str(dec(P - T)), upper=str(dec(P)), formula=str(dec(Fm)),
                         excess_lower=float(P - T - Fm), two_digit_terms_match=two,
                         continued_series_minus_formula=float(cont - Fm),
                         formula_refuted=(P - T) > Fm))
    return rows

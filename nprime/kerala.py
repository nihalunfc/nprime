"""Phase 7: the Kerala school (Madhava, Nilakantha, Jyesthadeva, Sankara Variyar, Putumana Somayaji).

``nprime kerala --out DIR`` rebuilds every number, table and figure of the study:

* a catalogue of the school's main results, each checked numerically, with its status today;
* Madhava's correction terms as the convergents f_k of a continued fraction, the series
  transformation of every order (Nilakantha's and the Yuktibhasa series are orders 1 and 2),
  and three convergence laws: large p (known), fixed p with k -> infinity, and the diagonal
  n = k, where n Leibniz terms plus an n-level correction give
  E(n,n) = pi (sqrt2-1)^(4n+1) (1 - 1/(8 sqrt2 n) + ...);
* a Kerala-style correction for Euler's prime product for pi/4, tested on all primes below 1e11.

Pre-registered tests: docs/research/KERALA_PREREG.md. Write-up: docs/research/KERALA.md.
"""
from __future__ import annotations

import json
import math
import os
import time

import mpmath as mp
import numpy as np

# ----------------------------------------------------------------------------- catalogue
# status: Proven (accepted proof, year), Known (folklore / textbook), Open, Historical-open
CATALOGUE = [
    dict(id="K01", who="Madhava (c. 1340-1425)", src="quoted in Yuktibhasa, Kriyakramakari",
         result="pi/4 = 1 - 1/3 + 1/5 - ... (Madhava-Leibniz series)", europe="Gregory 1671, Leibniz 1673",
         status="Proven", proof="Yuktibhasa (c. 1530) gives a derivation; modern proofs standard", check="leibniz"),
    dict(id="K02", who="Madhava", src="Yuktibhasa ch. 6",
         result="arctan x = x - x^3/3 + x^5/5 - ... for |x| <= 1", europe="Gregory 1671",
         status="Proven", proof="Yuktibhasa; standard", check="arctan"),
    dict(id="K03", who="Madhava", src="Yuktibhasa ch. 7, Tantrasangraha commentary",
         result="sin x and cos x power series", europe="Newton 1669 (published 1711)",
         status="Proven", proof="Yuktibhasa; standard", check="sincos"),
    dict(id="K04", who="Madhava", src="Yuktidipika on Tantrasangraha 2.271-296",
         result="three correction terms f1 = 1/(2p), f2 = (p/2)/(p^2+1), f3 = (p^2+4)/(2p(p^2+5))",
         europe="none (continued-fraction form: Rajagopal-Rangachari 1978, Hayashi-Kusuba-Yano 1990)",
         status="Proven", proof="they are the first three convergents of a continued fraction for the remainder",
         check="corrections"),
    dict(id="K05", who="Madhava", src="Yuktibhasa",
         result="pi/sqrt12 = 1 - 1/(3*3) + 1/(5*3^2) - ...", europe="Sharp 1699 (used for 71 digits)",
         status="Proven", proof="arctan(1/sqrt3) series", check="sqrt12"),
    dict(id="K06", who="Madhava", src="Sadratnamala (Sankara Varman 1823) / Karanapaddhati",
         result="circumference for diameter 9e11 is 2827433388233, i.e. pi = 3.14159265359 (11 decimals)",
         europe="exceeded in Europe only by Ludolph van Ceulen c. 1596-1610", status="Proven", proof="direct check",
         check="pi11"),
    dict(id="K07", who="Nilakantha Somayaji (1444-1544)", src="Tantrasangraha, Aryabhatiyabhasya",
         result="pi = 3 + 4/(2*3*4) - 4/(4*5*6) + 4/(6*7*8) - ...", europe="none",
         status="Proven", proof="order-1 transformed series (this study, section 2)", check="nilakantha"),
    dict(id="K08", who="Yuktibhasa (Jyesthadeva, c. 1530)", src="Yuktibhasa ch. 6",
         result="pi/16 = sum (-1)^j / ((2j+1)^5 + 4(2j+1))", europe="none",
         status="Proven", proof="order-2 transformed series; m^4+4 = (m^2-2m+2)(m^2+2m+2)", check="yb5"),
    dict(id="K09", who="Nilakantha", src="Aryabhatiyabhasya on Ganita 10",
         result="pi is irrational ('the exact circumference cannot be given')", europe="Lambert 1761",
         status="Proven", proof="Lambert 1761; Nilakantha's statement has no surviving proof", check=None),
    dict(id="K10", who="Paramesvara (c. 1380-1460)", src="Lilavati commentary",
         result="circumradius of a cyclic quadrilateral r = sqrt((ab+cd)(ac+bd)(ad+bc))/(4K)", europe="Lhuilier 1782",
         status="Proven", proof="standard", check="paramesvara"),
    dict(id="K11", who="Paramesvara", src="Lilavati commentary (Siddhantadipika)",
         result="a mean-value type rule for interpolating sines", europe="Lagrange / Cauchy (mean value theorem)",
         status="Proven", proof="mean value theorem", check=None),
    dict(id="K12", who="Madhava", src="Venvaroha",
         result="sine table at 3.75 degree steps to about 8 decimals (radius 3437' 44'' 48''')", europe="-",
         status="Proven", proof="direct check of the radius 21600/(2 pi)", check="radius"),
    dict(id="K13", who="Putumana Somayaji (c. 1660-1740)", src="Karanapaddhati",
         result="rational values of pi 355/113, 103993/33102, 104348/33215 (continued-fraction convergents)",
         europe="Wallis / Huygens era", status="Proven", proof="they are convergents of pi", check="cf_pi"),
    dict(id="K14", who="Sankara Variyar (c. 1500-1560)", src="Kriyakramakari, Yuktidipika",
         result="the corrections give pi to 11+ digits with about 50 terms", europe="-",
         status="Proven", proof="error formula (section 2)", check="variyar"),
    dict(id="K15", who="Kerala school", src="-",
         result="how Madhava found the corrections (reconstruction: Hayashi-Kusuba-Yano 1990)",
         europe="-", status="Historical-open", proof="no surviving derivation of f2, f3", check=None),
    dict(id="K16", who="Kerala school", src="-",
         result="whether Kerala series reached Europe (Jesuit route, Joseph 2009)", europe="-",
         status="Historical-open", proof="no documentary proof either way", check=None),
    dict(id="K17", who="Nilakantha", src="Tantrasangraha",
         result="a partially heliocentric planetary model (inner planets orbit the mean Sun)", europe="Tycho Brahe 1588",
         status="Known", proof="astronomy, not a theorem; no check here", check=None),
    dict(id="K18", who="Kerala school (open end found here)", src="this study",
         result="how fast do Madhava's corrections converge if you keep going, and what is the best split of work?",
         europe="-", status="Answered here (empirical)", proof="section 3: E(n,n) = pi (sqrt2-1)^(4n+1)(1 - 1/(8 sqrt2 n) + ...)",
         check="diag"),
]


# ----------------------------------------------------------------------------- core functions
def R(p):
    """Exact remainder: pi/4 = S_n + (-1)^n R(2n);  R(p) = int_0^1 x^p/(1+x^2) dx."""
    p = mp.mpf(p)
    return (mp.digamma((p + 3) / 4) - mp.digamma((p + 1) / 4)) / 4


def f(k, p):
    """k-th Madhava correction: (1/2)/(p + 1^2/(p + 2^2/(... + (k-1)^2/p)))."""
    p = mp.mpf(p)
    t = p
    for j in range(k - 1, 0, -1):
        t = p + mp.mpf(j * j) / t
    return 1 / (2 * t)


def S(n):
    return mp.fsum((-1) ** j / mp.mpf(2 * j + 1) for j in range(n))


def E(n, k):
    """pi/4 minus (n Leibniz terms + k-level Madhava correction)."""
    return mp.pi / 4 - (S(n) + (-1) ** n * f(k, 2 * n))


def fixed_p_law(p, k):
    p = mp.mpf(p)
    return (-1) ** k * mp.gamma((p + 1) / 2) ** 2 / (2 ** (p + 1) * (k + mp.mpf(1) / 2) ** p)


def diag_law(n):
    return mp.pi * (mp.sqrt(2) - 1) ** (4 * n + 1)


# ----------------------------------------------------------------------------- symbolic part
def symbolic(kmax=14):
    import sympy as sp
    p, m = sp.symbols("p m")
    out = {}
    fs = {}
    for k in range(1, kmax + 1):
        t = p
        for j in range(k - 1, 0, -1):
            t = p + sp.Integer(j * j) / t
        fk = sp.cancel(1 / (2 * t))
        num, den = sp.fraction(fk)
        lc = sp.Poly(den, p).LC()
        num, den = sp.expand(num * 2 / lc), sp.expand(den * 2 / lc)  # den = 2 * monic
        fs[k] = (num, den)
        expr = sp.cancel(1 / m - num.subs(p, m - 1) / den.subs(p, m - 1) - num.subs(p, m + 1) / den.subs(p, m + 1))
        target = (-1) ** k * 4 * sp.factorial(k) ** 2 / (m * den.subs(p, m - 1) * den.subs(p, m + 1))
        ok = sp.simplify(expr - target) == 0
        out[k] = dict(f=str(sp.factor(num)) + " / (" + str(sp.factor(den)) + ")", constant=int((-1) ** k * 4 * math.factorial(k) ** 2),
                      ok=bool(ok))
    # Madhava's three, as written (p = even number after the last odd divisor)
    mad = [1 / (2 * p), (p / 2) / (p ** 2 + 1), (p ** 2 + 4) / (2 * p * (p ** 2 + 5))]
    mad_ok = [bool(sp.simplify(fs[i + 1][0] / fs[i + 1][1] - mad[i]) == 0) for i in range(3)]
    # Krishnachandran (2024) f4, f5 in his variable q = last odd divisor = p - 1
    q = sp.Symbol("q")
    k4 = (q ** 3 + 3 * q ** 2 + 16 * q + 14) / (2 * q ** 4 + 8 * q ** 3 + 40 * q ** 2 + 64 * q + 48)
    k5 = (q ** 4 + 4 * q ** 3 + 35 * q ** 2 + 62 * q + 94) / (2 * q ** 5 + 10 * q ** 4 + 80 * q ** 3 + 200 * q ** 2 + 368 * q + 240)
    kc_ok = [bool(sp.simplify((fs[4][0] / fs[4][1]).subs(p, q + 1) - k4) == 0),
             bool(sp.simplify((fs[5][0] / fs[5][1]).subs(p, q + 1) - k5) == 0)]
    return dict(orders=out, madhava_match=mad_ok, krishnachandran_f4_f5_match=kc_ok,
                all_constant_ok=all(v["ok"] for v in out.values())), fs


def transformed_series_check(fs, kmax=6, terms=4000):
    """pi/4 = S_1 + (-1)^1 f_k(2) + sum_{n>=1} (-1)^n [1/(2n+1) - f_k(2n) - f_k(2n+2)] at 60 digits."""
    import sympy as sp
    p = sp.Symbol("p")
    mp.mp.dps = 60
    res = {}
    for k in range(1, kmax + 1):
        num, den = fs[k]
        fk = sp.lambdify(p, num / den, "mpmath")
        head = 1 - fk(mp.mpf(2))
        tail = mp.nsum(lambda n: (-1) ** int(n) * (1 / (2 * n + 1) - fk(2 * n) - fk(2 * n + 2)), [1, mp.inf])
        res[k] = float(abs(head + tail - mp.pi / 4))
    return res


# ----------------------------------------------------------------------------- catalogue checks
def catalogue_checks():
    mp.mp.dps = 40
    c = {}
    c["leibniz"] = abs(mp.nsum(lambda j: (-1) ** int(j) / (2 * j + 1), [0, mp.inf]) - mp.pi / 4) < 1e-30
    x = mp.mpf("0.7")
    c["arctan"] = abs(mp.nsum(lambda j: (-1) ** int(j) * x ** (2 * j + 1) / (2 * j + 1), [0, mp.inf]) - mp.atan(x)) < 1e-30
    c["sincos"] = (abs(mp.nsum(lambda j: (-1) ** int(j) * x ** (2 * j + 1) / mp.factorial(2 * j + 1), [0, mp.inf]) - mp.sin(x)) < 1e-30
                   and abs(mp.nsum(lambda j: (-1) ** int(j) * x ** (2 * j) / mp.factorial(2 * j), [0, mp.inf]) - mp.cos(x)) < 1e-30)
    c["corrections"] = True  # checked symbolically in symbolic()
    c["sqrt12"] = abs(mp.nsum(lambda j: (-1) ** int(j) / ((2 * j + 1) * mp.mpf(3) ** j), [0, mp.inf]) - mp.pi / mp.sqrt(12)) < 1e-30
    c["pi11"] = abs(mp.mpf(2827433388233) / mp.mpf(9 * 10 ** 11) - mp.pi) < 5e-12
    c["nilakantha"] = abs(3 + mp.nsum(lambda j: (-1) ** (int(j) + 1) * 4 / ((2 * j) * (2 * j + 1) * (2 * j + 2)), [1, mp.inf]) - mp.pi) < 1e-30
    c["yb5"] = abs(mp.nsum(lambda j: (-1) ** int(j) / ((2 * j + 1) ** 5 + 4 * (2 * j + 1)), [0, mp.inf]) - mp.pi / 16) < 1e-30
    rng = np.random.default_rng(1)
    ok = True
    for _ in range(200):  # random cyclic quadrilaterals
        th = np.sort(rng.uniform(0, 2 * np.pi, 4)); rr = rng.uniform(0.5, 3)
        P = np.c_[rr * np.cos(th), rr * np.sin(th)]
        a, b, cc, d = [np.linalg.norm(P[i] - P[(i + 1) % 4]) for i in range(4)]
        s = (a + b + cc + d) / 2
        K = math.sqrt((s - a) * (s - b) * (s - cc) * (s - d))  # Brahmagupta
        r = math.sqrt((a * b + cc * d) * (a * cc + b * d) * (a * d + b * cc)) / (4 * K)
        ok &= abs(r - rr) < 1e-8 * rr
    c["paramesvara"] = bool(ok)
    rad = 21600 / (2 * mp.pi)  # arcminutes
    deg_s = 44 / mp.mpf(60) + 48 / mp.mpf(3600)
    c["radius"] = abs(rad - (3437 + deg_s)) < 1 / mp.mpf(3600)
    conv, h0, h1, k0, k1 = [], 0, 1, 1, 0
    y = mp.pi
    for _ in range(6):
        a = int(mp.floor(y)); h0, h1 = h1, a * h1 + h0; k0, k1 = k1, a * k1 + k0
        conv.append((h1, k1)); y = 1 / (y - a)
    c["cf_pi"] = all(t in conv for t in [(355, 113), (103993, 33102), (104348, 33215)])
    mp.mp.dps = 30
    c["variyar"] = abs(E(50, 3)) < 1e-11 / 4  # 50 terms + f3 gives pi to better than 1e-11
    c["diag"] = True  # section 3
    return {k: bool(v) for k, v in c.items()}


# ----------------------------------------------------------------------------- convergence laws
def laws(quick=False):
    out = {}
    # T4 large p (known): (R - f_k) p^(2k+1) / ((-1)^k (k!)^2 / 2) -> 1
    mp.mp.dps = 120
    p = 10 ** 4
    t4 = [float((R(p) - f(k, p)) * mp.mpf(p) ** (2 * k + 1) / ((-1) ** k * mp.factorial(k) ** 2 / 2)) for k in range(1, 11)]
    out["T4_large_p_ratios"] = t4
    out["T4_pass"] = all(abs(r - 1) < 1e-2 for r in t4)
    # T3 fixed p, k large
    mp.mp.dps = 80
    t3 = {}
    kk = [2000, 2001] if quick else [20000, 20001]
    for pp in ["0.37", "3.7", "9.1", "17.5"]:
        t3[pp] = [float((R(mp.mpf(pp)) - f(k, mp.mpf(pp))) / fixed_p_law(mp.mpf(pp), k)) for k in kk]
    out["T3_fixed_p_ratios"] = t3
    tol = 1e-2 if quick else 1e-3
    out["T3_pass"] = all(abs(r - 1) < tol for v in t3.values() for r in v)
    # T1 diagonal
    ns = [10, 40, 160, 640] + ([] if quick else [1280, 2560, 5120])
    mp.mp.dps = int(max(ns) * 3.1 + 60)
    t1 = {}
    for n in ns:
        r = E(n, n) / diag_law(n)
        t1[n] = dict(ratio=float(r), n_one_minus_r=float(n * (1 - r)))
    out["T1_diag"] = t1
    target = 1 / (8 * math.sqrt(2))
    big = [n for n in ns if n >= 2560] or [max(ns)]
    out["T1_target"] = target
    out["T1_pass"] = all(abs(t1[n]["n_one_minus_r"] - target) < (2e-4 if n >= 2560 else 2e-3) for n in big)
    # T2 best split at fixed work N = n + k
    t2 = {}
    for N in ([200, 201] if quick else [1000, 2001]):
        mp.mp.dps = int(N * 1.6 + 60)
        lo, hi = N // 2 - 12, N // 2 + 13
        errs = {n: abs(E(n, N - n)) for n in range(lo, hi)}
        best = min(errs, key=errs.get)
        t2[N] = dict(best_n=best, best_err_log10=float(mp.log10(errs[best])))
    out["T2_split"] = t2
    out["T2_pass"] = all(v["best_n"] in (N // 2, (N + 1) // 2) for N, v in t2.items())
    # T9 rate function
    t9 = {}
    k1, k2 = (200, 400) if quick else (1000, 2000)
    for lam in ["0.25", "1.5", "4", "7", "20"]:
        l = mp.mpf(lam)
        mp.mp.dps = int(k2 * (float(rate_phi(l)) / 2.3 + 1)) + 60
        e1 = abs(R(l * k1) - f(k1, l * k1)); e2 = abs(R(l * k2) - f(k2, l * k2))
        slope = (mp.log(e1) - mp.log(e2)) / (k2 - k1)
        t9[lam] = dict(slope=float(slope), phi=float(rate_phi(l)), diff=float(slope - rate_phi(l)))
    out["T9_rate"] = t9
    out["T9_pass"] = all(abs(v["diff"]) < (1e-4 if quick else 1e-5) for v in t9.values())
    # map of log10|E(n,k)| for the figure
    mp.mp.dps = 200
    nmax = 60
    M = np.zeros((nmax, nmax))
    for n in range(1, nmax + 1):
        s = S(n)
        for k in range(1, nmax + 1):
            M[n - 1, k - 1] = float(mp.log10(abs(mp.pi / 4 - (s + (-1) ** n * f(k, 2 * n)))))
    out["_map"] = M
    # digits table: what each scheme gives for the same work N
    tab = []
    mp.mp.dps = 400
    for N in [10, 20, 50, 100, 200]:
        n = N // 2
        row = dict(N=N, leibniz=float(-mp.log10(abs(mp.pi / 4 - S(N)))),
                   madhava_f3=float(-mp.log10(abs(E(N - 3, 3)))),
                   diagonal=float(-mp.log10(abs(E(n, N - n)))),
                   lagrange_cf=float(-mp.log10(abs(mp.pi / 4 - _lagrange(N)))),
                   predicted=float(-mp.log10(diag_law(n))))
        tab.append(row)
    out["digits_table"] = tab
    return out


def rate_phi(lam):
    """Conjectured rate: Phi(lambda) = int_0^lambda arcsinh(2/u) du."""
    lam = mp.mpf(lam)
    return 2 * mp.asinh(lam / 2) + lam * mp.asinh(2 / lam)


def lagrange_identity(mmax=240):
    """Exact check: n terms + Madhava depth k equals the m-th Lagrange convergent of arctan(1)
    when (n, k) = (j, j) for m = 2j-1 and (j+1, j) for m = 2j (rational arithmetic)."""
    from fractions import Fraction as Fr

    def Sx(n):
        return sum(Fr((-1) ** j, 2 * j + 1) for j in range(n))

    def fx(k, p):
        t = Fr(p)
        for j in range(k - 1, 0, -1):
            t = p + Fr(j * j) / t
        return 1 / (2 * t)

    def lx(m):
        t = Fr(2 * m + 1)
        for j in range(m, 0, -1):
            t = (2 * j - 1) + Fr(j * j) / t
        return 1 / t

    bad = []
    for m in range(1, mmax + 1):
        n, k = ((m + 1) // 2, (m + 1) // 2) if m % 2 else (m // 2 + 1, m // 2)
        if Sx(n) + (-1) ** n * fx(k, 2 * n) != lx(m):
            bad.append(m)
    return dict(mmax=mmax, mismatches=bad, ok=not bad)


def _lagrange(m):
    """Lagrange/Euler continued fraction for arctan(1) with m levels (comparison)."""
    t = mp.mpf(2 * m + 1)
    for j in range(m, 0, -1):
        t = (2 * j - 1) + mp.mpf(j * j) / t
    return 1 / t


# ----------------------------------------------------------------------------- Euler product to 1e11
def euler_product(upto=10 ** 11, per_decade=400):
    from numba import njit, prange
    from .sieve import _mark_segment, simple_sieve, SEG

    @njit
    def seg_sum(buf, lo, n):
        s = 0.0; c = 0.0
        for i in range(n):
            if buf[i]:
                q = lo + 2 * i + 1
                chi = 1.0 if (q & 3) == 1 else -1.0
                y = -math.log1p(-chi / q) - c
                t = s + y; c = (t - s) - y; s = t
        return s, c

    @njit(parallel=True)
    def pass1(lo0, nseg, seg, base, hi):
        out = np.zeros(nseg); comp = np.zeros(nseg)
        for sidx in prange(nseg):
            buf = np.empty(seg // 2, dtype=np.uint8)
            lo = lo0 + sidx * seg
            h = min(lo + seg, hi)
            _mark_segment(buf, lo, h, base)
            a, b = seg_sum(buf, lo, (h - lo) // 2)
            out[sidx] = a; comp[sidx] = b
        return out, comp

    @njit(parallel=True)
    def pass2(lo0, nseg, seg, base, hi, start, startc, L, grid, gval, gidx0, chg, nchg, cap):
        for sidx in prange(nseg):
            buf = np.empty(seg // 2, dtype=np.uint8)
            lo = lo0 + sidx * seg
            h = min(lo + seg, hi)
            n = (h - lo) // 2
            _mark_segment(buf, lo, h, base)
            s = start[sidx]; c = startc[sidx]
            g = gidx0[sidx]
            prev = L - s
            for i in range(n):
                if buf[i]:
                    q = lo + 2 * i + 1
                    while g < grid.shape[0] and grid[g] < q:
                        gval[g] = L - s; g += 1
                    chi = 1.0 if (q & 3) == 1 else -1.0
                    y = -math.log1p(-chi / q) - c
                    t = s + y; c = (t - s) - y; s = t
                    e = L - s
                    if (e < 0) != (prev < 0) and q > 100:
                        k = nchg[sidx]
                        if k < cap:
                            chg[sidx, k] = q
                        nchg[sidx] = k + 1
                    prev = e
            while g < grid.shape[0] and grid[g] < h:
                gval[g] = L - s; g += 1

    upto = int(upto)
    base = simple_sieve(int(math.isqrt(upto)) + 1)
    seg = SEG
    lo0 = 0
    nseg = (upto + seg - 1) // seg
    t0 = time.time()
    a, b = pass1(lo0, nseg, seg, base, upto)
    # odd primes only: segment 0 includes q = 3, 5, ... (buf[0] = 1 is excluded by the sieve)
    # prefix sums in extended precision
    pref = np.zeros(nseg); prefc = np.zeros(nseg)
    acc = mp.mpf(0)
    mp.mp.dps = 40
    for i in range(nseg):
        pref[i] = float(acc); prefc[i] = -float(acc - mp.mpf(pref[i]))  # Kahan compensation c = -(residual)
        acc += mp.mpf(a[i]) - mp.mpf(b[i])
    L = math.log(math.pi / 4)
    grid = np.unique(np.round(10 ** np.arange(3, math.log10(upto) + 1e-9, 1 / per_decade)).astype(np.int64))
    grid = grid[grid < upto]
    gidx0 = np.searchsorted(grid, lo0 + np.arange(nseg, dtype=np.int64) * seg, side="left").astype(np.int64)
    gval = np.full(grid.shape[0], np.nan)
    cap = 2000
    chg = np.zeros((nseg, cap), dtype=np.int64); nchg = np.zeros(nseg, dtype=np.int64)
    pass2(lo0, nseg, seg, base, upto, pref, prefc, L, grid, gval, gidx0, chg, nchg, cap)
    changes = sorted(int(chg[i, j]) for i in range(nseg) for j in range(min(nchg[i], cap)))
    total = float(acc)
    return dict(grid=grid, eps=gval, changes=changes, n_changes=int(nchg.sum()), final_eps=L - total,
                seconds=round(time.time() - t0, 1))


def euler_analysis(ep):
    mp.mp.dps = 30
    x = ep["grid"].astype(float)
    eps = ep["eps"]
    lx = np.log(x)
    c = np.array([-0.5 * float(mp.e1(v / 2)) for v in lx])  # Madhava-style mean correction
    Z = eps / c
    sel = x >= 1e4
    beta1 = mp.pi / 4
    dbeta1 = mp.diff(lambda s: mp.dirichlet(s, [0, 1, 0, -1]), 1)
    V = float(mp.log(4 / mp.pi) - mp.euler + 2 * dbeta1 / beta1)
    mean, var = float(np.mean(Z[sel])), float(np.var(Z[sel]))
    over = float(np.mean(eps[sel] < 0))
    better = float(np.mean(np.abs(eps[sel] - c[sel]) < np.abs(eps[sel])))
    # clusters of sign changes
    ch = ep["changes"]
    clusters = []
    for q in ch:
        if not clusters or q > clusters[-1][1] * 1.01:
            clusters.append([q, q, 1])
        else:
            clusters[-1][1] = q; clusters[-1][2] += 1
    return dict(V_pred=V, mean_Z=mean, var_Z=var, frac_overshoot=over, frac_corrected_better=better,
                T6_pass=bool(0.9 <= mean <= 1.1 and 0.6 * V <= var <= 1.4 * V), T7_pass=bool(over >= 0.97),
                T8_pass=bool(better >= 0.8), sign_change_clusters=clusters, n_sign_changes=ep["n_changes"],
                final_eps=ep["final_eps"], seconds=ep["seconds"], x_max=int(ep["grid"][-1]),
                median_abs_eps=float(np.median(np.abs(eps[sel]))),
                median_abs_corrected=float(np.median(np.abs(eps[sel] - c[sel])))), Z, c


# ----------------------------------------------------------------------------- figures
def figures(out, lw, ep=None, Z=None, c=None, an=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 110, "font.size": 10})
    BLUE, ORANGE, GREEN, RED, INK = "#338ced", "#e76624", "#00a888", "#eb6263", "#222222"

    # k01: error map
    M = lw["_map"]
    fig, ax = plt.subplots(figsize=(7, 5.6))
    im = ax.imshow(-M, origin="lower", extent=[0.5, M.shape[1] + 0.5, 0.5, M.shape[0] + 0.5], cmap="viridis", aspect="auto")
    cb = fig.colorbar(im, ax=ax); cb.set_label("correct digits of pi/4")
    nn = np.arange(1, M.shape[0] + 1)
    for N in [20, 40, 60, 80]:
        ax.plot(N - nn, nn, color="white", lw=0.6, ls=":")
    ax.plot(nn, nn, color=ORANGE, lw=1.6, label="n = k (best split for fixed work n + k)")
    ax.set_xlabel("k = depth of Madhava's correction"); ax.set_ylabel("n = terms of 1 - 1/3 + 1/5 - ...")
    ax.set_xlim(0.5, M.shape[1] + 0.5); ax.set_ylim(0.5, M.shape[0] + 0.5)
    ax.legend(loc="lower right", fontsize=8); ax.set_title("Digits of pi/4 from n terms plus a k-level correction")
    fig.tight_layout(); fig.savefig(os.path.join(out, "k01_error_map.png")); plt.close(fig)

    # k02: digits per unit work
    tab = lw["digits_table"]
    N = [r["N"] for r in tab]
    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.plot(N, [r["leibniz"] for r in tab], "o-", color=RED, label="Leibniz series alone (N terms)")
    ax.plot(N, [r["madhava_f3"] for r in tab], "s-", color=BLUE, label="N-3 terms + Madhava's f3")
    ax.plot(N, [r["lagrange_cf"] for r in tab], "^-", color=GREEN, label="Lagrange continued fraction, N levels")
    ax.plot(N, [r["diagonal"] for r in tab], "D-", color=ORANGE, label="N/2 terms + N/2-level correction")
    xs = np.linspace(10, 200, 50)
    ax.plot(xs, -np.log10(np.pi) - (2 * xs + 1) * np.log10(math.sqrt(2) - 1), color=INK, lw=0.8, ls="--",
            label="law: pi (sqrt2-1)^(2N+1)")
    ax.set_xlabel("work N (series terms + correction levels)"); ax.set_ylabel("correct digits of pi/4")
    ax.legend(fontsize=8); ax.set_title("Same work, very different accuracy")
    fig.tight_layout(); fig.savefig(os.path.join(out, "k02_digits.png")); plt.close(fig)

    # k03: diagonal ratio convergence
    t1 = lw["T1_diag"]
    ns = sorted(t1)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.semilogx(ns, [t1[n]["n_one_minus_r"] for n in ns], "o-", color=ORANGE, label="n (1 - E(n,n) / [pi (sqrt2-1)^(4n+1)])")
    ax.axhline(1 / (8 * math.sqrt(2)), color=INK, ls="--", lw=0.8, label="1/(8 sqrt2) = 0.08839")
    ax.set_xlabel("n"); ax.legend(fontsize=8); ax.set_title("The diagonal law, checked to n = %d" % max(ns))
    fig.tight_layout(); fig.savefig(os.path.join(out, "k03_diagonal.png")); plt.close(fig)

    if ep is None:
        return
    # k04: Euler product normalised error
    x = ep["grid"].astype(float)
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.semilogx(x, Z, color=BLUE, lw=0.7, label="error / Madhava-style term c(x)")
    ax.axhline(1, color=ORANGE, lw=1.2, label="predicted mean 1")
    ax.axhline(0, color=RED, lw=0.8, ls="--", label="below 0: product undershoots pi/4")
    ax.set_xlim(1e3, x[-1]); ax.set_xlabel("x"); ax.set_ylabel("Z(x)")
    ax.set_title("Euler's prime product for pi/4: the error follows the correction term")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout(); fig.savefig(os.path.join(out, "k04_euler_product.png")); plt.close(fig)
    # k05: histogram
    sel = x >= 1e4
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.hist(Z[sel], bins=60, color=BLUE, alpha=0.8, density=True, label="Z(x), x in [1e4, %.0e]" % x[-1])
    g = np.linspace(-0.5, 2.5, 300)
    V = an["V_pred"]
    ax.plot(g, np.exp(-(g - 1) ** 2 / (2 * V)) / math.sqrt(2 * math.pi * V), color=ORANGE, label="normal, mean 1, variance V = %.4f" % V)
    ax.axvline(0, color=RED, ls="--", lw=0.8)
    ax.legend(fontsize=8); ax.set_xlabel("Z"); ax.set_title("Spread of the error, against the zero-sum prediction")
    fig.tight_layout(); fig.savefig(os.path.join(out, "k05_euler_hist.png")); plt.close(fig)


# ----------------------------------------------------------------------------- run
def run(out, quick=False, upto=None):
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    sym, fs = symbolic(6 if quick else 14)
    ts = transformed_series_check(fs, 4 if quick else 6)
    cat = catalogue_checks()
    lw = laws(quick)
    upto = int(upto or (10 ** 8 if quick else 10 ** 11))
    ep = euler_product(upto)
    an, Z, c = euler_analysis(ep)
    figures(out, lw, ep, Z, c, an)
    passed = {f"catalogue {k}": v for k, v in cat.items()}
    passed["T5 constant numerator 4(k!)^2 (k<=%d)" % max(sym["orders"])] = sym["all_constant_ok"]
    passed["Madhava f1-f3 = convergents"] = all(sym["madhava_match"])
    passed["Krishnachandran f4, f5 = convergents"] = all(sym["krishnachandran_f4_f5_match"])
    lid = lagrange_identity(40 if quick else 240)
    passed["Madhava diagonal = Lagrange convergents (exact, m <= %d)" % lid["mmax"]] = lid["ok"]
    passed["transformed series of orders 1-%d sum to pi/4" % len(ts)] = all(v < 1e-40 for v in ts.values())
    for t in ["T1", "T2", "T3", "T4", "T9"]:
        passed[t] = bool(lw[t + "_pass"])
    if not quick:
        for t in ["T6", "T7", "T8"]:
            passed[t] = an[t + "_pass"]
    lw_out = {k: v for k, v in lw.items() if not k.startswith("_")}
    data = dict(catalogue=CATALOGUE, symbolic=sym, lagrange_identity=lid, transformed_series_err=ts, catalogue_checks=cat, laws=lw_out,
                euler=an, passed=passed, n_passed=sum(passed.values()), n_checks=len(passed), quick=quick,
                upto=upto, seconds=round(time.time() - t0, 1))
    with open(os.path.join(out, "kerala.json"), "w") as fh:
        json.dump(data, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    with open(os.path.join(out, "results.md"), "w") as fh:
        fh.write(f"# Kerala checks: {data['n_passed']}/{data['n_checks']} pass\n\n")
        for k, ok in passed.items():
            fh.write(f"- [{'x' if ok else ' '}] {k}\n")
    return data

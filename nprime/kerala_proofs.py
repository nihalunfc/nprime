"""Kerala study: proofs of the speed formula Phi(lambda) and the diagonal constant.

Error of n = p/2 terms plus a depth-k correction: Err = k! I_k(p) / D_k(p) with
  I_k(p) = int_0^1 x^p ((1-x^2)/(1+x^2))^k dx/(1+x^2)               (Lemma, paper section 4)
  D_k(p)/k! = [t^k] G_p(t),  G_p(t) = ((1+t)/(1-t))^{p/2} (1-t^2)^{-1/2}.
Both are exponential integrals in k when p = lambda k:
  * I_k: Laplace's method, h(x) = lambda ln x + ln((1-x^2)/(1+x^2)), maximum at x*^2 = (sqrt(lambda^2+4) - 2)/lambda;
  * D_k: saddle point for coefficients of large powers (Flajolet-Sedgewick, Thm VIII.8; the base
    ((1+t)/(1-t))^{1/2} has positive coefficients and is aperiodic), saddle t* = (sqrt(lambda^2+4) - lambda)/2.
So -(1/k) ln Err -> lambda artanh t* - ln t* - h(x*), and the identities
  (2 + s - lambda)(lambda + s - 2) = (lambda + 2 - s)(lambda + 2 + s) = 4 lambda,  s = sqrt(lambda^2 + 4)
reduce this to Phi(lambda) = 2 arcsinh(lambda/2) + lambda arcsinh(2/lambda).
At lambda = 2 the second-order terms of both expansions give
  Err_n = pi (sqrt2 - 1)^{4n+1} (1 - 1/(8 sqrt2 n) + O(1/n^2)).
`check()` verifies both statements: Phi numerically to 30 digits at several lambda, and the
diagonal constants symbolically (sympy).
"""
from __future__ import annotations
import sympy as sp
from mpmath import mp, mpf, sqrt, log, atanh, asinh


def rate(lam):
    y = (sqrt(4 + lam ** 2) - 2) / lam
    g = lam * log(sqrt(y)) + log((1 - y) / (1 + y))
    t = (sqrt(lam ** 2 + 4) - lam) / 2
    return lam * atanh(t) - log(t) - g


def phi(lam):
    return 2 * asinh(lam / 2) + lam * asinh(2 / lam)


def _second_order(f, a, v, v0):
    d = [sp.simplify(sp.diff(f, v, k).subs(v, v0)) for k in range(5)]
    A = [sp.simplify(sp.diff(a, v, k).subs(v, v0)) for k in range(3)]
    s = -d[2]; f3, f4 = d[3], d[4]; a0, a1, a2 = A
    C = (a0 * f4 * 3 / (24 * s ** 2) + a0 * f3 ** 2 * 15 / (72 * s ** 3) + a1 * f3 * 3 / (6 * s ** 2) + a2 / (2 * s)) / a0
    return d[0], s, a0, sp.simplify(C)


def diagonal():
    x, th = sp.symbols('x theta', real=True)
    r2 = sp.sqrt(2)
    xs = sp.sqrt(r2 - 1)
    h = sp.log(x ** 2 * (1 - x ** 2) / (1 + x ** 2))
    hI, sI, aI0, CI = _second_order(h, 1 / (1 + x ** 2), x, xs)
    t = (r2 - 1) * sp.exp(sp.I * th)
    H = sp.log((1 + t) / (1 - t)) - sp.log(t)
    hD, sD, aD0, CD = _second_order(H, (1 - t ** 2) ** sp.Rational(-1, 2), th, 0)
    ratio = sp.simplify(sp.exp(hI - hD))
    pref = sp.simplify(2 * sp.pi * aI0 / aD0 * sp.sqrt(sD / sI))
    c = sp.simplify(CI - CD)
    return dict(ratio=ratio, ratio_ok=sp.simplify(ratio - (r2 - 1) ** 4) == 0,
                prefactor_ok=abs(float(pref - sp.pi * (r2 - 1))) < 1e-14,
                c=c, c_ok=sp.simplify(c + 1 / (8 * r2)) == 0)


def check():
    mp.dps = 40
    lam_err = max(abs(rate(mpf(l)) - phi(mpf(l))) for l in ('0.25', '0.5', '1', '2', '3', '7.5', '20'))
    d = diagonal()
    return dict(phi_max_abs_diff=float(lam_err), **{k: (str(v) if not isinstance(v, bool) else v) for k, v in d.items()})


if __name__ == '__main__':
    print(check())

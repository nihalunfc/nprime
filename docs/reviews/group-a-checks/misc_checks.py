"""Independent re-computations used in the group-A verification (7 Dec 2026).
Run from this directory: python3 misc_checks.py  (needs numpy, scipy, sympy, mpmath)."""
import itertools, numpy as np, mpmath as mp, sympy as sp
from math import log
mp.mp.dps = 40
# Gap-entropy paper: D = sum_p t_p (nats), Taylor series of t_p
t = lambda p: 1/(p-1)*mp.log(p/(p-1)) + (p-2)/(p-1)*mp.log(p*(p-2)/(p-1)**2)
D = mp.fsum(t(mp.mpf(p)) for p in sp.primerange(3, 200000)) + mp.fsum(mp.mpf(1)/(2*p**3) + mp.mpf(4)/(3*p**4) for p in sp.primerange(200000, 2000000))
print("D nats", D, "bits", D/mp.log(2))
u = sp.symbols('u'); q = 1/u
print("t_p series", sp.series(1/(q-1)*sp.log(q/(q-1)) + (q-2)/(q-1)*sp.log(q*(q-2)/(q-1)**2), u, 0, 8))
# Gap-entropy: even-gap deficit of the window [1e7, 2e7) (table: 0.0841 bits, mean 16.50)
N = 2*10**7; s = np.ones(N+1, bool); s[:2] = 0
for i in range(2, int(N**.5)+1):
    if s[i]: s[i*i::i] = 0
p = np.nonzero(s[10**7:])[0] + 10**7; g = np.diff(p)
v, c = np.unique(g, return_counts=True); P = c/c.sum(); mu = (P*v).sum(); m = mu/2
print("window 1e7: gaps", len(g), "mean", mu, "deficit bits", (m*log(m)-(m-1)*log(m-1) + (P*np.log(P)).sum())/log(2))
# Entropic-time paper: h and sigma_tau^2 for L^3 lattice cavities (paper: L=6 -> 1.623242, 0.171247)
for L in (3, 6, 12):
    idx = {q: i for i, q in enumerate(itertools.product(range(L), repeat=3))}; n = len(idx)
    T = np.zeros((n, n))
    for q, i in idx.items():
        nb = [idx[q[:a]+(q[a]+e,)+q[a+1:]] for a in range(3) for e in (-1, 1) if 0 <= q[a]+e < L]
        T[i, nb] = 1/len(nb)
    d = (T > 0).sum(1); pi = d/d.sum(); f = np.log(d); h = pi@f; gg = f-h
    Z = np.linalg.inv(np.eye(n)-T+np.outer(np.ones(n), pi))
    s2 = pi@(gg*((2*Z-np.eye(n))@gg)); print("L", L, "h", h, "sigma^2", s2, "sigma/h", s2**.5/h)
# Pillai: lattice-point integrals I_{p,q}
def I(a, b):
    f = lambda x: (x**b+1)**(mp.mpf(1)/a) - ((x**b-1)**(mp.mpf(1)/a) if x > 1 else 0)
    return mp.quad(f, [0, 1, 2, 10, 100, mp.inf])
print("I23,I25,I35,I27", [mp.nstr(I(*pq), 7) for pq in [(2, 3), (2, 5), (3, 5), (2, 7)]])
# Ramanujan paper: suppressed constant, theta(100)/pi for L(Delta,s), Kerala V
g0 = mp.euler
print("Ramanujan C", mp.e**g0*(2*mp.sqrt(2)-4-g0+mp.log(4*mp.pi)), "theta(100)/pi", (mp.im(mp.loggamma(6+100j))-100*mp.log(2*mp.pi))/mp.pi)
Lp = mp.diff(lambda z: mp.dirichlet(z, [0, 1, 0, -1]), 1)
print("Kerala V", mp.log(4/mp.pi) - g0 + 2*Lp/(mp.pi/4))

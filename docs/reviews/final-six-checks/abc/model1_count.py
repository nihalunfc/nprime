"""Independent re-implementation of Model 1 (independent primes) of the abc paper.
D = sum_p (V_p - 1)^+ ln p, P(V_p >= j) = 3 p^{1-j}/(p+1) (j >= 1); primes > P via v=2 Poisson part.
Expected hits with c <= X: sum_{a<=A0} phi(a)/a int_a^{X-a} S(ln a + ln b) db + 6/pi^2 int int_{A0<a<b, a+b<=X} S(ln ab).
Usage: python model1_count.py"""
import math, numpy as np
from sympy import primerange, totient

h, T, P = 0.01, 70.0, 10**5
N = int(T / h) + 1
f = np.zeros(N); f[0] = 1.0
lost = 0.0                                 # probability mass pushed beyond T
for p in primerange(2, P):
    lp = math.log(p)
    g = f * (1 - 3 / (p * (p + 1)))        # P(V_p <= 1)
    j = 2
    while True:
        pr = 3 * p ** (1 - j) / (p + 1) - 3 * p ** (-j) / (p + 1)   # P(V_p = j)
        if pr < 1e-40:
            break
        s = int(round((j - 1) * lp / h))
        if s < N:
            g[s:] += pr * f[:N - s]
            lost += pr * f[N - s:].sum()
        else:
            lost += pr
        j += 1
    f = g
# primes > P contribute (essentially only) V_p = 2: shift ln p with rate 3/p^2 per prime, density 1/ln p
u = np.arange(N) * h
dens = np.where(u > math.log(P), 3 * np.exp(-u) / np.maximum(u, 1e-9) * h, 0.0)
f = (1 - dens.sum()) * f + np.convolve(f, dens)[:N]
S = np.cumsum(f[::-1])[::-1] + lost        # S[i] = P(D >= i h)

def Sof(t):
    i = np.clip(np.ceil(t / h).astype(np.int64), 0, N - 1)
    return np.where(t >= T, lost, S[i])

def count(X, A0=1000, n=2000):
    tot = 0.0
    for a in range(1, min(A0, X // 2) + 1):
        if a >= X - a:
            break
        w = np.linspace(math.log(a), math.log(X - a), n)
        tot += float(totient(a)) / a * np.trapezoid(Sof(math.log(a) + w) * np.exp(w), w)
    if X / 2 > A0:
        uu = np.linspace(math.log(A0), math.log(X / 2), 800)
        inner = []
        for u_ in uu:
            w = np.linspace(u_, math.log(X - math.exp(u_)), n)
            inner.append(np.trapezoid(Sof(u_ + w) * np.exp(w), w))
        tot += 6 / math.pi**2 * np.trapezoid(np.array(inner) * np.exp(uu), uu)
    return tot

ref = {4: 120, 6: 1268, 9: 22316, 12: 252856}
for e in (4, 6, 9, 12):
    m = count(10**e)
    print(f"X=10^{e}: Model 1 = {m:.1f}, reference {ref[e]}, ratio {m/ref[e]:.2f}")

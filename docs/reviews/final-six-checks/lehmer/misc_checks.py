"""Size bounds on n, the no-cyclicity count, greedy cyclic sequences (Pinch's 153,903), Lemma identities."""
import math
import numpy as np
import sympy as sp
from mpmath import mp, mpf, log10 as mlog10, log as mlog
from sieve_util import primes_upto, small_primes

mp.dps = 40
P = primes_upto(2 * 10 ** 7)
# log10 n for k>=3 (3 does not divide n): n >= product of the K smallest primes >= 5
for K, paper in ((5370, 22723), (951980, 6378106), (1991, None)):
    ps = P[P >= 5][:K]
    v = math.fsum(np.log10(ps.astype(float)))
    print(f"K={K}: log10(prod of K smallest primes >=5) = {v:.3f}  floor {math.floor(v)} (paper {paper})")
# 3 | n: log n >= log 3 + theta(p_{K-1}),  p_m >= m(ln m + ln ln m - 1) (Dusart 1999), theta(x) >= x(1 - 0.2/ln^2 x), x >= 3,594,641 (Dusart)
K = 4763097946; m = mpf(K - 1)
p = m * (mlog(m) + mlog(mlog(m)) - 1)
th = p * (1 - mpf('0.2') / mlog(p) ** 2)
print(f"3|n: K={K}: p_(K-1) >= {float(p):.6e}, log10 n >= {float(mlog10(3) + th / mlog(10)):.3f} (paper floor 50,433,243,899)")
# no cyclicity: first primes from 5 with prod p/(p-1) > 3
x = mpf(1); c = 0
for q in P[P >= 5]:
    x *= mpf(int(q)) / (int(q) - 1); c += 1
    if x > 3: break
print(f"no cyclicity: {c} primes from 5 to {q} give prod > 3 (paper: about 35)")
# greedy cyclic sequences
def greedy(start, target):
    lim = P[-1]
    spf = np.zeros(lim + 1, np.int64)
    for q in small_primes(int(lim ** .5) + 1)[::-1]:
        spf[q * q::q] = q
    seq = set(); x = mpf(1); n = 0
    mp.dps = 30
    for q in P[P >= start]:
        q = int(q); t = q - 1; ok = True
        while t > 1:
            f = int(spf[t]) or t
            if f in seq: ok = False; break
            while t % f == 0: t //= f
        if not ok: continue
        seq.add(q); n += 1; x *= mpf(q) / (q - 1)
        if x > target: return n, q
greedy3 = greedy(3, 3); greedy5 = greedy(5, 3)
print(f"greedy from 3, prod > 3: {greedy3[0]} terms ending at {greedy3[1]} (Pinch: 153,903 ending 10,853,963)")
print(f"greedy from 5, prod > 3: {greedy5[0]} terms ending at {greedy5[1]} (paper: 100,470 ending 5,160,959)")
# Lemma 'close' identities
m_, k, f, q, P_ = sp.symbols('m k f q P')
A = k * f; B = A - m_
print("two-prime identity zero:", sp.expand((B*q - A)*(B*P_ - A) - (A*m_ - B) + B*(m_*q*P_ - 1 - A*(q - 1)*(P_ - 1))) == 0)
p_ = sp.symbols('p')
print("one-prime closure:", sp.simplify(sp.solve(sp.Eq(m_*p_ - 1, k*f*(p_ - 1)), p_)[0] - (k*f - 1)/(k*f - m_)) == 0)

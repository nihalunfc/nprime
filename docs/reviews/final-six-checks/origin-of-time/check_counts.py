"""Independent check of the time-count numbers of Sec. 'Local and global time' (origin-of-time v2.0).

Builds the joint law of (t, record) explicitly and computes N_T = exp I(t; record) from it, with no
use of the nprime package. Record clock: t uniform on 0..N; at each tick k <= t a register is written
with probability p; the observer sees which registers are written. The last written index L is a
sufficient statistic (checked here by brute force on a small case), so I(t; registers) = I(t; L).
"""
import itertools
import math

import numpy as np


def nt_record(N, p):
    q = 1.0 - p
    t = np.arange(N + 1)
    # joint P(t, L): L = -1 (nothing written) or 0..t
    J = np.zeros((N + 1, N + 2))
    for tt in range(N + 1):
        J[tt, 0] = q ** (tt + 1)
        ls = np.arange(tt + 1)
        J[tt, 1 + ls] = p * q ** (tt - ls)
    J /= (N + 1)
    pt = J.sum(1, keepdims=True)
    pl = J.sum(0, keepdims=True)
    m = J > 0
    return math.exp(float((J[m] * np.log(J[m] / (pt @ pl)[m])).sum()))


def nt_bruteforce(N, p, M):
    """Full register patterns of M clocks, N small: I(t; all registers)."""
    q = 1 - p
    P = {}
    for tt in range(N + 1):
        for pat in itertools.product([0, 1], repeat=M * (tt + 1)):
            pr = 1.0
            for b in pat:
                pr *= p if b else q
            key = (tt, pat + (0,) * (M * (N - tt)))   # registers beyond t are blank
            # reorder to clock-major is irrelevant for MI
            P[key] = P.get(key, 0) + pr / (N + 1)
    pt, px = {}, {}
    for (tt, x), v in P.items():
        pt[tt] = pt.get(tt, 0) + v
        px[x] = px.get(x, 0) + v
    I = sum(v * math.log(v / (pt[tt] * px[x])) for (tt, x), v in P.items() if v > 0)
    return math.exp(I)


if __name__ == "__main__":
    N, p = 1000, 0.05
    loc = nt_record(N, p)
    print(f"one clock N=1000 p=0.05: N_T = {loc:.4f}   (paper 19.50)")
    for M in (8, 64):
        g = nt_record(N, 1 - (1 - p) ** M)
        print(f"M={M}: global N_T = {g:.2f}, product = {loc**M:.3g}   (paper M=8: 150.6, 2.09e10; M=64: 848, 3.7e82)")
    # sufficiency of the union / last index: brute force with M=2 clocks, N=4
    for M in (1, 2):
        bf = nt_bruteforce(4, 0.3, M)
        ex = nt_record(4, 1 - 0.7 ** M)
        print(f"brute force M={M}, N=4, p=0.3: {bf:.10f} vs union formula {ex:.10f}")
    # sub-multiplicativity spot check: product >= global for all M
    print("submultiplicative (rel. tol 1e-12):", all(nt_record(200, 1 - 0.95 ** M) <= nt_record(200, 0.05) ** M * (1 + 1e-12) for M in range(1, 20)))
    # MC check value of the paper: N=60, M=4
    print(f"N=60, M=4 exact: {nt_record(60, 1 - 0.95**4):.3f}   (paper exact 5.235)")
    # XOR example: t uniform on 0..N, A fair, B = A xor parity(t)
    for N in (1, 9, 10):
        pts = {}
        for tt in range(N + 1):
            for a in (0, 1):
                b = a ^ (tt & 1)
                pts[(tt, a, b)] = 0.5 / (N + 1)
        def mi(f):
            pj, pa, pb = {}, {}, {}
            for (tt, a, b), v in pts.items():
                x = f(a, b)
                pj[(tt, x)] = pj.get((tt, x), 0) + v
                pa[tt] = pa.get(tt, 0) + v
                pb[x] = pb.get(x, 0) + v
            return math.exp(sum(v * math.log(v / (pa[tt] * pb[x])) for (tt, x), v in pj.items()))
        print(f"XOR N+1={N+1}: N_T^A={mi(lambda a,b:a):.4f} N_T^B={mi(lambda a,b:b):.4f} N_T^AB={mi(lambda a,b:(a,b)):.4f}")
    # Bell phase: average state over phi uniform; Holevo chi; accessible info of best simple measurement
    rho = np.diag([0.5, 0, 0, 0.5])
    ev = np.linalg.eigvalsh(rho)
    ev = ev[ev > 1e-15]
    chi = -(ev * np.log(ev)).sum()
    print(f"Bell phase: chi = {chi:.4f} (ln 2 = {math.log(2):.4f}), e^chi = {math.exp(chi):.3f}")
    # reduced state of one qubit is diag(1/2,1/2) for every phi
    # mutual information of phi (uniform, 4 values or continuous) with a measurement in the |00>+-|11> basis
    for K in (2, 4, 400):
        phis = 2 * math.pi * np.arange(K) / K
        pplus = 0.5 * (1 + np.cos(phis))
        H = lambda x: -sum(v * math.log(v) for v in x if v > 0)
        I = H([pplus.mean(), 1 - pplus.mean()]) - np.mean([H([a, 1 - a]) for a in pplus])
        print(f"  phases uniform on {K} values, Bell-basis measurement: I = {I:.4f} nats, e^I = {math.exp(I):.3f} (bounded by e^chi = 2)")
    g, c = 9.80665, 299792458.0
    print(f"g/c^2 per metre = {g/c**2:.4e}  (paper 1.091e-16)")
    print(f"S_obs/S_CEH = {3.1e104/2.6e122:.3g}  (paper 1.2e-18)")

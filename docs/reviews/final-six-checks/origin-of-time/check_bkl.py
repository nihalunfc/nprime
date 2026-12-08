"""Independent check of the Mixmaster / BKL claims (origin-of-time v2.0, Sec. 'What still works at a singularity').

(1) Vacuum Bianchi IX in Wainwright-Ellis Hubble-normalised variables, own implementation:
    S+' = -(2-q)S+ - (1/2)[(N2-N3)^2 - N1(2N1-N2-N3)],  S-' = -(2-q)S- - (sqrt3/2)(N3-N2)(N1-N2-N3),
    N1' = (q-4S+)N1, N2' = (q+2S+ +2sqrt3 S-)N2, N3' = (q+2S+ -2sqrt3 S-)N3, q = 2(S+^2+S-^2),
    constraint S+^2+S-^2 + (1/4)(N1^2+N2^2+N3^2-2(N1N2+N2N3+N3N1)) = 1 (its preservation, C' = 2qC,
    was verified symbolically with sympy). Integrated toward the singularity (time reversed) in
    log N variables; the Kasner parameter u is read at each epoch and compared with the BKL map.
(2) Era lengths = continued-fraction digits of random 4000-bit rationals, exact integer arithmetic,
    against Gauss-Kuzmin; Lyapunov exponent from Levy's constant, 2 ln q_n / n -> pi^2/(6 ln 2).
"""
import math
import random
import sys

import numpy as np
from scipy.integrate import solve_ivp

S3 = math.sqrt(3)


def rhs(t, y):
    Sp, Sm, l1, l2, l3 = y
    N1, N2, N3 = math.exp(l1), math.exp(l2), math.exp(l3)
    q = 2 * (Sp * Sp + Sm * Sm)
    dSp = -(2 - q) * Sp - 0.5 * ((N2 - N3) ** 2 - N1 * (2 * N1 - N2 - N3))
    dSm = -(2 - q) * Sm - S3 / 2 * (N3 - N2) * (N1 - N2 - N3)
    d = [dSp, dSm, q - 4 * Sp, q + 2 * Sp + 2 * S3 * Sm, q + 2 * Sp - 2 * S3 * Sm]
    return [-x for x in d]          # toward the singularity


def u_from(Sp, Sm):
    p = sorted([(1 - 2 * Sp) / 3, (1 + Sp + S3 * Sm) / 3, (1 + Sp - S3 * Sm) / 3])
    return p[2] / p[1]


def bkl(u):
    return u - 1 if u >= 2 else 1 / (u - 1)


def run(u0, s_end, n0=1e-6):
    D = 1 + u0 + u0 * u0
    p = [-u0 / D, (1 + u0) / D, u0 * (1 + u0) / D]      # p1 < p2 < p3
    # put the negative exponent on axis 1: p1 = (1-2S+)/3
    Sp = (1 - 3 * p[0]) / 2
    Sm = (p[1] - p[2]) * 3 / (2 * S3)
    y0 = [Sp * (1 - 1e-9), Sm * (1 - 1e-9)] + [math.log(n0)] * 3
    sol = solve_ivp(rhs, (0, s_end), y0, method="DOP853", rtol=1e-12, atol=1e-14, max_step=20)
    Sp_, Sm_ = sol.y[0], sol.y[1]
    N = np.exp(sol.y[2:])
    cons = Sp_ ** 2 + Sm_ ** 2 + 0.25 * (N[0] ** 2 + N[1] ** 2 + N[2] ** 2 - 2 * (N[0] * N[1] + N[1] * N[2] + N[2] * N[0])) - 1
    on = Sp_ ** 2 + Sm_ ** 2 > 1 - 1e-6
    us, starts = [], []
    i = 0
    while i < len(on):
        if on[i]:
            j = i
            while j < len(on) and on[j]:
                j += 1
            k = (i + j) // 2
            us.append(u_from(Sp_[k], Sm_[k]))
            starts.append(sol.t[i])
            i = j
        else:
            i += 1
    return us, starts, float(np.abs(cons).max())


def ode_part(nruns, s_end):
    rng = np.random.default_rng(99)
    errs, cmax, lns, idx = [], 0.0, [], []
    for _ in range(nruns):
        u0 = 1.05 + 6 * rng.random()
        us, st, c = run(u0, s_end)
        cmax = max(cmax, c)
        for a, b in zip(us[:-1], us[1:]):
            if a > 1.0005:
                errs.append(abs(b - bkl(a)) / b)
        for n, s in enumerate(st):
            if s > 1:
                lns.append(math.log(s))
                idx.append(n)
    slope = np.polyfit(idx, lns, 1)[0]
    print(f"ODE: {nruns} runs to s = {s_end:g}: {len(errs)} transitions, max rel. error vs BKL map {max(errs):.2e}, "
          f"median {np.median(errs):.1e}; constraint max {cmax:.1e}   (paper: 137 transitions, 1.1e-9, median 1.8e-12, 2e-9)")
    print(f"epoch-onset growth ln s_n ~ {slope:.3f} n (paper 0.62); epochs to s = 140: {math.log(140) / slope:.1f} (paper ~8)")


def cf_part(nnum=300, bits=4000, use=1500):
    random.seed(5)
    counts = {}
    tot = 0
    lyap = []
    for _ in range(nnum):
        den = random.getrandbits(bits) | (1 << (bits - 1))
        num = random.randrange(1, den)
        a, b = den, num            # x = num/den in (0,1); digits of den/num ...
        qm, q0 = 0, 1               # convergent denominators
        n = 0
        while b and n < use:
            k, r = divmod(a, b)
            counts[k] = counts.get(k, 0) + 1
            tot += 1
            qm, q0 = q0, k * q0 + qm
            a, b = b, r
            n += 1
        lyap.append(2 * math.log(q0) / n)
    dev = max(abs(counts.get(k, 0) / tot + math.log2(1 - 1 / (k + 1) ** 2)) for k in range(1, 13))
    print(f"continued fractions: {tot} digits, max |freq - Gauss-Kuzmin| (k <= 12) = {dev:.1e} (paper 8e-4 with 2e6 eras); "
          f"Lyapunov 2 ln q_n / n = {np.mean(lyap):.4f} vs pi^2/(6 ln 2) = {math.pi**2 / (6 * math.log(2)):.4f}")


if __name__ == "__main__":
    nruns = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    s_end = float(sys.argv[2]) if len(sys.argv) > 2 else 1e5
    cf_part()
    ode_part(nruns, s_end)

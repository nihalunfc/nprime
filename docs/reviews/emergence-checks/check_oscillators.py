"""Independent check (review 2026-12-08) of Proposition (inter-cluster locking threshold), Table 3
and the OA growth-rate test in "When is something emergent?" v2.0. Does not import nprime.

Own Ott-Antonsen integrator (RK4) for C clusters, own dispersion-relation solver.
"""
import math
import numpy as np
from scipy.optimize import brentq

D1, D2 = 1.0, 0.1


def r2(K1):
    return 1 - 2 * D1 / K1


def disp(s, K1, K2):
    q = r2(K1)
    return K2 / 4 * ((1 + q) / (s + D2) + (1 - q) / (K1 * q + s + D2)) - 1


def threshold(K1):
    return brentq(lambda K2: disp(0.0, K1, K2), 1e-6, 50)


def rate(K1, K2):
    return brentq(lambda s: disp(s, K1, K2), -D2 + 1e-9, 50)


def phase_only_rate(K1, K2):
    return K2 * (1 + r2(K1)) / 4 - D2


print("== Table 3 thresholds ==")
print(" K1     r    rigid  phase-only  Eq.(osc)")
for K1 in (2.2, 2.5, 3.0, 4.0, 8.0):
    q = r2(K1)
    print(" %.1f  %.3f  %.3f   %.3f     %.3f" % (K1, math.sqrt(q), 2 * D2 / q, 4 * D2 / (1 + q), threshold(K1)))
print(" r->0+ limit (K1=2.0001): %.4f (2*D2 = %.4f)" % (threshold(2.0001), 2 * D2))


def simulate(K1, K2, C=8000, T=500.0, dt=0.01, seed=1):
    rng = np.random.default_rng(seed)
    nc = C // 4
    u = (np.arange(nc) + 0.5) / nc
    om = D2 * np.tan(np.pi * (u - 0.5))
    om = np.repeat(om, 4)
    ph = np.tile(np.array([0, 0.5, 1, 1.5]) * np.pi, nc)
    r = math.sqrt(r2(K1))
    z = r * np.exp(1j * ph) * (1 + 1e-12 * (rng.standard_normal(C) + 1j * rng.standard_normal(C)))

    def f(z):
        Z = z.mean()
        F = K1 * z + K2 * Z
        return (1j * om - D1) * z + 0.5 * (F - np.conj(F) * z * z)

    ts, lZ = [], []
    steps = int(T / dt)
    for i in range(steps):
        k1 = f(z)
        k2 = f(z + 0.5 * dt * k1)
        k3 = f(z + 0.5 * dt * k2)
        k4 = f(z + dt * k3)
        z = z + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if i % 50 == 0:
            ts.append((i + 1) * dt)
            lZ.append(math.log(abs(z.mean())))
    ts, lZ = np.array(ts), np.array(lZ)
    ok = (lZ < math.log(1e-4)) & (ts > 150)
    sl = np.polyfit(ts[ok], lZ[ok], 1)[0] if ok.sum() > 10 else float("nan")
    return sl


print("== OA simulation growth rates (8000 clusters, RK4, dt=0.01) vs dispersion relation ==")


def job(a):
    K1, f = a
    Ks = threshold(K1)
    K2 = f * Ks
    return K1, f, simulate(K1, K2), rate(K1, K2), phase_only_rate(K1, K2)


if __name__ == "__main__":
    from multiprocessing import Pool
    with Pool(3) as pool:
        for K1, f, s_sim, s_th, s_ph in pool.map(job, [(K1, f) for K1 in (2.2, 3.0, 8.0) for f in (1.1, 1.3, 1.6)]):
            print("  K1=%.1f K2=%.2f*K2*  sim %.5f  Eq %.5f  rel %.1e  phase-only %.5f" % (K1, f, s_sim, s_th, abs(s_sim / s_th - 1), s_ph))

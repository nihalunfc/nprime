"""Emergence study, swarms: the Vicsek model on the twin test.

N self-propelled particles in a periodic square of side L = sqrt(N/rho), speed v0, interaction
radius 1. Each step every heading becomes the mean heading of its neighbours plus uniform noise
eta * pi * U(-1, 1). Order: phi = |<exp(i theta)>| (time average after burn-in).

Twin test (as in emergence.py): for a distance eps from the tipping point, compare a group at
eta = eta_c (1 - eps) (ordered side) with its twin at eta_c (1 + eps); N* is the size where the
ordered one has 4 times the order of its twin. The rule N* ~ C eps^-(2 beta + gamma) is tested
against the mean-field value 2 (beta = 1/2, gamma = 1) and against the alternative that the
Vicsek transition is discontinuous at large sizes (Gregoire and Chate 2004), in which case N*
stops growing as eps -> 0.
"""
from __future__ import annotations
import json, math, time, sys
import numpy as np
from numba import njit, prange


@njit(cache=True)
def _run(N, L, v0, eta, steps, burn, seed):
    np.random.seed(seed)
    x = np.random.random(N) * L
    y = np.random.random(N) * L
    th = (np.random.random(N) * 2 - 1) * np.pi
    nc = max(1, int(L))
    cs = L / nc
    head = np.empty(nc * nc, np.int64)
    nxt = np.empty(N, np.int64)
    sx = np.empty(N); sy = np.empty(N)
    acc = 0.0; acc2 = 0.0; acc4 = 0.0; cnt = 0
    for t in range(steps):
        head[:] = -1
        for i in range(N):
            cx = int(x[i] / cs) % nc; cy = int(y[i] / cs) % nc
            c = cx * nc + cy
            nxt[i] = head[c]; head[c] = i
        for i in range(N):
            sx[i] = 0.0; sy[i] = 0.0
            cx = int(x[i] / cs) % nc; cy = int(y[i] / cs) % nc
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    c = ((cx + dx) % nc) * nc + (cy + dy) % nc
                    j = head[c]
                    while j >= 0:
                        ddx = x[j] - x[i]; ddy = y[j] - y[i]
                        if ddx > L / 2: ddx -= L
                        elif ddx < -L / 2: ddx += L
                        if ddy > L / 2: ddy -= L
                        elif ddy < -L / 2: ddy += L
                        if ddx * ddx + ddy * ddy <= 1.0:
                            sx[i] += math.cos(th[j]); sy[i] += math.sin(th[j])
                        j = nxt[j]
        for i in range(N):
            th[i] = math.atan2(sy[i], sx[i]) + eta * np.pi * (2 * np.random.random() - 1)
            x[i] = (x[i] + v0 * math.cos(th[i])) % L
            y[i] = (y[i] + v0 * math.sin(th[i])) % L
        if t >= burn:
            mx = 0.0; my = 0.0
            for i in range(N):
                mx += math.cos(th[i]); my += math.sin(th[i])
            p = math.sqrt(mx * mx + my * my) / N
            acc += p; acc2 += p * p; acc4 += p ** 4; cnt += 1
    return acc / cnt, acc2 / cnt, acc4 / cnt


@njit(parallel=True, cache=True)
def _batch(Ns, etas, seeds, rho, v0, steps, burn):
    out = np.zeros((Ns.shape[0], 3))
    for k in prange(Ns.shape[0]):
        L = math.sqrt(Ns[k] / rho)
        a, b, c = _run(Ns[k], L, v0, etas[k], steps, burn, seeds[k])
        out[k, 0] = a; out[k, 1] = b; out[k, 2] = c
    return out


def sweep(Ns, etas, seeds=4, rho=2.0, v0=0.5, steps=3000, burn=1000):
    jobs = [(N, e, s) for N in Ns for e in etas for s in range(seeds)]
    A = np.array([j[0] for j in jobs], np.int64); E = np.array([j[1] for j in jobs]); S = np.array([1000 + 7 * j[2] + 13 * i for i, j in enumerate(jobs)], np.int64)
    out = _batch(A, E, S, rho, v0, steps, burn)
    res = {}
    for (N, e, s), (m1, m2, m4) in zip(jobs, out):
        r = res.setdefault((N, round(float(e), 6)), [0, 0, 0, 0])
        r[0] += m1; r[1] += m2; r[2] += m4; r[3] += 1
    return {k: dict(phi=v[0] / v[3], U=1 - (v[2] / v[3]) / (3 * (v[1] / v[3]) ** 2)) for k, v in res.items()}


def run(quick=False):
    t0 = time.time()
    # 1. locate eta_c from Binder cumulant crossings
    etas = np.round(np.linspace(0.30, 0.80, 26), 4)
    Nb = (256, 1024) if quick else (256, 1024, 4096)
    B = sweep(Nb, etas, seeds=2 if quick else 4, steps=1500 if quick else 4000, burn=500 if quick else 1500)
    # 2. twin test
    return dict(binder=[dict(N=k[0], eta=k[1], **v) for k, v in sorted(B.items())], seconds=round(time.time() - t0, 1))


def twin(eta_c, eps_list, Ns, seeds=4, steps=4000, burn=1500):
    etas = sorted({round(eta_c * (1 - e), 6) for e in eps_list} | {round(eta_c * (1 + e), 6) for e in eps_list})
    R = sweep(Ns, etas, seeds=seeds, steps=steps, burn=burn)
    rows = []
    for e in eps_list:
        for N in Ns:
            up = R[(N, round(eta_c * (1 - e), 6))]['phi']; dn = R[(N, round(eta_c * (1 + e), 6))]['phi']
            rows.append(dict(eps=e, N=N, phi_ordered=up, phi_twin=dn, ratio=up / dn))
    return rows


if __name__ == '__main__':
    r = run(quick='quick' in sys.argv)
    json.dump(r, open('/tmp/vicsek_binder.json', 'w'))
    for x in r['binder']:
        print(x['N'], x['eta'], round(x['phi'], 3), round(x['U'], 3))

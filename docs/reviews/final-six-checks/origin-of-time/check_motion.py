"""Independent check of Secs. 'Motion supplies order and duration' and 'Janus point' (origin-of-time v2.0).

Own implementations (no nprime import): (1) seriation of shuffled snapshots of a relaxing Brownian gas
by a nearest-neighbour walk, Kendall tau against the truth, and entropy-only ranking; (2) a
zero-energy, zero-momentum, zero-angular-momentum 8-body system integrated both ways from random
initial data, Jacobi time dt = sqrt(sum m dq^2 / (2(E - V))) rebuilt from positions only, the
Lagrange-Jacobi identity, and complexity growth on both sides of the minimum of I for an ensemble.
Different random seeds from the study, so agreement is statistical, not digit-for-digit.
"""
import math
import sys

import numpy as np
from scipy.integrate import solve_ivp
from scipy.stats import kendalltau

rng = np.random.default_rng(424242)


def nn_walk(X):
    G = X @ X.T
    d2 = np.diag(G)[:, None] + np.diag(G)[None, :] - 2 * G
    D = np.sqrt(np.clip(d2, 0, None))
    start = int(np.argmax(D[int(np.argmax(D[0]))]))  # an extreme point (farthest from farthest)
    start = int(np.argmax(D[0]))
    order, used = [start], np.zeros(len(X), bool)
    used[start] = True
    for _ in range(len(X) - 1):
        d = np.where(used, np.inf, D[order[-1]])
        nxt = int(np.argmin(d))
        order.append(nxt)
        used[nxt] = True
    steps = D[order[:-1], order[1:]]
    return np.array(order), D[order[-1], order[0]] / np.median(steps)


def gas():
    K, n = 300, 1000
    x = 0.05 * rng.random((K, 2))
    snaps, S = [], []
    for _ in range(n):
        x = x + 0.04 * rng.standard_normal(x.shape)
        x = np.abs(x)
        x = 1 - np.abs(1 - x)
        snaps.append(x.ravel().copy())
        h = np.histogram2d(x[:, 0], x[:, 1], bins=8, range=[[0, 1], [0, 1]])[0].ravel() / K
        h = h[h > 0]
        S.append(-(h * np.log(h)).sum())
    X = np.array(snaps)
    perm = rng.permutation(n)
    o, clos = nn_walk(X[perm])
    rec = perm[o]
    tau = abs(kendalltau(np.arange(n), rec)[0])
    S = np.array(S)
    tau_S = kendalltau(np.arange(n), S)[0]
    late = n // 2
    tau_late = kendalltau(np.arange(late, n), S[late:])[0]
    print(f"gas: seriation |tau| = {tau:.4f} (paper 1.000), closure {clos:.1f} (paper 14); "
          f"entropy-only tau = {tau_S:.2f} (paper 0.33), second half tau = {tau_late:.3f} (paper -0.027)")


def periodic():
    M, n = 12, 600
    w = rng.integers(1, 6, M)
    ph = rng.random(M) * 2 * np.pi
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    Y = np.hstack([np.cos(np.outer(t, w) + ph), np.sin(np.outer(t, w) + ph)])
    perm = rng.permutation(n)
    o, clos = nn_walk(Y[perm])
    rec = perm[o]
    best = max(abs(kendalltau(np.arange(n), np.roll(rec, s))[0]) for s in range(n))
    print(f"periodic: closure ratio {clos:.3f} (paper 1.00), best cyclic |tau| {best:.3f} (paper 0.980), "
          f"line |tau| {abs(kendalltau(np.arange(n), rec)[0]):.3f} (paper 0.04)")


EPS2 = 1e-6


def accel(q, m):
    d = q[None, :, :] - q[:, None, :]
    r2 = (d ** 2).sum(-1) + EPS2
    np.fill_diagonal(r2, np.inf)
    return (m[None, :, None] * d * r2[..., None] ** -1.5).sum(1)


def pot(q, m):
    i, j = np.triu_indices(len(m), 1)
    r = np.sqrt(((q[i] - q[j]) ** 2).sum(-1) + EPS2)
    return -(m[i] * m[j] / r).sum()


def virial_term(q, m):
    """sum_i q_i . F_i for the softened force (equals V when EPS2 = 0)."""
    i, j = np.triu_indices(len(m), 1)
    d2 = ((q[i] - q[j]) ** 2).sum(-1)
    return -(m[i] * m[j] * d2 / (d2 + EPS2) ** 1.5).sum()


def complexity(q, m):
    i, j = np.triu_indices(len(m), 1)
    r = np.sqrt(((q[i] - q[j]) ** 2).sum(-1))
    mm = m[i] * m[j]
    M = m.sum()
    return math.sqrt((mm * r ** 2).sum()) / M / (M ** 2 / (mm / r).sum())


def system(seed, n=8, T=12.0, npts=3000):
    g = np.random.default_rng(seed)
    m = g.uniform(0.5, 1.5, n)
    q = g.standard_normal((n, 3))
    v = 0.3 * g.standard_normal((n, 3))
    q -= m @ q / m.sum()
    v -= m @ v / m.sum()
    L = (m[:, None] * np.cross(q, v)).sum(0)
    In = sum(mi * ((qi @ qi) * np.eye(3) - np.outer(qi, qi)) for mi, qi in zip(m, q))
    v -= np.cross(np.linalg.solve(In, L), q)
    v *= math.sqrt(-pot(q, m) / (0.5 * (m[:, None] * v ** 2).sum()))
    y0 = np.r_[q.ravel(), v.ravel()]

    def f(t, y):
        return np.r_[y[3 * n:], accel(y[:3 * n].reshape(n, 3), m).ravel()]
    parts = []
    for s in (-1, 1):
        sol = solve_ivp(f, (0, s * T), y0, method="DOP853", rtol=1e-11, atol=1e-13,
                        t_eval=np.linspace(0, s * T, npts))
        parts.append(sol)
    t = np.r_[parts[0].t[::-1], parts[1].t[1:]]
    Y = np.c_[parts[0].y[:, ::-1], parts[1].y[:, 1:]].T
    Q = Y[:, :3 * n].reshape(-1, n, 3)
    V = Y[:, 3 * n:].reshape(-1, n, 3)
    return m, t, Q, V


def nbody():
    m, t, Q, Vel = system(77)
    n = len(m)
    E = np.array([0.5 * (m[:, None] * v ** 2).sum() + pot(q, m) for q, v in zip(Q, Vel)])
    Pot = np.array([pot(q, m) for q in Q])
    I = (m[None, :, None] * Q ** 2).sum((1, 2))
    # Jacobi time from positions only (midpoint potential), E = 0
    dq2 = (m[None, :, None] * np.diff(Q, axis=0) ** 2).sum((1, 2))
    Vm = np.array([pot(0.5 * (a + b), m) for a, b in zip(Q[1:], Q[:-1])])
    tj = np.r_[0, np.cumsum(np.sqrt(dq2 / (-2 * Vm)))]
    err = np.abs(tj - (t - t[0])).max() / (t[-1] - t[0])
    # Lagrange-Jacobi: I'' = 2 sum m v^2 + 2 sum q.F  (= 4E - 2V for EPS2 -> 0)
    Kin = np.array([(m[:, None] * v ** 2).sum() for v in Vel])
    vir = np.array([virial_term(q, m) for q in Q])
    Idd_exact = 2 * Kin + 2 * vir
    Idd_num = np.gradient(np.gradient(I, t), t)
    lj = np.median(np.abs(Idd_num[5:-5] - Idd_exact[5:-5]) / np.abs(Idd_exact[5:-5]))
    lj_pt = np.median(np.abs((4 * E - 2 * Pot) - Idd_exact) / np.abs(Idd_exact))
    print(f"8-body: |E| max {np.abs(E).max():.1e}; Jacobi-time max error / duration = {err:.2e} (paper 3.2e-5); "
          f"I'' convex everywhere: {(Idd_exact > 0).all()}; numerical I'' vs 2K+2 q.F median rel err {lj:.1e}; "
          f"softening effect |4E-2V - (2K+2q.F)| median rel {lj_pt:.1e} (paper quotes 1e-5 for I''=4E-2V)")


def ensemble(nruns=12):
    both, interior, gp, gf = 0, 0, [], []
    for s in range(nruns):
        m, t, Q, _ = system(5000 + s, npts=1500)
        I = (m[None, :, None] * Q ** 2).sum((1, 2))
        CS = np.array([complexity(q, m) for q in Q])
        j = int(np.argmin(I))
        interior += 0 < j < len(I) - 1
        k = 40
        cj = CS[max(0, j - k // 2): j + k // 2 + 1].mean()
        a, b = CS[:k].mean() / cj, CS[-k:].mean() / cj
        gp.append(a)
        gf.append(b)
        both += (a > 1) and (b > 1)
    print(f"ensemble ({nruns} runs, own seeds): interior minimum {interior}/{nruns}, complexity grows on both sides "
          f"{both}/{nruns} (paper 23/24); median growth {np.median(gp):.2f} / {np.median(gf):.2f} (paper 1.83 / 2.54)")


if __name__ == "__main__":
    gas()
    periodic()
    nbody()
    ensemble(int(sys.argv[1]) if len(sys.argv) > 1 else 12)

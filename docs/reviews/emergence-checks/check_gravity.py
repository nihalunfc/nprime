"""Independent check (review 2026-12-08) of Sec. "Does gravity pass the test?" in
"When is something emergent?" v2.0. Does not import nprime.

1. Onsager tension tau(D) = ln[D(D-1)/(D+1)], D_c = 1+sqrt2, slope 2 at D_c, checked against an own
   transfer-matrix computation of the 2D Ising interface free energy (fixed +/+ vs +/- walls).
2. One-loop SM forgetting numbers F (own RGE code, standard one-loop beta functions), the Higgs mass
   from lambda(M_Pl)=0, the top quasi-fixed point, the QCD amplification; prior sensitivity.
3. Causal sets: Myrheim-Meyer dimension twin test and the link-fraction test against transitive
   percolation (own sprinkling code, Gaussian twin information as in the paper).
"""
import math
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import logsumexp

print("== 1. Onsager tension ==")
tau = lambda D: math.log(D * (D - 1) / (D + 1))
Dc = 1 + math.sqrt(2)
print("  D_c = %.4f  ln D_c = %.4f  tau(D_c) = %.1e  dtau/dlnD at D_c = %.4f" % (Dc, math.log(Dc), tau(Dc), (tau(Dc * 1.0001) - tau(Dc / 1.0001)) / (2 * math.log(1.0001))))
print("  tau(3) = %.4f  tau(4) = %.4f   Onsager 2K+ln tanh K at K=ln(D)/2: %.4f %.4f" % (tau(3), tau(4), math.log(3) + math.log(math.tanh(math.log(3) / 2)), math.log(4) + math.log(math.tanh(math.log(4) / 2))))


def wall_free_energy(W, H, K):
    """-ln(Z_{+-}/Z_{++}) for a W-wide (periodic) Ising cylinder of H rows, top row fixed +, bottom fixed +/-."""
    n = 1 << W
    st = ((np.arange(n)[:, None] >> np.arange(W)) & 1) * 2 - 1
    intra = K * (st * np.roll(st, 1, 1)).sum(1)
    inter = K * st @ st.T
    lT = inter + 0.5 * (intra[:, None] + intra[None, :])
    up = np.zeros(n)
    plus, minus = n - 1, 0
    v = np.full(n, -np.inf)
    v[plus] = 0.5 * intra[plus]
    for _ in range(H - 1):
        v = logsumexp(v[:, None] + lT, axis=0)
    lpp = logsumexp([v[plus] + 0.5 * intra[plus]]) if False else v[plus] + 0.5 * intra[plus]
    lpm = v[minus] + 0.5 * intra[minus]
    return lpp - lpm


for D in (3.0, 4.0):
    K = 0.5 * math.log(D)
    Ws = np.arange(4, 13)
    F = np.array([wall_free_energy(int(W), 3 * int(W), K) for W in Ws])
    A = np.vstack([Ws, np.log(Ws), np.ones(len(Ws))]).T
    c = np.linalg.lstsq(A, F, rcond=None)[0]
    print("  D=%g: fitted tension %.4f (Onsager %.4f), ln W coefficient %.2f" % (D, c[0], tau(D), c[1]))

print("== 2. One-loop SM flow, M_Pl -> m_t ==")
k = 1 / (16 * math.pi**2)
mt, MPl, v = 173.0, 1.22e19, 246.22
IR = np.array([math.sqrt(5 / 3) * 0.3583, 0.6478, 1.1666, 0.9369, 0.1259])


def beta(t, y):
    g1, g2, g3, yt, lam = y
    gp2 = 0.6 * g1**2
    return [k * 4.1 * g1**3, -k * 19 / 6 * g2**3, -k * 7 * g3**3,
            k * yt * (4.5 * yt**2 - 0.85 * g1**2 - 2.25 * g2**2 - 8 * g3**2),
            k * (24 * lam**2 + 12 * lam * yt**2 - 6 * yt**4 - 9 * lam * g2**2 - 3 * lam * gp2
                 + 0.375 * (2 * g2**4 + (g2**2 + gp2)**2))]


def run(y0, t0, t1):
    ev = lambda t, y: 8 - np.max(np.abs(y))
    ev.terminal = True
    s = solve_ivp(beta, (t0, t1), y0, method="DOP853", rtol=1e-10, atol=1e-13, events=ev)
    return s.y[:, -1] if s.status == 0 else np.full(5, np.nan)


T = math.log(MPl / mt)
UV = run(IR, 0, T)
print("  UV values: g1 %.4f g2 %.4f g3 %.4f yt %.4f lambda %.4f" % tuple(UV))
names = ["g1", "g2", "g3", "yt", "lambda"]


def forget(i, lo, hi, n=200):
    xs = np.exp(np.linspace(math.log(lo), math.log(hi), n))
    out = []
    for x in xs:
        y = UV.copy()
        y[i] = x
        out.append(run(y, T, 0)[i])
    out = np.array(out)
    ok = np.isfinite(out) & (out > 0)
    d = np.gradient(np.log(out[ok]), np.log(xs[ok]))
    return float(-np.mean(np.log(np.abs(d))))


ranges = [(0.2, 3.0), (0.3, 0.7), (0.42, 0.56), (0.1, 5.0), (0.003, 1.0)]
for i, (lo, hi) in enumerate(ranges):
    print("  F(%s) over [%g, %g] = %.2f nats" % (names[i], lo, hi, forget(i, lo, hi)))
print("  prior sensitivity: F(lambda) over [0.03,1] = %.2f, [0.01,0.5] = %.2f; F(yt) over [0.3,3] = %.2f; F(g1) over [0.3,1.5] = %.2f"
      % (forget(4, 0.03, 1.0), forget(4, 0.01, 0.5), forget(3, 0.3, 3.0), forget(0, 0.3, 1.5)))
y = UV.copy(); y[4] = 0.0
lam0 = run(y, T, 0)[4]
y = UV.copy(); y[3] = 5.0
ytq = run(y, T, 0)[3]
a3 = UV[2]**2 / (4 * math.pi)
print("  lambda(M_Pl)=0 -> m_H = %.1f GeV; QFP m_t = %.1f GeV; alpha_s(M_Pl) = %.4f, amplification %.1f (%.2f nats)"
      % (math.sqrt(2 * lam0) * v, ytq * v / math.sqrt(2), a3, 2 * math.pi / (7 * a3), math.log(2 * math.pi / (7 * a3))))
print("  measured trajectory lambda(M_Pl) = %.4f (outside the log-uniform prior used for F)" % UV[4])

print("== 3. Causal sets ==")
rng = np.random.default_rng(20261208)


def sprinkle(N, d):
    P = np.empty((0, d))
    while len(P) < N:
        t = rng.uniform(-1, 1, 3 * N)
        x = rng.uniform(-1, 1, (3 * N, d - 1))
        ok = np.sqrt((x**2).sum(1)) <= 1 - np.abs(t)
        P = np.vstack([P, np.c_[t[ok], x[ok]]])
    P = P[:N]
    dt = P[:, 0][None, :] - P[:, 0][:, None]
    dx = np.sqrt(((P[None, :, 1:] - P[:, None, 1:])**2).sum(2))
    return dt > dx


def stats(R):
    N = len(R)
    Ri = R.astype(np.int64)
    rel = R.sum()
    two = (Ri @ Ri) > 0
    links = (R & ~two).sum()
    return rel / (N * (N - 1) / 2), links / max(rel, 1)


def perc(N, p):
    R = np.triu(rng.random((N, N)) < p, 1)
    while True:
        R2 = R | ((R.astype(np.int64) @ R.astype(np.int64)) > 0)
        if (R2 == R).all():
            return R
        R = R2


def gkl(a, b):
    m1, s1, m2, s2 = a.mean(), a.std() + 1e-12, b.mean(), b.std() + 1e-12
    return math.log(s2 / s1) + (s1**2 + (m1 - m2)**2) / (2 * s2**2) - 0.5


for N in (4, 6, 8, 12):
    r = {d: np.array([stats(sprinkle(N, d))[0] for _ in range(1000)]) for d in (2, 3, 4)}
    print("  N=%d  ordering fraction 2/3/4D = %.3f %.3f %.3f   Gaussian twin 2v3 = %.2f  3v4 = %.2f" % (N, r[2].mean(), r[3].mean(), r[4].mean(), gkl(r[2], r[3]), gkl(r[3], r[4])))
for d in (2, 4):
    for N in (16, 24, 32, 48):
        a = np.array([stats(sprinkle(N, d)) for _ in range(300)])
        target = a[:, 0].mean()
        lo, hi = 1e-4, 0.95
        for _ in range(16):
            mid = math.sqrt(lo * hi)
            if np.mean([stats(perc(N, mid))[0] for _ in range(40)]) < target:
                lo = mid
            else:
                hi = mid
        b = np.array([stats(perc(N, math.sqrt(lo * hi))) for _ in range(300)])
        print("  d=%d N=%d  link fraction sprinkle %.3f vs percolation %.3f  Gaussian twin %.2f" % (d, N, a[:, 1].mean(), b[:, 1].mean(), gkl(a[:, 1], b[:, 1])))

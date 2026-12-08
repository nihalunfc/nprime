"""Spot-check of the multi-dimensional analysis (functional PCA of q(z); diffusion map of pooled states).

Own implementation of q(z) for the six models (BAO+CMB+SN chains), own PCA and own diffusion map
(Gaussian kernel, median bandwidth, Coifman-Lafon alpha = 1). Different random draws from the study.
"""
import math, sys
import numpy as np
from scipy.integrate import solve_ivp
from scipy.stats import spearmanr

Z = np.load(sys.argv[1], allow_pickle=False)
ORH2 = 2.4728e-5 * (1 + 7 / 8 * (4 / 11) ** (4 / 3) * 3.044)


def state(model, p, N):
    """Return Or, Om, Ode, weff, q on a ln a grid N (any order)."""
    Om0, h = p[0], p[1]
    Or0 = ORH2 / h**2
    Od0 = 1 - Om0 - Or0
    a = np.exp(N)
    rm, rr = Om0 * a**-3, Or0 * a**-4
    if model in ('lcdm', 'wcdm', 'w0wa', 'lscdm'):
        if model == 'lcdm':
            w = -np.ones_like(a); rde = Od0 * np.ones_like(a)
        elif model == 'wcdm':
            w = p[3] * np.ones_like(a); rde = Od0 * a ** (-3 * (1 + p[3]))
        elif model == 'w0wa':
            w = p[3] + p[4] * (1 - a); rde = Od0 * a ** (-3 * (1 + p[3] + p[4])) * np.exp(-3 * p[4] * (1 - a))
        else:
            w = -np.ones_like(a); rde = Od0 * np.where(1 / a - 1 < p[3], 1.0, -1.0)
        E2 = rm + rr + rde
        weff = (rr / 3 + rde * w) / E2
        Ode = rde / E2
    elif model == 'thde':
        g = 2 - p[3]
        bg = rm + rr
        x = bg + Od0
        for _ in range(80):
            x = np.maximum(x - (x - bg - Od0 * x**g) / (1 - Od0 * g * x ** (g - 1)), 1e-8)
        dx = (-3 * rm - 4 * rr) / (1 - Od0 * g * x ** (g - 1))
        E2 = x
        q = -1 - 0.5 * dx / x
        weff = (2 * q - 1) / 3
        Ode = (x - bg) / x
        return rr / E2, rm / E2, Ode, weff, q
    else:  # hde: dOde/dN = 3 Ode (wtot - wde), wde = -1/3 - 2 sqrt(Ode)/(3c)
        c = p[3]
        def rhs(n, y):
            o = min(max(y[0], 0.0), 1.0)
            aa = math.exp(n)
            orad = (1 - o) * Or0 * aa**-4 / (Om0 * aa**-3 + Or0 * aa**-4)
            wde = -1 / 3 - 2 * math.sqrt(o) / (3 * c)
            return [3 * o * (orad / 3 + o * wde - wde)]
        Ns = np.sort(N)
        Ode = np.empty_like(Ns)
        for side in (Ns[Ns <= 0][::-1], Ns[Ns > 0]):
            if len(side) == 0:
                continue
            s = solve_ivp(rhs, (0.0, side[-1]), [Od0], t_eval=side, rtol=1e-9, atol=1e-12)
            Ode[np.isin(Ns, side)] = s.y[0][np.argsort(side)] if side[0] > side[-1] else s.y[0]
        Ode = np.interp(N, Ns, Ode)
        E2 = (rm + rr) / (1 - Ode)
        wde = -1 / 3 - 2 * np.sqrt(np.clip(Ode, 0, 1)) / (3 * c)
        weff = rr / E2 / 3 + Ode * wde
    q = 0.5 * (1 + 3 * weff)
    return rr / E2, rm / E2, Ode, weff, q


rng = np.random.default_rng(2026)
models = ('lcdm', 'wcdm', 'w0wa', 'thde', 'lscdm', 'hde')
zq = np.linspace(0, 3, 61)
Nq = -np.log1p(zq)
Q, lab = [], []
S, slna = [], []
Ns = np.linspace(-math.log(3001), math.log(4), 30)
for m in models:
    ch = Z[f'BAO+CMB+SN|{m}']
    idx = rng.choice(len(ch), 150, replace=False)
    for k, i in enumerate(idx):
        Q.append(state(m, ch[i], Nq)[4]); lab.append(m)
        if k < 40:
            st = np.array(state(m, ch[i], Ns)).T
            S.extend(st.tolist()); slna.extend(Ns.tolist())
Q = np.array(Q); lab = np.array(lab)
U, s, Vt = np.linalg.svd(Q - Q.mean(0), full_matrices=False)
ev = s**2 / (s**2).sum()
sc = U[:, 0] * s[0]
sgn = np.sign(np.mean(sc[lab == 'w0wa']))
print('PCA of q(z), 900 samples: explained', np.round(ev[:4], 3))
print('  mean PC1 score by model:', {m: round(float(sgn * sc[lab == m].mean()), 3) for m in models})

S = np.array(S); slna = np.array(slna)
pick = rng.choice(len(S), min(2400, len(S)), replace=False)
S, slna = S[pick], slna[pick]
X = (S - S.mean(0)) / S.std(0)
d2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
K = np.exp(-d2 / np.median(d2))
d = K.sum(1)
K1 = K / np.outer(d, d)
d1 = K1.sum(1)
M = K1 / np.sqrt(np.outer(d1, d1))
vals, vecs = np.linalg.eigh(M)
psi1 = vecs[:, -2] / np.sqrt(d1)
print(f'diffusion map, {len(S)} states: |spearman(psi1, ln a)| = {abs(spearmanr(psi1, slna).statistic):.4f}, '
      f'|spearman(psi1, -ln Omega_de)| = {abs(spearmanr(psi1, -np.log(np.abs(S[:, 2]) + 1e-300)).statistic):.4f}, '
      f'|spearman(psi1, q)| = {abs(spearmanr(psi1, S[:, 4]).statistic):.4f}')

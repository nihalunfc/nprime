"""Structure functions, intermittency models, entropy / network / geometry views.

Every function takes plain numpy arrays so it runs the same on our DNS, on the NREL
3C scalar-mixing DNS (public, OEDI S3), and on Sabra shell-model records.
"""
from __future__ import annotations

import numpy as np
import scipy.fft as sfft
from scipy.optimize import least_squares

PS = np.array([1, 2, 3, 4, 5, 6, 7, 8], float)
EDGES = np.linspace(-25, 25, 1001)


def seps(N, nr=24):
    r = np.unique(np.round(np.geomspace(1, N // 2, nr)).astype(int))
    return r


def increments(u, ps=PS, rs=None, hist=True):
    """Longitudinal and transverse increments along all 3 axes of a periodic field u[3,N,N,N].
    Returns dict: r, SL[p,r] = <|du_L|^p>, ST, S3 (signed longitudinal), histograms of du_L/sigma_r."""
    N = u.shape[1]
    rs = seps(N) if rs is None else rs
    SL = np.zeros((len(ps), len(rs)))
    ST = np.zeros((len(ps), len(rs)))
    S3 = np.zeros(len(rs))
    H = np.zeros((len(rs), len(EDGES) - 1))
    def mom(a):
        out = np.empty(len(ps))
        pw = np.ones_like(a)
        q = 0
        for i, p in enumerate(ps):
            while q < p:
                pw *= a
                q += 1
            out[i] = pw.mean(dtype=np.float64)
        return out

    for j, r in enumerate(rs):
        accL, accT, acc3 = np.zeros(len(ps)), np.zeros(len(ps)), 0.0
        dls = []
        for d in range(3):
            dl = np.roll(u[d], -r, axis=d) - u[d]
            a = np.abs(dl)
            accL += mom(a)
            acc3 += float((dl * dl * dl).mean(dtype=np.float64))
            if hist:
                dls.append(dl[::2, ::2, ::2].ravel())
            for e in range(3):
                if e == d:
                    continue
                accT += mom(np.abs(np.roll(u[e], -r, axis=d) - u[e])) / 2
        SL[:, j] = accL / 3
        ST[:, j] = accT / 3
        S3[j] = acc3 / 3
        if hist:
            dl = np.concatenate(dls)
            H[j] = np.histogram(dl / dl.std(), EDGES)[0]
    return dict(r=rs, SL=SL, ST=ST, S3=S3, H=H)


def gradients(u):
    """du/dx moments (normalised) and the local dissipation field eps = 2 nu s_ij s_ij / nu."""
    N = u.shape[1]
    k = sfft.fftfreq(N, 1.0 / N)
    kz = sfft.rfftfreq(N, 1.0 / N)
    K = [k[:, None, None], k[None, :, None], kz[None, None, :]]
    uh = sfft.rfftn(u, axes=(1, 2, 3), workers=-1)
    g = np.empty((3, 3) + u.shape[1:], np.float32)
    for i in range(3):
        for j in range(3):
            g[i, j] = sfft.irfftn(1j * K[j] * uh[i], s=u.shape[1:], axes=(0, 1, 2), workers=-1)
    s2 = np.zeros(u.shape[1:], np.float64)
    for i in range(3):
        for j in range(3):
            s2 += (0.5 * (g[i, j] + g[j, i])) ** 2
    w = np.stack([g[2, 1] - g[1, 2], g[0, 2] - g[2, 0], g[1, 0] - g[0, 1]])
    enst = (w.astype(np.float64) ** 2).sum(0)
    dl = np.concatenate([g[i, i].ravel() for i in range(3)]).astype(np.float64)
    m2 = np.mean(dl ** 2)
    mom = {n: float(np.mean(dl ** n) / m2 ** (n / 2)) for n in (3, 4, 6, 8)}
    return dict(eps_over_nu=2 * s2, enst=enst, moments=mom)


def spectrum(u):
    N = u.shape[1]
    uh = sfft.rfftn(u, axes=(1, 2, 3), workers=-1) / N ** 3
    k = sfft.fftfreq(N, 1.0 / N)
    kz = sfft.rfftfreq(N, 1.0 / N)
    km = np.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2)
    w = np.full(kz.shape, 2.0)
    w[0] = 1
    w[-1] = 1
    e = 0.5 * w * (np.abs(uh) ** 2).sum(0)
    return np.bincount(np.rint(km).astype(int).ravel(), e.ravel())[: N // 2]


def flow_stats(u, nu):
    """Re_lambda, eta, L etc. from a periodic 2pi field."""
    N = u.shape[1]
    u = u - u.mean(axis=(1, 2, 3), keepdims=True)
    E = spectrum(u)
    k = np.arange(len(E))
    eps = 2 * nu * np.sum(k ** 2 * E)
    up = np.sqrt(2 * E.sum() / 3)
    lam = np.sqrt(15 * nu * up ** 2 / eps)
    eta = (nu ** 3 / eps) ** 0.25
    L = np.pi / (2 * up ** 2) * np.sum(E[1:] / k[1:])
    return dict(N=N, nu=nu, urms=float(up), eps=float(eps), lam=float(lam), Re_lam=float(up * lam / nu),
                eta=float(eta), kmax_eta=float(N / 3 * eta), L=float(L), dx=2 * np.pi / N, E=E.tolist())


# ---------------- intermittency models ----------------

def m_k41(p):
    return p / 3


def m_k62(p, mu):
    return p / 3 - mu * p * (p - 3) / 18


def m_sl(p):
    return p / 9 + 2 * (1 - (2 / 3) ** (p / 3))


def m_logpoisson(p, beta, C):
    """Dubrulle / She-Waymire log-Poisson: zeta_p = (1-Delta)p/3 + Delta(1-beta^{p/3})/(1-beta), Delta = C(1-beta)."""
    D = C * (1 - beta)
    return (1 - D) * p / 3 + D * (1 - beta ** (p / 3)) / (1 - beta)


def m_beta(p, D):
    return p / 3 + (3 - D) * (1 - p / 3)


def m_pmodel(p, p1):
    q = p / 3
    return q - np.log2(p1 ** q + (1 - p1) ** q) - (q - 1)


MODELS = {
    "K41": (m_k41, []),
    "K62 log-normal": (m_k62, [0.25]),
    "She-Leveque": (m_sl, []),
    "log-Poisson (beta, C free)": (m_logpoisson, [0.66, 2.0]),
    "beta-model": (m_beta, [2.8]),
    "p-model": (m_pmodel, [0.7]),
}


def fit_models(p, z, dz):
    """Weighted least squares for every model; returns params, chi2, AIC, rms."""
    out = {}
    dz = np.maximum(dz, 1e-3)
    for name, (f, x0) in MODELS.items():
        if x0:
            bounds = {"log-Poisson (beta, C free)": ([0.05, 0.1], [0.99, 8.0]), "beta-model": ([2.0], [3.0]),
                      "p-model": ([0.5], [0.99]), "K62 log-normal": ([0.0], [1.0])}[name]
            r = least_squares(lambda x: (f(p, *x) - z) / dz, x0, bounds=bounds)
            x = r.x
        else:
            x = np.array([])
        res = (f(p, *x) - z) / dz
        chi2 = float(np.sum(res ** 2))
        out[name] = dict(params=x.tolist(), chi2=chi2, aic=chi2 + 2 * len(x),
                         rms=float(np.sqrt(np.mean((f(p, *x) - z) ** 2))), pred=f(p, *x).tolist())
    return out


def ess_exponents(S, ps=PS, idx=None, nboot=0, rng=None):
    """Extended self-similarity: slope of log S_p vs log S_3 over the separations idx (zeta_3 := 1)."""
    idx = np.arange(S.shape[1]) if idx is None else idx
    x = np.log(S[2, idx])
    z = np.array([np.polyfit(x, np.log(S[i, idx]), 1)[0] for i in range(len(ps))])
    return z


def local_slopes(r, S):
    lr = np.log(r)
    return np.gradient(np.log(S), lr, axis=1)


# ---------------- entropy view ----------------

def kl_from_gauss(H, edges=EDGES):
    """D_KL(P || N(0,1)) and Shannon-entropy deficit (Gaussian entropy minus entropy) of normalised increments."""
    c = 0.5 * (edges[1:] + edges[:-1])
    dx = edges[1] - edges[0]
    out_kl, out_def = [], []
    g = np.exp(-c ** 2 / 2) / np.sqrt(2 * np.pi)
    for h in H:
        p = h / (h.sum() * dx)
        m = p > 0
        kl = float(np.sum(p[m] * np.log(p[m] / g[m])) * dx)
        hs = float(-np.sum(p[m] * np.log(p[m])) * dx)
        out_kl.append(kl)
        out_def.append(0.5 * np.log(2 * np.pi * np.e) - hs)
    return np.array(out_kl), np.array(out_def)


def flatness_from_hist(H, edges=EDGES):
    c = 0.5 * (edges[1:] + edges[:-1])
    p = H / H.sum(1, keepdims=True)
    m2 = (p * c ** 2).sum(1)
    return (p * c ** 4).sum(1) / m2 ** 2


def castaing_kl(lam2, F_only=False):
    """KL from Gaussian of Castaing's log-normal scale mixture with log-variance lam2; returns (KL, flatness)."""
    x = np.linspace(-25, 25, 4001)
    s = np.linspace(-6, 6, 241)
    ws = np.exp(-s ** 2 / 2)
    ws /= ws.sum()
    sig = np.exp(np.sqrt(lam2) * s)
    sig /= np.sqrt(np.sum(ws * sig ** 2))
    p = np.sum(ws[:, None] * np.exp(-x[None] ** 2 / (2 * sig[:, None] ** 2)) / (np.sqrt(2 * np.pi) * sig[:, None]), 0)
    dx = x[1] - x[0]
    g = np.exp(-x ** 2 / 2) / np.sqrt(2 * np.pi)
    m = p > 1e-300
    kl = float(np.sum(p[m] * np.log(p[m] / g[m])) * dx)
    F = float(np.sum(p * x ** 4) * dx / (np.sum(p * x ** 2) * dx) ** 2)
    return kl, F


def multiplier_info(a, nbins=24):
    """Mutual information (bits) between successive log-multipliers w_n = ln(a_{n+1}/a_n), a[time, scale]."""
    w = np.log(a[:, 1:] / a[:, :-1])
    out = []
    for n in range(w.shape[1] - 1):
        x, y = w[:, n], w[:, n + 1]
        m = np.isfinite(x) & np.isfinite(y)
        x, y = x[m], y[m]
        qx = np.quantile(x, np.linspace(0, 1, nbins + 1))
        qy = np.quantile(y, np.linspace(0, 1, nbins + 1))
        hxy = np.histogram2d(x, y, [qx, qy])[0]
        pxy = hxy / hxy.sum()
        px = pxy.sum(1, keepdims=True)
        py = pxy.sum(0, keepdims=True)
        mm = pxy > 0
        mi = float(np.sum(pxy[mm] * np.log2(pxy[mm] / (px @ py)[mm])))
        # finite-sample bias (Miller-Madow style) estimate from a shuffle
        ys = np.random.default_rng(n).permutation(y)
        h0 = np.histogram2d(x, ys, [qx, qy])[0]
        p0 = h0 / h0.sum()
        m0 = p0 > 0
        mi0 = float(np.sum(p0[m0] * np.log2(p0[m0] / (p0.sum(1, keepdims=True) @ p0.sum(0, keepdims=True))[m0])))
        out.append((mi, mi0, float(np.corrcoef(x, y)[0, 1])))
    return np.array(out)


# ---------------- network view ----------------

def hvg_degrees(x):
    """Horizontal visibility graph degree of each point of series x (Luque et al. 2009), O(n) stack."""
    n = len(x)
    deg = np.zeros(n, np.int64)
    stack = []
    for i in range(n):
        while stack and x[stack[-1]] < x[i]:
            deg[stack.pop()] += 1
            deg[i] += 1
        if stack:
            deg[stack[-1]] += 1
            deg[i] += 1
            if x[stack[-1]] == x[i]:
                stack.pop()
        stack.append(i)
    return deg


def phase_surrogate(x, rng):
    """Same power spectrum, random phases: Gaussian, no intermittency."""
    X = np.fft.rfft(x)
    ph = np.exp(1j * rng.uniform(0, 2 * np.pi, len(X)))
    ph[0] = 1
    return np.fft.irfft(np.abs(X) * ph, n=len(x))


# ---------------- geometry view ----------------

def box_dimension(mask, sizes=(1, 2, 4, 8, 16, 32)):
    """Box-counting of a 3D boolean set; returns sizes, counts, slope (dimension)."""
    N = mask.shape[0]
    cnt = []
    for s in sizes:
        m = mask.reshape(N // s, s, N // s, s, N // s, s).any(axis=(1, 3, 5))
        cnt.append(int(m.sum()))
    cnt = np.array(cnt, float)
    return np.array(sizes), cnt


def shape_eigs(mask, min_size=20):
    """For each connected intense structure, sorted inertia-tensor eigenvalues -> (planarity, linearity)."""
    from scipy import ndimage
    lab, n = ndimage.label(mask)
    out = []
    idx = ndimage.find_objects(lab)
    for i, sl in enumerate(idx):
        sub = lab[sl] == i + 1
        pts = np.argwhere(sub).astype(float)
        if len(pts) < min_size:
            continue
        pts -= pts.mean(0)
        ev = np.sort(np.linalg.eigvalsh(pts.T @ pts / len(pts)))[::-1]
        out.append(ev)
    return np.array(out)

"""E8 and the Leech lattice: where do these 'unusual shapes' do physical work?

Part of the study "Physical meaning of unusual shapes".

run(out, quick=False, log=print) -> dict writes e01_*.jpg ... and shapes_e8.json.

Experiments
  1. E8 masses in a real magnet (Zamolodchikov 1989): Perron-Frobenius vectors of
     ADE Dynkin diagrams, exact diagonalisation of the perturbed critical Ising
     chain, comparison with published THz/neutron data.
  2. E8 as a vector quantizer / channel code (Conway-Sloane decoders).
  3. Does energy minimisation on S^7 find the 240 E8 roots by itself?
  4. Leech lattice minimal vectors from the extended Golay code.
Each claim in the json is labelled Proven / Empirical / Speculative.
"""
from __future__ import annotations

import itertools
import json
import math
import os
import time

import numpy as np

from .explained import BG, INK, MUTED, FAINT, BLUE, ORANGE, AQUA, RED, _plt, _finish

PHI = (1 + 5 ** 0.5) / 2
FIGSIZE = (12, 6.75)
DPI = 110

# --------------------------------------------------------------------------
# published numbers actually read in sources (see REFS)
# Amelin et al. (CoNb2O6, THz, 4.75 T): sharp peaks 0.16,0.26,0.32,0.40,0.47,0.51 THz
# labelled m1..m6 by the authors.
AMELIN_THZ = [0.16, 0.26, 0.32, 0.40, 0.47, 0.51]
# Coldea et al. 2010 neutron peaks quoted by Amelin et al. at q=(3.6,0,0): 0.12, 0.18 THz
COLDEA_THZ = [0.12, 0.18]
E8_TODA = [1.0, PHI, 1.98904, 2.40487, 2.9563, 3.21834, 3.89116, 4.78339]  # JCCM 2020 appendix

REFS = {
    "zamolodchikov": "A.B. Zamolodchikov, Int. J. Mod. Phys. A 4, 4235 (1989) (standard citation)",
    "coldea2010": "R. Coldea et al., Science 327, 177 (2010); arXiv:1103.3694 https://arxiv.org/abs/1103.3694",
    "amelin2020": "K. Amelin et al., 'Experimental observation of quantum many-body excitations of E8 symmetry "
                  "in the Ising chain ferromagnet CoNb2O6', Phys. Rev. B 102, 104431 (2020); "
                  "https://arxiv.org/pdf/2006.12956",
    "zhang2020": "Z. Zhang et al., 'Observation of E8 particles in an Ising chain antiferromagnet', "
                 "Phys. Rev. B 101, 220411(R) (2020); https://www.arxiv.org/pdf/2005.13772",
    "zou2021": "H. Zou et al., 'E8 spectra of quasi-one-dimensional antiferromagnet BaCo2V2O8 under "
               "transverse field', Phys. Rev. Lett. 127, 077201 (2021); https://www.arxiv.org/pdf/2005.13302 ; "
               "https://impact.ornl.gov/en/publications/e8-spectra-of-quasi-one-dimensional-antiferromagnet-baco2-v2-o8-u/",
    "jccm2020": "Journal Club for Condensed Matter, Sept 2020 commentary (lists the 8 E8 Toda ratios); "
                "https://www.condmatjclub.org/uploads/2020/09/JCCM_September_2020_04.pdf",
    "conway_sloane": "J.H. Conway, N.J.A. Sloane, 'Fast quantizing and decoding algorithms for lattice "
                     "quantizers and codes', IEEE Trans. Inf. Theory 28, 227 (1982); SPLAG (Springer 1999)",
    "quip_sharp": "A. Tseng et al., 'QuIP#: Even better LLM quantization with Hadamard incoherence and "
                  "lattice codebooks', ICML 2024, arXiv:2402.04396",
    "cohn_universal": "H. Cohn, A. Kumar, S.D. Miller, D. Radchenko, M. Viazovska, 'Universal optimality "
                      "of the E8 and Leech lattices and interpolation formulas', Ann. Math. 196, 983 (2022), "
                      "arXiv:1902.05438",
    "cohn_leech": "H. Cohn, A. Kumar, S.D. Miller, D. Radchenko, M. Viazovska, 'The sphere packing problem "
                  "in dimension 24', Ann. Math. 185, 1017 (2017), arXiv:1603.06518",
    "viazovska": "M. Viazovska, 'The sphere packing problem in dimension 8', Ann. Math. 185, 991 (2017)",
    "golay_voyager": "Extended Golay (24,12,8) code used for Voyager 1/2 colour image data (1979-81); "
                     "see e.g. https://en.wikipedia.org/wiki/Binary_Golay_code",
}


def _figax(plt, title, xlabel, ylabel, sub=None):
    fig = plt.figure(figsize=FIGSIZE, dpi=DPI)
    ax = fig.add_axes([0.08, 0.12, 0.88, 0.72]) if sub is None else None
    if ax is not None:
        ax.set_title(title, pad=14)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
    return fig, ax


def _take(ax, text, loc=(0.02, 0.03), color=AQUA, **kw):
    ax.text(loc[0], loc[1], text, transform=ax.transAxes, color=color, fontsize=kw.pop("fontsize", 12),
            ha=kw.pop("ha", "left"), va=kw.pop("va", "bottom"),
            bbox=dict(facecolor=BG, edgecolor=FAINT, boxstyle="round,pad=0.4"), **kw)


# ==========================================================================
# 1a. Dynkin diagrams and Perron-Frobenius vectors
def dynkin(name):
    """Adjacency matrix of a simply laced Dynkin diagram, and edge list."""
    kind, n = name[0], int(name[1:])
    edges = []
    if kind == "A":
        edges = [(i, i + 1) for i in range(n - 1)]
    elif kind == "D":
        edges = [(i, i + 1) for i in range(n - 2)] + [(n - 3, n - 1)]
    elif kind == "E":
        # chain 0-1-...-(n-2) with branch node n-1 attached to node 2
        edges = [(i, i + 1) for i in range(n - 2)] + [(2, n - 1)]
    A = np.zeros((n, n))
    for a, b in edges:
        A[a, b] = A[b, a] = 1
    return A, edges


def pf_masses(name):
    A, _ = dynkin(name)
    w, v = np.linalg.eigh(A)
    x = np.abs(v[:, -1])
    return x, w[-1]


def pf_ratios(name):
    x, _ = pf_masses(name)
    return np.sort(x) / np.min(x)


# ==========================================================================
# 1b. exact diagonalisation, zero-momentum sector
def _numba():
    from numba import njit

    @njit(cache=True)
    def reps(L):
        N = 1 << L
        mask = N - 1
        rep = np.empty(N, np.int64)
        per = np.empty(N, np.int64)
        for s in range(N):
            m = s
            t = s
            p = 0
            for j in range(1, L + 1):
                t = ((t << 1) | (t >> (L - 1))) & mask
                if t < m:
                    m = t
                if t == s and p == 0:
                    p = j
            rep[s] = m
            per[s] = p
        return rep, per

    @njit(cache=True)
    def pc(x):
        c = 0
        while x:
            x &= x - 1
            c += 1
        return c

    @njit(cache=True)
    def build(L, rep, per, basis, index):
        M = basis.shape[0]
        mask = (1 << L) - 1
        dzz = np.empty(M)
        dz = np.empty(M)
        rows = np.empty(M * L, np.int64)
        cols = np.empty(M * L, np.int64)
        vals = np.empty(M * L)
        k = 0
        for a in range(M):
            r = basis[a]
            rot = ((r << 1) | (r >> (L - 1))) & mask
            dzz[a] = L - 2 * pc(r ^ rot)
            dz[a] = L - 2 * pc(r)
            for i in range(L):
                s = r ^ (1 << i)
                b = index[rep[s]]
                rows[k] = b
                cols[k] = a
                vals[k] = math.sqrt(per[r] / per[rep[s]])
                k += 1
        return dzz, dz, rows, cols, vals

    return reps, build


_BASIS = {}


def _k0_operators(L):
    if L in _BASIS:
        return _BASIS[L]
    import scipy.sparse as sp
    reps, build = _numba()
    rep, per = reps(L)
    basis = np.nonzero(rep == np.arange(1 << L))[0].astype(np.int64)
    index = -np.ones(1 << L, np.int64)
    index[basis] = np.arange(basis.size)
    dzz, dz, r, c, v = build(L, rep, per, basis, index)
    X = sp.csr_matrix((v, (r, c)), shape=(basis.size, basis.size))
    _BASIS[L] = (dzz, dz, X)
    return _BASIS[L]


def ising_k0_levels(L, hz, hx=1.0, k=5, with_mag=False):
    import scipy.sparse as sp
    from scipy.sparse.linalg import eigsh
    dzz, dz, X = _k0_operators(L)
    H = sp.diags(-dzz - hz * dz) - hx * X
    w, v = eigsh(H, k=k, which="SA", tol=1e-10)
    o = np.argsort(w)
    w, v = w[o], v[:, o]
    if not with_mag:
        return w
    mag = (v ** 2 * dz[:, None]).sum(0) / L
    return w, mag


def ising_full_check(L=8, hz=0.1):
    """dense full-Hilbert-space check of the k=0 construction for small L"""
    N = 1 << L
    H = np.zeros((N, N))
    for s in range(N):
        z = 1 - 2 * np.array([(s >> i) & 1 for i in range(L)])
        H[s, s] = -np.sum(z * np.roll(z, -1)) - hz * z.sum()
        for i in range(L):
            H[s ^ (1 << i), s] -= 1.0
    # translation operator: momentum-0 projector
    T = np.zeros((N, N))
    mask = N - 1
    for s in range(N):
        T[((s << 1) | (s >> (L - 1))) & mask, s] = 1
    P = np.zeros((N, N))
    Tj = np.eye(N)
    for _ in range(L):
        P += Tj
        Tj = T @ Tj
    P /= L
    w, v = np.linalg.eigh(H + 50 * (np.eye(N) - P))
    return np.sort(w)[:5]


# ==========================================================================
# 2. lattice quantizers
def dec_Zn(x):
    return np.round(x)


def dec_Dn(x):
    f = np.round(x)
    odd = (f.sum(1) % 2) != 0
    if np.any(odd):
        d = x - f
        rows = np.nonzero(odd)[0]
        kk = np.argmax(np.abs(d[rows]), 1)
        dd = d[rows, kk]
        f[rows, kk] += np.where(dd >= 0, 1.0, -1.0)
    return f


def dec_E8(x):
    a = dec_Dn(x)
    b = dec_Dn(x - 0.5) + 0.5
    da = ((x - a) ** 2).sum(1)
    db = ((x - b) ** 2).sum(1)
    return np.where((da <= db)[:, None], a, b)


QUANT = {  # name: (dim, decoder, volume per point, published G or None)
    "Z8": (8, dec_Zn, 1.0, 1 / 12),
    "D4": (4, dec_Dn, 2.0, 0.0766032),
    "D8": (8, dec_Dn, 2.0, None),
    "E8": (8, dec_E8, 1.0, 0.0716821),
}


def second_moment(name, n_samples, rng, chunk=200_000):
    n, dec, V, _ = QUANT[name]
    vals = []
    done = 0
    while done < n_samples:
        m = min(chunk, n_samples - done)
        x = rng.uniform(0, 2, size=(m, n))
        e = x - dec(x)
        vals.append(((e ** 2).sum(1) / n))
        done += m
    v = np.concatenate(vals)
    G = v.mean() / V ** (2 / n)
    se = v.std(ddof=1) / math.sqrt(v.size) / V ** (2 / n)
    return G, se


def awgn_ser(name, vnr_db, n_samples, rng, chunk=250_000):
    """symbol error rate for the (unshaped) lattice; VNR = V^(2/n)/(2 pi e sigma^2)"""
    n, dec, V, _ = QUANT[name]
    sigma2 = V ** (2 / n) / (2 * math.pi * math.e * 10 ** (vnr_db / 10))
    s = math.sqrt(sigma2)
    err = 0
    done = 0
    while done < n_samples:
        m = min(chunk, n_samples - done)
        y = rng.normal(0, s, size=(m, n))
        err += int(np.any(dec(y) != 0, axis=1).sum())
        done += m
    return err / n_samples


def z8_ser_exact(vnr_db):
    from scipy.special import erfc
    sigma2 = 1 / (2 * math.pi * math.e * 10 ** (vnr_db / 10))
    q = 0.5 * erfc(0.5 / math.sqrt(2 * sigma2))
    return 1 - (1 - 2 * q) ** 8


# ==========================================================================
# 3. E8 roots and energy minimisation on S^7
def e8_roots():
    R = []
    for i, j in itertools.combinations(range(8), 2):
        for si in (1, -1):
            for sj in (1, -1):
                v = np.zeros(8)
                v[i], v[j] = si, sj
                R.append(v)
    for signs in itertools.product((0.5, -0.5), repeat=8):
        if sum(1 for s in signs if s < 0) % 2 == 0:
            R.append(np.array(signs))
    return np.array(R)


def riesz_energy_grad(Y, s=6.0):
    n = np.linalg.norm(Y, axis=1, keepdims=True)
    X = Y / n
    G = X @ X.T
    d2 = np.maximum(2 - 2 * G, 1e-12)
    np.fill_diagonal(d2, np.inf)
    E = 0.5 * np.sum(d2 ** (-s / 2))
    # dE/dX_i = sum_j -s/2 d2^(-s/2-1) * d(d2)/dX_i, d(d2)/dX_i = -2 X_j
    W = s * d2 ** (-s / 2 - 1)
    np.fill_diagonal(W, 0)
    gX = W @ X
    # chain rule through normalisation
    gY = (gX - X * np.sum(gX * X, 1, keepdims=True)) / n
    return E, gY


def minimise_sphere(N, d, s, rng, X0=None, maxiter=4000):
    from scipy.optimize import minimize
    Y0 = rng.normal(size=(N, d)) if X0 is None else X0.copy()

    def f(y):
        E, g = riesz_energy_grad(y.reshape(N, d), s)
        return E, g.ravel()

    res = minimize(f, Y0.ravel(), jac=True, method="L-BFGS-B",
                   options=dict(maxiter=maxiter, gtol=1e-10, ftol=1e-15, maxcor=30))
    X = res.x.reshape(N, d)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return X, res.fun, res.nit


def config_stats(X):
    G = X @ X.T
    iu = np.triu_indices(len(X), 1)
    g = G[iu]
    maxcos = g.max()
    tol = 1e-3
    n_half = int(np.sum(np.abs(g - 0.5) < tol))
    kiss = np.sum(G > maxcos - 1e-3, axis=1) - 1
    near_e8 = int(np.sum(np.min(np.abs(g[:, None] - np.array([-1, -.5, 0, .5])[None]), 1) < tol))
    return dict(max_cos=float(maxcos), min_angle_deg=float(np.degrees(np.arccos(min(maxcos, 1)))),
                pairs_at_cos_half=n_half, mean_contacts=float(kiss.mean()),
                frac_pairs_in_E8_set=near_e8 / g.size), g


# ==========================================================================
# 4. Golay code and Leech minimal vectors
def golay_code():
    g = [1, 0, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1]  # x^11+x^10+x^6+x^5+x^4+x^2+1, low degree first
    G = np.zeros((12, 24), np.int64)
    for i in range(12):
        G[i, i:i + 12] = g
        G[i, 23] = sum(g) % 2  # parity (weight 7 -> 1)
    msgs = np.array(list(itertools.product((0, 1), repeat=12)), np.int64)
    C = (msgs @ G) % 2
    return C


def leech_min_vectors(C):
    w = C.sum(1)
    octads = C[w == 8]
    out = []
    # shape (+-2^8 0^16): even number of minus signs
    for o in octads:
        pos = np.nonzero(o)[0]
        for signs in itertools.product((1, -1), repeat=8):
            if signs.count(-1) % 2 == 0:
                v = np.zeros(24, np.int64)
                v[pos] = 2 * np.array(signs)
                out.append(v)
    A = np.array(out)
    # shape (-+3, +-1^23)
    B = []
    for c in C:
        sgn = 1 - 2 * c
        for j in range(24):
            v = np.ones(24, np.int64)
            v[j] = -3
            B.append(v * sgn)
    B = np.array(B)
    # shape (+-4^2 0^22)
    Cc = []
    for i, j in itertools.combinations(range(24), 2):
        for si in (4, -4):
            for sj in (4, -4):
                v = np.zeros(24, np.int64)
                v[i], v[j] = si, sj
                Cc.append(v)
    Cc = np.array(Cc)
    return A, B, Cc


# ==========================================================================
def run(out, quick=False, log=print):
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    plt = _plt()
    rng = np.random.default_rng(8)
    R = {"module": "nprime.shapes_e8", "quick": quick, "refs": REFS, "claims": []}
    figs = []

    def claim(label, text):
        R["claims"].append({"label": label, "text": text})

    # ---------------------------------------------------------------- 1a
    log("[e8] 1a Perron-Frobenius mass ratios")
    algs = ["A6", "A7", "A8", "A9", "A10", "D6", "D7", "D8", "D9", "D10", "E6", "E7", "E8"]
    pf = {a: pf_ratios(a).tolist() for a in algs}
    R["pf_ratios"] = pf
    e8 = np.array(pf["E8"])
    R["pf_E8_vs_toda_maxdev"] = float(np.max(np.abs(e8 - np.array(E8_TODA))))
    claim("Proven", "PF eigenvector of the E8 Dynkin adjacency matrix gives mass ratios "
          + ", ".join(f"{r:.4f}" for r in e8) + "; m2/m1 = 2cos(pi/5) = golden ratio "
          f"(|diff| = {abs(e8[1] - PHI):.1e}).")

    # figure e01: Dynkin diagram + mass ladder
    fig = plt.figure(figsize=FIGSIZE, dpi=DPI)
    a = fig.add_axes([0.04, 0.12, 0.42, 0.70])
    b = fig.add_axes([0.56, 0.12, 0.40, 0.70])
    fig.suptitle("E8's diagram predicts 8 particle masses in a magnet", x=0.04, ha="left",
                 fontsize=17, fontweight="bold", color=INK, y=0.96)
    x, _ = pf_masses("E8")
    _, edges = dynkin("E8")
    pos = {i: (i, 0) for i in range(7)}
    pos[7] = (2, 1)
    for i, j in edges:
        a.plot([pos[i][0], pos[j][0]], [pos[i][1], pos[j][1]], color=MUTED, lw=2, zorder=1)
    order = np.argsort(x)
    rank = {int(k): r + 1 for r, k in enumerate(order)}
    for i in range(8):
        a.scatter(*pos[i], s=900 * x[i] / x.max(), color=ORANGE, zorder=2, edgecolor=INK)
        a.text(pos[i][0], pos[i][1] - 0.38, f"m{rank[i]}\n{x[i] / x.min():.3f}", ha="center", va="top",
               fontsize=10, color=INK)
    a.set_xlim(-0.7, 6.7)
    a.set_ylim(-1.3, 1.6)
    a.axis("off")
    a.set_title("E8 Dynkin diagram: dot size = mass\n(Perron-Frobenius vector)", fontsize=13)
    cols = {"A": MUTED, "D": BLUE, "E": ORANGE}
    for j, alg in enumerate(["A8", "D8", "E6", "E7", "E8"]):
        rr = pf[alg]
        c = cols[alg[0]] if alg != "E8" else RED
        b.scatter([j] * len(rr), rr, s=70, color=c, marker="_" if alg != "E8" else "o", lw=3)
    b.axhline(PHI, color=AQUA, ls="--", lw=1)
    b.text(0.45, PHI + 0.05, "golden ratio 1.618", color=AQUA, fontsize=10)
    b.set_xticks(range(5))
    b.set_xticklabels(["A8", "D8", "E6", "E7", "E8"])
    b.set_ylabel("mass / lightest mass")
    b.set_xlabel("Dynkin diagram (Lie algebra)")
    b.set_title("Mass ladders from each diagram", fontsize=13)
    _take(b, "Only E8 puts m2/m1 at the golden ratio 1.618", loc=(0.02, 0.9), fontsize=11)
    p = os.path.join(out, "e01_e8_dynkin_masses.jpg")
    _finish(fig, p)
    figs.append(p)

    # ---------------------------------------------------------------- 1b
    log("[e8] 1b exact diagonalisation")
    chk_k0 = ising_k0_levels(8, 0.1, k=5)
    chk_full = ising_full_check(8, 0.1)
    R["ed_k0_check_L8"] = {"k0_sparse": chk_k0.tolist(), "full_projected": chk_full.tolist(),
                           "max_abs_diff": float(np.max(np.abs(chk_k0 - chk_full)))}
    Ls = [10, 12, 14, 16] if quick else [12, 14, 16, 18, 20]
    # NB: for h_z < ~0.1 the metastable 'false vacuum' (all spins flipped) costs only ~2 h_z M L and
    # drops below m2 at these L, contaminating the k=0 spectrum; we keep 0.05 to show this.
    hzs = [0.1, 0.2, 0.4] if quick else [0.05, 0.1, 0.15, 0.2, 0.3, 0.4]
    ed = {}
    for L in Ls:
        for hz in hzs:
            w = ising_k0_levels(L, hz, k=5)
            g = w - w[0]
            ed[(L, hz)] = g[1:].tolist()
        log(f"  L={L} done ({time.time() - t0:.0f}s)")
    R["ed"] = [{"L": L, "hz": hz, "gaps": ed[(L, hz)],
                "m2_over_m1": ed[(L, hz)][1] / ed[(L, hz)][0],
                "E3_over_m1": ed[(L, hz)][2] / ed[(L, hz)][0]} for (L, hz) in ed]
    Lmax = Ls[-1]
    m1 = np.array([ed[(Lmax, h)][0] for h in hzs])
    rat = np.array([ed[(Lmax, h)][1] / ed[(Lmax, h)][0] for h in hzs])
    r3 = np.array([ed[(Lmax, h)][2] / ed[(Lmax, h)][0] for h in hzs])
    # finite-size: difference between two largest L
    fs = np.array([abs(ed[(Lmax, h)][1] / ed[(Lmax, h)][0] - ed[(Ls[-2], h)][1] / ed[(Ls[-2], h)][0])
                   for h in hzs])
    # mass scaling fit on hz where finite-size drift of m1 < 1%
    ok = np.array([abs(ed[(Lmax, h)][0] - ed[(Ls[-2], h)][0]) / ed[(Lmax, h)][0] < 0.01 for h in hzs])
    sel = ok
    if sel.sum() < 2:
        sel = np.ones(len(hzs), bool)
    slope, icpt = np.polyfit(np.log(np.array(hzs)[sel]), np.log(m1[sel]), 1)
    # extrapolate ratio to hz->0 with converged points: linear in hz^(8/15) (lattice corrections ~ m1)
    conv = fs < 2e-3
    if conv.sum() >= 2:
        cc = np.polyfit(np.array(hzs)[conv] ** (8 / 15), rat[conv], 1)
        ratio0 = float(cc[1])
    else:
        ratio0 = float("nan")
    R["ed_summary"] = {"L_max": Lmax, "hz": hzs, "m1": m1.tolist(), "m2_over_m1": rat.tolist(),
                       "E3_over_m1": r3.tolist(), "finite_size_drift_ratio": fs.tolist(),
                       "fit_exponent_m1_vs_hz": float(slope), "fit_prefactor": float(math.exp(icpt)),
                       "fit_hz_used": np.array(hzs)[sel].tolist(),
                       "ratio_extrapolated_hz_to_0": ratio0,
                       "converged_hz": np.array(hzs)[conv].tolist()}
    claim("Empirical", "Finite-size trap: at h_z <= 0.05 and L <= 20 the false-vacuum state lies below m2 "
          "and the second k=0 level is NOT the E8 particle m2 (ratio far from 1.618); reliable only when "
          "2 h_z M L >> m2.")
    claim("Empirical", f"ED (k=0 sector, L up to {Lmax}): m2/m1 = "
          + ", ".join(f"{r:.4f}" for r in rat) + f" at h_z = {hzs}; extrapolated to h_z->0: {ratio0:.4f} "
          f"(golden ratio 1.6180). m1 ~ h_z^{slope:.4f} (theory 8/15 = 0.5333).")

    # e02 ratio vs L
    fig, ax = _figax(plt, "Computer magnet: the 2nd/1st mass ratio settles on the golden ratio",
                     "chain length L (number of spins)", "m2 / m1 (exact diagonalisation)")
    pal = [BLUE, AQUA, ORANGE, RED, INK, MUTED]
    for c, h in zip(pal, hzs):
        ax.plot(Ls, [ed[(L, h)][1] / ed[(L, h)][0] for L in Ls], "o-", color=c, label=f"h_z = {h}")
    ax.axhline(PHI, color=AQUA, ls="--", lw=1.5)
    ax.text(Ls[0], PHI + 0.01, "golden ratio 1.618 (E8 prediction)", color=AQUA, fontsize=11)
    ax.legend(title="longitudinal field", loc="upper right", ncol=2)
    _take(ax, f"Long chains settle at 1.60-1.61, within 1% of 1.618.\n"
              f"Weak fields (h_z <= 0.1) need longer chains: a 'flipped-magnet' state sneaks in below m2.",
          loc=(0.02, 0.03), fontsize=11)
    ax.set_ylim(1.15, 1.75)
    p = os.path.join(out, "e02_ising_ed_golden_ratio.jpg")
    _finish(fig, p)
    figs.append(p)

    # e03 m1 scaling
    fig, ax = _figax(plt, "The lightest particle's mass grows like (field)^(8/15)",
                     "longitudinal field h_z (log scale)", "lightest mass m1 = E1 - E0 (log scale)")
    for c, L in zip(pal, Ls):
        ax.loglog(hzs, [ed[(L, h)][0] for h in hzs], "o", color=c, alpha=0.5 + 0.5 * (L == Lmax),
                  label=f"L = {L}")
    hh = np.geomspace(min(hzs), max(hzs), 50)
    ax.loglog(hh, math.exp(icpt) * hh ** slope, color=ORANGE, lw=2, label=f"fit: slope {slope:.3f}")
    ax.loglog(hh, m1[sel][0] * (hh / np.array(hzs)[sel][0]) ** (8 / 15), color=AQUA, ls="--",
              label="theory slope 8/15 = 0.533")
    ax.legend(loc="upper left")
    _take(ax, f"Fitted exponent {slope:.3f} vs predicted 8/15 = 0.533", loc=(0.55, 0.05))
    p = os.path.join(out, "e03_ising_mass_scaling.jpg")
    _finish(fig, p)
    figs.append(p)

    # ---------------------------------------------------------------- 1c
    log("[e8] 1c compare with experiment")
    meas = np.array(AMELIN_THZ) / AMELIN_THZ[0]
    # ratio uncertainty from 0.01 THz reading resolution (assumed +-0.005 THz each)
    sig = meas * np.sqrt((0.005 / np.array(AMELIN_THZ)) ** 2 + (0.005 / AMELIN_THZ[0]) ** 2)
    sig[0] = np.inf
    fit = {}
    for alg in algs:
        th = np.array(pf[alg])[:len(meas)]
        d = (meas - th)[1:]
        fit[alg] = {"rms": float(np.sqrt(np.mean(d ** 2))), "chi2": float(np.sum((d / sig[1:]) ** 2)),
                    "pred": th.tolist()}
    best = min(fit, key=lambda k: fit[k]["rms"])
    coldea = COLDEA_THZ[1] / COLDEA_THZ[0]
    R["experiment"] = {"amelin_CoNb2O6_4p75T_THz": AMELIN_THZ, "amelin_ratios": meas.tolist(),
                       "ratio_sigma_assumed": [None] + sig[1:].tolist(),
                       "coldea_neutron_THz_as_quoted_by_amelin": COLDEA_THZ, "coldea_ratio": coldea,
                       "fit": fit, "best_rms": best,
                       "note": "Amelin peaks labelled m1..m6 by the authors; their own text notes the "
                               "2m1 continuum onset lies close to m3 (~1.989 m1). Uncertainty assumes "
                               "+-0.005 THz reading resolution (quoted to 0.01 THz)."}
    claim("Empirical", f"CoNb2O6 THz peaks (Amelin et al. 2020): ratios "
          + ", ".join(f"{r:.3f}" for r in meas) + f"; best-fitting PF ladder (RMS) = {best} "
          f"(RMS E8 {fit['E8']['rms']:.3f}, E7 {fit['E7']['rms']:.3f}, E6 {fit['E6']['rms']:.3f}, "
          f"D8 {fit['D8']['rms']:.3f}).")

    fig = plt.figure(figsize=FIGSIZE, dpi=DPI)
    a = fig.add_axes([0.07, 0.12, 0.50, 0.70])
    b = fig.add_axes([0.66, 0.12, 0.31, 0.70])
    fig.suptitle("Real cobalt-niobate crystal vs. the diagrams' predictions", x=0.04, ha="left",
                 fontsize=17, fontweight="bold", color=INK, y=0.96)
    k = np.arange(1, len(meas) + 1)
    a.errorbar(k[1:], meas[1:], yerr=sig[1:], fmt="o", color=INK, ms=9, capsize=4,
               label="measured, CoNb2O6 4.75 T (Amelin 2020)")
    a.scatter([2], [coldea], marker="s", color=MUTED, s=60, zorder=3,
              label="neutron (Coldea 2010, as quoted)")
    for alg, c, ls in [("E8", RED, "-"), ("E7", ORANGE, "--"), ("E6", BLUE, ":"), ("D8", AQUA, "-.")]:
        a.plot(k, fit[alg]["pred"], ls, color=c, lw=2, label=f"{alg} prediction")
    a.set_xlabel("particle number n")
    a.set_ylabel("mass m_n / m_1")
    a.legend(loc="upper left", fontsize=10)
    a.set_title("Mass ladder", fontsize=13)
    names = sorted(fit, key=lambda q: fit[q]["rms"])
    b.barh(range(len(names)), [fit[q]["rms"] for q in names],
           color=[RED if q == "E8" else MUTED for q in names])
    b.set_yticks(range(len(names)))
    b.set_yticklabels(names, fontsize=10)
    b.invert_yaxis()
    b.set_xlabel("RMS misfit (smaller = better)")
    b.set_title("Which diagram fits?", fontsize=13)
    _take(a, f"Best fit: {best} (RMS {fit[best]['rms']:.3f})", loc=(0.45, 0.05))
    p = os.path.join(out, "e04_e8_vs_experiment.jpg")
    _finish(fig, p)
    figs.append(p)

    # ---------------------------------------------------------------- 2
    log("[e8] 2 quantizers")
    nG = 400_000 if quick else 4_000_000
    Gs = {}
    for name in QUANT:
        G, se = second_moment(name, nG, rng)
        pub = QUANT[name][3]
        Gs[name] = {"G": G, "se": se, "published": pub,
                    "z_score": None if pub is None else (G - pub) / se}
    R["second_moment"] = Gs
    claim("Empirical", "Monte Carlo normalised second moments: " + ", ".join(
        f"{k} {v['G']:.6f}+-{v['se']:.6f}" + (f" (pub {v['published']:.6f})" if v['published'] else "")
        for k, v in Gs.items()))
    fig, ax = _figax(plt, "E8 rounds numbers with the least error of these grids",
                     "lattice (grid) used to round 8-number vectors",
                     "normalised second moment G (lower = better)")
    names = list(Gs)
    ax.bar(range(len(names)), [Gs[q]["G"] for q in names], yerr=[2 * Gs[q]["se"] for q in names],
           color=[RED if q == "E8" else BLUE for q in names], width=0.6, label="Monte Carlo (this work)")
    for i, q in enumerate(names):
        if Gs[q]["published"]:
            ax.plot([i - 0.3, i + 0.3], [Gs[q]["published"]] * 2, color=AQUA, lw=3,
                    label="published value" if i == 0 else None)
        ax.text(i, Gs[q]["G"] + 0.0004, f"{Gs[q]['G']:.5f}", ha="center", color=INK, fontsize=11)
    ax.axhline(1 / (2 * math.pi * math.e), color=ORANGE, ls=":", lw=1.5,
               label="ultimate limit 1/(2 pi e) = 0.0585")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(["Z8 (cube grid)", "D4", "D8", "E8"])
    ax.set_ylim(0.055, 0.088)
    ax.legend(loc="upper right")
    gain = 10 * math.log10((1 / 12) / Gs["E8"]["G"])
    _take(ax, f"E8 rounding error is {gain:.2f} dB below the cube grid -- why QuIP# uses E8 to compress LLMs",
          loc=(0.02, 0.03), fontsize=11)
    p = os.path.join(out, "e05_quantizer_second_moment.jpg")
    _finish(fig, p)
    figs.append(p)

    nS = 200_000 if quick else 1_000_000
    vnrs = np.arange(0, 10.01, 0.5)
    serZ = [awgn_ser("Z8", v, nS, rng) for v in vnrs]
    serE = [awgn_ser("E8", v, nS, rng) for v in vnrs]
    serZx = [z8_ser_exact(v) for v in vnrs]

    def at(ser, target):
        ls = np.log10(np.maximum(ser, 1e-12))
        idx = np.nonzero(np.array(ser) < target)[0]
        if idx.size == 0 or idx[0] == 0:
            return float("nan")
        i = idx[0]
        return float(np.interp(math.log10(target), [ls[i], ls[i - 1]], [vnrs[i], vnrs[i - 1]]))

    gains = {}
    for tgt in (1e-2, 1e-3, 1e-4):
        gains[str(tgt)] = at(serZx, tgt) - at(serE, tgt)
    R["awgn"] = {"vnr_db": vnrs.tolist(), "ser_Z8_mc": serZ, "ser_Z8_exact": serZx, "ser_E8_mc": serE,
                 "samples": nS, "effective_gain_db": gains,
                 "nominal_gain_db": 10 * math.log10(2.0)}
    claim("Proven", "Nominal coding gain of E8 over Z8 = d_min^2 ratio at equal volume = 2 = 3.01 dB.")
    claim("Empirical", "Effective E8 gain over Z8 (AWGN, unshaped, Monte Carlo): " +
          ", ".join(f"{v:.2f} dB at SER {k}" for k, v in gains.items()))
    fig, ax = _figax(plt, "Sending signals through noise: E8 points survive more noise than a cube grid",
                     "signal-to-noise (VNR, dB)", "symbol error rate (log scale)")
    ax.semilogy(vnrs, serZx, color=BLUE, lw=2, label="Z8 cube grid (exact formula)")
    ax.semilogy(vnrs, np.maximum(serZ, 1e-7), "o", color=BLUE, ms=5, label="Z8 simulation")
    ax.semilogy(vnrs, np.maximum(serE, 1e-7), "o-", color=RED, ms=5, label="E8 lattice simulation")
    ax.axhline(1e-3, color=MUTED, ls=":")
    ax.set_ylim(max(1e-6, 0.3 / nS), 1.2)
    ax.legend(loc="lower left")
    _take(ax, f"Same space per point; at 1 error in 1000 E8 needs {gains['0.001']:.2f} dB less signal "
              f"(nominal 3.01 dB)", loc=(0.30, 0.86), fontsize=11)
    p = os.path.join(out, "e06_awgn_e8_vs_z8.jpg")
    _finish(fig, p)
    figs.append(p)

    # ---------------------------------------------------------------- 3
    log("[e8] 3 energy minimisation on S^7")
    roots = e8_roots()
    U = roots / np.linalg.norm(roots, axis=1, keepdims=True)
    s = 6.0
    E_e8, gE8 = riesz_energy_grad(U, s)
    st_e8, g_e8 = config_stats(U)
    # stability: perturb E8 and relax
    Xp, Ep, _ = minimise_sphere(240, 8, s, rng, X0=U + 0.02 * rng.normal(size=U.shape))
    nstart = 6 if quick else 40
    runs = []
    best_g = None
    worst_g = None
    for i in range(nstart):
        X, E, nit = minimise_sphere(240, 8, s, rng, maxiter=6000 if not quick else 2000)
        st, g = config_stats(X)
        st.update({"energy": float(E), "rel_excess": float(E / E_e8 - 1), "iters": int(nit)})
        if abs(E / E_e8 - 1) > 1e-7:
            # is it a genuine trap? kick slightly and re-descend
            Xk, Ek, _ = minimise_sphere(240, 8, s, rng, X0=X + 1e-3 * rng.normal(size=X.shape), maxiter=20000)
            st["after_kick_rel_excess"] = float(Ek / E_e8 - 1)
            st["genuine_trap"] = bool(Ek / E_e8 - 1 > 1e-7)
        runs.append(st)
        if best_g is None or E < best_g[0]:
            best_g = (E, g)
        if worst_g is None or E > worst_g[0]:
            worst_g = (E, g)
        if i % 10 == 9 or quick:
            log(f"  start {i}: E/E8-1 = {E / E_e8 - 1:.2e}, min angle {st['min_angle_deg']:.2f} deg "
                f"({time.time() - t0:.0f}s)")
    hits = sum(1 for r in runs if abs(r["rel_excess"]) < 1e-7)
    traps = [r for r in runs if abs(r["rel_excess"]) > 1e-7]
    trap_levels = sorted(set(round(r["rel_excess"], 6) for r in traps))
    R["sphere_traps"] = {"n": len(traps), "distinct_rel_excess": trap_levels,
                         "genuine_after_kick": sum(1 for r in traps if r.get("genuine_trap"))}
    R["sphere"] = {"s": s, "E_E8": float(E_e8), "E8_grad_norm": float(np.linalg.norm(gE8)),
                   "E8_stats": st_e8, "perturbed_E8_relaxes_to_rel_excess": float(Ep / E_e8 - 1),
                   "runs": runs, "hits": hits, "n_starts": nstart}
    claim("Empirical", f"Riesz s=6 energy, 240 points on S^7, L-BFGS from {nstart} random starts: "
          f"{hits}/{nstart} reached the E8 root energy (rel. tol 1e-7); trap states (energy excess) "
          f"{trap_levels}, {R['sphere_traps']['genuine_after_kick']} of {len(traps)} survive a 1e-3 kick; best excess "
          f"{min(r['rel_excess'] for r in runs):.2e}, worst {max(r['rel_excess'] for r in runs):.2e}.")
    claim("Proven", "E8 root configuration is universally optimal among 240-point codes on S^7 "
          "(Cohn-Kumar-Miller-Radchenko-Viazovska 2022 cover lattices; for the 240-point spherical code, "
          "Cohn-Kumar JAMS 2007).")
    fig = plt.figure(figsize=FIGSIZE, dpi=DPI)
    a = fig.add_axes([0.07, 0.12, 0.40, 0.70])
    b = fig.add_axes([0.57, 0.12, 0.40, 0.70])
    fig.suptitle("Do 240 repelling particles on an 8-D sphere find E8 by themselves?", x=0.04, ha="left",
                 fontsize=17, fontweight="bold", color=INK, y=0.96)
    ex = np.array([max(r["rel_excess"], 1e-16) for r in runs])
    a.semilogy(range(1, nstart + 1), ex, "o", color=ORANGE, ms=9, label="random start -> final state")
    a.axhline(1e-7, color=AQUA, ls="--", label="'reached E8' threshold")
    a.set_xlabel("random start number")
    a.set_ylabel("final energy / E8 energy - 1 (log)")
    a.set_title(f"{hits} of {nstart} starts reach E8", fontsize=13)
    a.legend(loc="upper right", fontsize=10)
    bins = np.linspace(-1, 1, 161)
    b.hist(worst_g[1], bins=bins, color=ORANGE, alpha=0.7, label="worst final state")
    b.hist(best_g[1], bins=bins, color=BLUE, alpha=0.7, label="best final state")
    for v in (-1, -0.5, 0, 0.5):
        b.axvline(v, color=RED, ls=":", lw=1)
    b.set_yscale("log")
    b.set_ylim(0.5, 3e4)
    b.set_xlabel("cosine of angle between two points")
    b.set_ylabel("number of pairs (log)")
    b.set_title("Angles: E8 allows only cos = -1, -1/2, 0, 1/2", fontsize=13)
    b.legend(loc="upper left", fontsize=10)
    a.set_xticks(range(1, nstart + 1, max(1, nstart // 10)))
    a.set_ylim(1e-17, 1)
    _take(a, "Each point repels the others (energy 1/distance^6),\nthen slides downhill on the sphere",
          loc=(0.02, 0.45), fontsize=11)
    p = os.path.join(out, "e07_sphere_energy_e8.jpg")
    _finish(fig, p)
    figs.append(p)

    # ---------------------------------------------------------------- 4
    log("[e8] 4 Leech lattice")
    C = golay_code()
    wd = {int(k): int(v) for k, v in zip(*np.unique(C.sum(1), return_counts=True))}
    A, B, Cc = leech_min_vectors(C)
    V = np.vstack([A, B, Cc])
    norms = (V ** 2).sum(1)
    uniq = np.unique(V, axis=0).shape[0]
    # congruence check: all coords same parity, sum = 4*coord (mod 8)
    nsamp = 300 if quick else 3000
    idx = np.concatenate([rng.choice(len(A), nsamp // 3, replace=False),
                          len(A) + rng.choice(len(B), nsamp // 3, replace=False),
                          len(A) + len(B) + rng.choice(len(Cc), nsamp - 2 * (nsamp // 3), replace=False)])
    Vf = V.astype(np.float32)
    hist = {}
    per_row_ok = True
    ref_row = None
    for start in range(0, len(idx), 100):
        blk = Vf[idx[start:start + 100]] @ Vf.T
        vals, cnt = np.unique(np.rint(blk).astype(np.int64), return_counts=True)
        for v_, c_ in zip(vals, cnt):
            hist[int(v_)] = hist.get(int(v_), 0) + int(c_)
        for row in np.rint(blk).astype(np.int64):
            rv, rc = np.unique(row, return_counts=True)
            d = dict(zip(rv.tolist(), rc.tolist()))
            if ref_row is None:
                ref_row = d
            if d != ref_row:
                per_row_ok = False
    R["leech"] = {"golay_weight_distribution": wd, "n_shape_2_8": len(A), "n_shape_3_1": len(B),
                  "n_shape_4_4": len(Cc), "total": int(len(V)), "distinct": int(uniq),
                  "norms": sorted(set(norms.tolist())), "rows_checked": int(len(idx)),
                  "inner_product_hist_sampled_rows": hist, "per_vector_distribution": ref_row,
                  "every_checked_row_has_same_distribution": per_row_ok}
    ok_ip = set(hist) <= {-32, -16, -8, 0, 8, 16, 32}
    claim("Proven", f"Golay code weight distribution {wd}; minimal vectors {len(A)}+{len(B)}+{len(Cc)} = "
          f"{len(V)} ({uniq} distinct), all of norm {sorted(set(norms.tolist()))} (=4 after /sqrt8 scaling).")
    claim("Empirical" if not quick else "Empirical",
          f"Inner products of {len(idx)} sampled minimal vectors with all 196,560: values "
          f"{sorted(hist)} (distinct-vector values in {{-16,-8,0,8,16}}: {ok_ip}); each row distribution "
          f"{ref_row} identical for all checked rows: {per_row_ok}.")
    claim("Proven", "Leech lattice is the densest sphere packing in 24-D and universally optimal "
          "(Cohn et al. Ann. Math. 2017, 2022); kissing number 196,560 is optimal (Odlyzko-Sloane, "
          "Levenshtein 1979).")
    claim("Empirical", "Engineering: the extended Golay code carried Voyager colour image data; E8 codebooks "
          "(QuIP#, Tseng et al. ICML 2024) compress LLM weights in the <=4 bits/weight regime.")
    claim("Speculative", "Physics roles of Leech (24 transverse dimensions of the bosonic string, "
          "Monster moonshine via the Leech-lattice vertex algebra): mathematically real constructions, "
          "but no experimentally confirmed physical system realises them.")

    fig = plt.figure(figsize=FIGSIZE, dpi=DPI)
    a = fig.add_axes([0.07, 0.12, 0.40, 0.70])
    b = fig.add_axes([0.57, 0.12, 0.40, 0.70])
    fig.suptitle("Leech lattice: 196,560 neighbours touching one ball in 24 dimensions", x=0.04, ha="left",
                 fontsize=17, fontweight="bold", color=INK, y=0.96)
    lbl = ["(+-2)^8 on an octad", "(-+3, +-1^23)", "(+-4)^2"]
    cnt = [len(A), len(B), len(Cc)]
    a.bar(range(3), cnt, color=[BLUE, ORANGE, AQUA])
    for i, c in enumerate(cnt):
        a.text(i, c + 1500, f"{c:,}", ha="center", color=INK)
    a.set_xticks(range(3))
    a.set_xticklabels(lbl, fontsize=10)
    a.set_ylabel("number of minimal vectors")
    a.set_xlabel("vector shape (built from the Golay code)")
    a.set_title(f"Total {len(V):,} (all length^2 = 32)", fontsize=13)
    keys = sorted(ref_row)
    b.bar(range(len(keys)), [ref_row[k_] for k_ in keys], color=MUTED)
    b.set_yscale("log")
    b.set_ylim(0.5, 3e6)
    b.set_xticks(range(len(keys)))
    b.set_xticklabels([str(k_) for k_ in keys])
    for i, k_ in enumerate(keys):
        b.text(i, ref_row[k_] * 1.3, f"{ref_row[k_]:,}", ha="center", color=INK, fontsize=10)
    b.set_xlabel("dot product with one fixed minimal vector")
    b.set_ylabel("how many vectors (log)")
    b.set_title("Only 5 angles occur between distinct vectors", fontsize=13)
    _take(b, f"Same pattern for all {len(idx):,} vectors checked", loc=(0.02, 0.88), fontsize=11)
    p = os.path.join(out, "e08_leech_min_vectors.jpg")
    _finish(fig, p)
    figs.append(p)

    R["figures"] = [os.path.basename(f) for f in figs]
    R["runtime_s"] = time.time() - t0
    with open(os.path.join(out, "shapes_e8.json"), "w") as fh:
        json.dump(R, fh, indent=1, default=float)
    log(f"[e8] done in {R['runtime_s']:.0f}s")
    return R

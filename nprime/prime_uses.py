"""Phase 7, part B: where primes do real physical work.

Phase 7 part A (nature.py) asks whether nature generates the primes. Part B
asks the reverse question nihal raised: where does a system become better
*because* it is built from primes, and by how much, measured against
non-prime alternatives of the same size and cost.

  X7  Prime-built networks    LPS Ramanujan graphs X^{p,q} (Lubotzky-Phillips-
                              Sarnak 1988; Margulis 1988): built from the
                              quaternions of norm p, acting on PSL/PGL(2, q).
                              Stability, synchronisability, robustness and
                              path length vs a random regular graph, a crystal
                              lattice, a small-world graph, a scale-free graph
                              and a cosmic-web proxy (random geometric graph).
  X8  Neural connectivity      a deep sparse network whose layer wiring is the
                              prime graph vs random, ring-local and crystal
                              wiring: does the signal get from input to output?
  X9  Acoustic diffuser        Schroeder's quadratic-residue diffuser (1975):
                              well depths n^2 mod p. Prime p spreads sound
                              evenly; composite N does not (Gauss sums).
  X10 Coded-aperture camera    MURA masks (Gottesman & Fenimore 1989) used in
                              X-ray / gamma-ray telescopes: prime size gives a
                              perfect point-spread function.

``nprime primeuses --out DIR`` writes figures n09-n12 and ``uses.json``.
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components, shortest_path

# --------------------------------------------------------------------------
# graphs
# --------------------------------------------------------------------------


def _sqrt_minus_one(q):
    for x in range(2, q):
        if (x * x + 1) % q == 0:
            return x
    raise ValueError("q must be 1 mod 4")


def _four_squares(p):
    """Solutions of a0^2+a1^2+a2^2+a3^2 = p, a0 > 0 odd, a1..a3 even (p = 1 mod 4).
    Jacobi: there are exactly p + 1."""
    out = []
    r = int(math.isqrt(p))
    for a0 in range(1, r + 1, 2):
        for a1 in range(-r, r + 1):
            for a2 in range(-r, r + 1):
                for a3 in range(-r, r + 1):
                    if a1 % 2 or a2 % 2 or a3 % 2:
                        continue
                    if a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3 == p:
                        out.append((a0, a1, a2, a3))
    return out


def _canon(m, q):
    """Projective class of a 2x2 matrix mod q: scale so the first nonzero entry is 1."""
    a, b, c, d = m
    for v in (a, b, c, d):
        if v % q:
            inv = pow(v, q - 2, q)
            return (a * inv % q, b * inv % q, c * inv % q, d * inv % q)
    raise ValueError


def lps_graph(p, q):
    """Adjacency (CSR) of the LPS Ramanujan graph X^{p,q}, built by BFS from the
    identity in PGL(2, q). Returns (A, info). (p+1)-regular; every nontrivial
    adjacency eigenvalue has |lambda| <= 2 sqrt(p) (proved by LPS via Deligne)."""
    i = _sqrt_minus_one(q)
    sols = _four_squares(p)
    assert len(sols) == p + 1, (p, len(sols))
    gens = [_canon(((a0 + i * a1) % q, (a2 + i * a3) % q, (-a2 + i * a3) % q, (a0 - i * a1) % q), q)
            for a0, a1, a2, a3 in sols]
    idx = {}
    start = _canon((1, 0, 0, 1), q)
    idx[start] = 0
    order = [start]
    rows, cols = [], []
    head = 0
    while head < len(order):
        a, b, c, d = order[head]
        u = idx[order[head]]
        head += 1
        for e, f, g, h in gens:
            m = _canon((a * e + b * g, a * f + b * h, c * e + d * g, c * f + d * h), q)
            v = idx.get(m)
            if v is None:
                v = len(order)
                idx[m] = v
                order.append(m)
            rows.append(u)
            cols.append(v)
    n = len(order)
    A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    A = ((A + A.T) > 0).astype(float)
    legendre = pow(p, (q - 1) // 2, q)
    return A.tocsr(), dict(p=p, q=q, n=n, degree=p + 1, group="PSL(2,q)" if legendre == 1 else "PGL(2,q) (bipartite)",
                            ramanujan_bound=2 * math.sqrt(p))


def random_regular(n, d, seed=0):
    """Union of d/2 random permutations (the model in Friedman's theorem)."""
    rng = np.random.default_rng(seed)
    r, c = [], []
    for _ in range(d // 2):
        pi = rng.permutation(n)
        r.append(np.arange(n))
        c.append(pi)
    r = np.concatenate(r)
    c = np.concatenate(c)
    A = sp.csr_matrix((np.ones(r.size), (r, c)), shape=(n, n))
    A = A + A.T
    A.setdiag(0)
    A.eliminate_zeros()
    A.data[:] = 1.0
    return A.tocsr()


def ring_lattice(n, d, beta=0.0, seed=0):
    """Watts-Strogatz: ring with d/2 neighbours each side; rewire each edge with prob beta."""
    rng = np.random.default_rng(seed)
    r, c = [], []
    for k in range(1, d // 2 + 1):
        src = np.arange(n)
        dst = (src + k) % n
        if beta > 0:
            m = rng.random(n) < beta
            dst = dst.copy()
            dst[m] = rng.integers(0, n, m.sum())
        r.append(src)
        c.append(dst)
    r = np.concatenate(r)
    c = np.concatenate(c)
    A = sp.csr_matrix((np.ones(r.size), (r, c)), shape=(n, n))
    A = A + A.T
    A.setdiag(0)
    A.eliminate_zeros()
    A.data[:] = 1.0
    return A.tocsr()


def cubic_lattice(L):
    """Periodic simple-cubic crystal L^3 (degree 6)."""
    n = L ** 3
    idx = np.arange(n).reshape(L, L, L)
    r, c = [], []
    for ax in range(3):
        r.append(idx.ravel())
        c.append(np.roll(idx, -1, axis=ax).ravel())
    r = np.concatenate(r)
    c = np.concatenate(c)
    A = sp.csr_matrix((np.ones(r.size), (r, c)), shape=(n, n))
    A = A + A.T
    A.data[:] = 1.0
    return A.tocsr()


def scale_free(n, m, seed=0):
    """Barabasi-Albert preferential attachment, m links per new node."""
    rng = np.random.default_rng(seed)
    targets = list(range(m))
    rep = []
    r, c = [], []
    for v in range(m, n):
        chosen = set()
        while len(chosen) < m:
            chosen.add(rep[rng.integers(len(rep))] if rep else targets[rng.integers(len(targets))])
        for t in chosen:
            r.append(v)
            c.append(t)
            rep.extend([v, t])
    A = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
    A = A + A.T
    A.data[:] = 1.0
    return A.tocsr()


def geometric_web(n, d, seed=0):
    """Cosmic-web proxy: points with clustered positions (Gaussian blobs along
    random filaments) in a unit periodic box, linked within the radius that
    gives mean degree d. Not a cosmological simulation; a stand-in for a
    spatial, filamentary network."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    nf = 60
    a = rng.random((nf, 3))
    b = a + rng.normal(0, 0.25, (nf, 3))
    t = rng.random(n)
    f = rng.integers(0, nf, n)
    pts = (a[f] + t[:, None] * (b[f] - a[f]) + rng.normal(0, 0.012, (n, 3))) % 1.0
    tree = cKDTree(pts, boxsize=1.0)
    lo, hi = 1e-4, 0.3
    for _ in range(40):
        rad = (lo + hi) / 2
        k = tree.count_neighbors(tree, rad) - n
        if k / n > d:
            hi = rad
        else:
            lo = rad
    pairs = tree.query_pairs(rad, output_type="ndarray")
    A = sp.csr_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    A = A + A.T
    A.data[:] = 1.0
    return A.tocsr()


def graph_metrics(A, name, seed=0, sources=150, ramanujan=None):
    from scipy.sparse.linalg import eigsh
    n = A.shape[0]
    deg = np.asarray(A.sum(axis=1)).ravel()
    ncomp, lab = connected_components(A, directed=False)
    giant = np.bincount(lab).max() / n
    # normalised Laplacian spectrum ends (on the giant component)
    keep = np.flatnonzero(lab == np.bincount(lab).argmax())
    B = A[keep][:, keep]
    dg = np.asarray(B.sum(axis=1)).ravel()
    Dm = sp.diags(1 / np.sqrt(dg))
    S = Dm @ B @ Dm
    top = eigsh(S, k=3, which="LA", return_eigenvectors=False, tol=1e-8, maxiter=20000)
    bot = eigsh(S, k=2, which="SA", return_eigenvectors=False, tol=1e-8, maxiter=20000)
    top = np.sort(top)[::-1]
    mu2 = 1 - top[1]            # spectral gap of the normalised Laplacian
    mumax = 1 - bot.min()
    lam_nontriv = max(top[1], abs(bot.min()) if bot.min() > -1 + 1e-6 else top[1])
    rng = np.random.default_rng(seed)
    src = rng.choice(keep, min(sources, keep.size), replace=False)
    Dist = shortest_path(A, unweighted=True, indices=src, directed=False)
    fin = Dist[np.isfinite(Dist) & (Dist > 0)]
    # robustness: giant component after removing a fraction f of nodes
    fs = np.linspace(0, 0.9, 19)
    rand_curve, att_curve = [], []
    order_r = rng.permutation(n)
    order_a = np.argsort(-deg + rng.random(n) * 1e-3)
    for order, curve in ((order_r, rand_curve), (order_a, att_curve)):
        for f in fs:
            alive = np.ones(n, bool)
            alive[order[:int(f * n)]] = False
            ids = np.flatnonzero(alive)
            if ids.size == 0:
                curve.append(0.0)
                continue
            _, l2 = connected_components(A[ids][:, ids], directed=False)
            curve.append(float(np.bincount(l2).max() / n))
    return dict(name=name, n=int(n), edges=int(A.nnz // 2), mean_degree=float(deg.mean()), max_degree=int(deg.max()),
                giant=float(giant), spectral_gap=float(mu2), eigenratio=float(mumax / mu2),
                second_eig_scaled=float(lam_nontriv * deg.mean()), ramanujan_bound=ramanujan,
                mean_path=float(fin.mean()), diameter_est=int(fin.max()),
                relaxation_time=float(1 / mu2), robustness_random=float(np.mean(rand_curve)),
                robustness_attack=float(np.mean(att_curve)), fs=fs.tolist(), curve_random=rand_curve,
                curve_attack=att_curve)


def x7_networks(p=5, q=29, quick=False):
    if quick:
        p, q = 5, 13
    A, info = lps_graph(p, q)
    n, d = info["n"], info["degree"]
    L = round(n ** (1 / 3))
    graphs = [
        (f"LPS prime graph X^({p},{q})", A),
        ("random 6-regular", random_regular(n, d, 1)),
        (f"crystal (cubic lattice {L}³)", cubic_lattice(L)),
        ("small-world (ring, 10% rewired)", ring_lattice(n, d, 0.1, 2)),
        ("scale-free (Barabási–Albert)", scale_free(n, d // 2, 3)),
        ("cosmic-web proxy (filaments)", geometric_web(n, d, 4)),
    ]
    rows = []
    for name, G in graphs:
        t = time.time()
        rows.append(graph_metrics(G, name, ramanujan=info["ramanujan_bound"] if name.startswith("LPS") else None))
        print(f"  X7 {name}: gap {rows[-1]['spectral_gap']:.4f} path {rows[-1]['mean_path']:.2f} [{time.time() - t:.1f}s]")
    # exact adjacency spectrum of the prime graph vs a random regular graph (dense eig, small sizes only)
    spec = {}
    A2, info2 = lps_graph(5, 13)
    for name, G in (("LPS X^(5,13)", A2), ("random 6-regular", random_regular(A2.shape[0], 6, 5))):
        ev = np.linalg.eigvalsh(G.toarray())
        spec[name] = ev.tolist()
    return dict(info=info, rows=rows, spectra=spec, spectra_info=info2)


# --------------------------------------------------------------------------
# X8. Neural connectivity: does the signal cross a deep sparse network?
# --------------------------------------------------------------------------


def _edges(A):
    A = A.tocoo()
    n = A.shape[0]
    r = np.concatenate([A.row, np.arange(n)])
    c = np.concatenate([A.col, np.arange(n)])
    return r, c


def _far_set(A, src, k):
    D = shortest_path(A, unweighted=True, indices=src, directed=False).min(axis=0)
    D[~np.isfinite(D)] = 1e9
    order = np.argsort(-D, kind="stable")
    return order[:k], float(np.median(D[order[:k]]))


def train_sparse_net(A, depth, X, y, Xt, yt, epochs=40, seed=0, lr=0.01):
    """Input pixels feed nodes 0..63; `depth` sparse tanh layers wired by A
    (plus self loops); a linear read-out sees only the 64 nodes farthest (in
    the graph) from the inputs. Adam, cross-entropy."""
    rng = np.random.default_rng(seed)
    n = A.shape[0]
    r, c = _edges(A)
    deg = np.bincount(r, minlength=n)
    inp = np.arange(64)
    out, far = _far_set(A, inp, 64)
    W = [rng.standard_normal(r.size) * (1.5 / np.sqrt(deg[r])) for _ in range(depth)]
    V = rng.standard_normal((64, 10)) * 0.1
    bV = np.zeros(10)
    params = W + [V, bV]
    m1 = [np.zeros_like(p) for p in params]
    m2 = [np.zeros_like(p) for p in params]
    step = 0

    def fwd(Xb):
        h = np.zeros((Xb.shape[0], n))
        h[:, inp] = Xb
        hs = [h]
        for w in W:
            M = sp.csr_matrix((w, (r, c)), shape=(n, n))
            h = np.tanh((M @ h.T).T)
            hs.append(h)
        logits = hs[-1][:, out] @ V + bV
        return hs, logits

    for ep in range(epochs):
        perm = rng.permutation(X.shape[0])
        for i in range(0, X.shape[0], 64):
            b = perm[i:i + 64]
            hs, lg = fwd(X[b])
            pr = np.exp(lg - lg.max(1, keepdims=True))
            pr /= pr.sum(1, keepdims=True)
            g = pr.copy()
            g[np.arange(b.size), y[b]] -= 1
            g /= b.size
            gV = hs[-1][:, out].T @ g
            gb = g.sum(0)
            dh = np.zeros_like(hs[-1])
            dh[:, out] = g @ V.T
            gW = [None] * depth
            for L in range(depth - 1, -1, -1):
                dz = dh * (1 - hs[L + 1] ** 2)
                gW[L] = np.einsum("bi,bi->i", dz[:, r], hs[L][:, c])
                M = sp.csr_matrix((W[L], (r, c)), shape=(n, n))
                dh = (M.T @ dz.T).T
            grads = gW + [gV, gb]
            step += 1
            for j, (p_, g_) in enumerate(zip(params, grads)):
                m1[j] = 0.9 * m1[j] + 0.1 * g_
                m2[j] = 0.999 * m2[j] + 0.001 * g_ * g_
                p_ -= lr * (m1[j] / (1 - 0.9 ** step)) / (np.sqrt(m2[j] / (1 - 0.999 ** step)) + 1e-8)
    _, lg = fwd(Xt)
    return float(np.mean(lg.argmax(1) == yt)), far


def x8_neural(quick=False):
    from sklearn.datasets import load_digits
    dg = load_digits()
    X = dg.data / 16.0
    y = dg.target
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(y))
    tr, te = perm[:1300], perm[1300:]
    A, info = lps_graph(5, 13)
    n = A.shape[0]
    nets = [("LPS prime graph X^(5,13)", A), ("random 6-regular", random_regular(n, 6, 1)),
            ("small-world (ring, 10% rewired)", ring_lattice(n, 6, 0.1, 2)),
            ("crystal / local (ring lattice)", ring_lattice(n, 6, 0.0))]
    depths = (1, 2, 3, 4, 6, 8) if not quick else (2, 4)
    res = {}
    for name, G in nets:
        row = {}
        for L in depths:
            acc, far = train_sparse_net(G, L, X[tr], y[tr], X[te], y[te], epochs=12 if quick else 30)
            row[L] = acc
        res[name] = dict(acc={str(k): v for k, v in row.items()}, readout_distance=far)
        print(f"  X8 {name}: " + ", ".join(f"L{k}={v:.2f}" for k, v in row.items()) + f"  (read-out {far:.0f} hops away)")
    return dict(rows=res, depths=list(depths), nodes=int(n), test=int(te.size))


# --------------------------------------------------------------------------
# X9. Schroeder quadratic-residue diffuser
# --------------------------------------------------------------------------


def diffuser_lobes(N, seqfun, harmonic=1):
    """Energy in each diffraction lobe of a periodic diffuser with N wells,
    well depth s_n / (2N) wavelengths at the design frequency. Lobe m energy =
    |(1/N) sum_n exp(-2 pi i (harmonic * s_n + m n) / N)|^2 (Fraunhofer, periodic)."""
    s = np.array([seqfun(k, N) for k in range(N)], float)
    m = np.arange(N)
    E = np.abs(np.exp(-2j * np.pi * (harmonic * s[None, :] + m[:, None] * np.arange(N)[None, :]) / N).mean(axis=1)) ** 2
    return E


def diffusion_coeff(E):
    E = np.asarray(E, float)
    return float((E.sum() ** 2 - (E ** 2).sum()) / ((E.size - 1) * (E ** 2).sum()))


def x9_diffuser():
    qr = lambda n, N: (n * n) % N
    rows = []
    for N in range(5, 32):
        isprime = all(N % k for k in range(2, int(N ** 0.5) + 1))
        d = [diffusion_coeff(diffuser_lobes(N, qr, h)) for h in range(1, N)]
        d2 = [diffusion_coeff(diffuser_lobes(N, qr, h)) for h in range(1, 2 * N)]
        collapsed = [h for h, v in zip(range(1, 2 * N), d2) if v < 0.05]
        rng = np.random.default_rng(N)
        rnd = [np.mean([diffusion_coeff(diffuser_lobes(N, lambda n, N_, s=rng.integers(0, N, N): s[n], h))
                        for _ in range(1)]) for h in range(1, N)]
        rows.append(dict(N=N, prime=isprime, qr_mean=float(np.mean(d)), qr_min=float(np.min(d)),
                         random_mean=float(np.mean(rnd)), collapsed_harmonics=collapsed))
    lobes = {str(N): diffuser_lobes(N, qr).tolist() for N in (13, 12, 16)}
    return dict(rows=rows, lobes=lobes)


# --------------------------------------------------------------------------
# X10. Coded-aperture camera (MURA)
# --------------------------------------------------------------------------


def mura(p):
    """Gottesman-Fenimore MURA of size p x p (p prime, p = 1 mod 4 or 3 mod 4)."""
    C = -np.ones(p)
    for x in range(1, p):
        C[(x * x) % p] = 1
    A = np.zeros((p, p))
    for i in range(p):
        for j in range(p):
            if i == 0:
                A[i, j] = 0
            elif j == 0:
                A[i, j] = 1
            elif C[i] * C[j] == 1:
                A[i, j] = 1
    G = 2 * A - 1
    G[0, 0] = 1
    return A, G


def squares_mask(N):
    """Same recipe with 'squares mod N' for composite N (no residue symmetry)."""
    C = -np.ones(N)
    for x in range(1, N):
        C[(x * x) % N] = 1
    A = np.zeros((N, N))
    A[1:, 0] = 1
    for i in range(1, N):
        for j in range(1, N):
            if C[i] * C[j] == 1:
                A[i, j] = 1
    G = 2 * A - 1
    G[0, 0] = 1
    return A, G


def psf(A, G):
    """Periodic cross-correlation of mask and decoder = system point-spread function."""
    P = np.real(np.fft.ifft2(np.fft.fft2(A) * np.conj(np.fft.fft2(G))))
    return np.roll(np.roll(P, A.shape[0] // 2, 0), A.shape[1] // 2, 1)


def x10_aperture(seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    pics = {}
    for name, (A, G) in (("MURA p = 61 (prime)", mura(61)), ("squares mod 60 (composite)", squares_mask(60)),
                         ("random mask, same open fraction", (None, None))):
        if A is None:
            A0, _ = mura(61)
            A = (rng.random(A0.shape) < A0.mean()).astype(float)
            G = 2 * A - 1
        P = psf(A, G)
        peak = P.max()
        side = np.abs(P[P < peak - 1e-9])
        out[name] = dict(open_fraction=float(A.mean()), peak=float(peak), max_sidelobe=float(side.max()),
                         rms_sidelobe=float(np.sqrt(np.mean(side ** 2))), peak_to_sidelobe=float(peak / max(side.max(), 1e-12)))
        # imaging test: a star field through the mask, with photon noise
        sky = np.zeros(A.shape)
        stars = rng.integers(0, A.shape[0], (12, 2))
        sky[stars[:, 0], stars[:, 1]] = rng.uniform(50, 400, 12)
        det = np.real(np.fft.ifft2(np.fft.fft2(sky) * np.fft.fft2(A)))
        det = rng.poisson(np.maximum(det, 0) + 5).astype(float)
        rec = np.real(np.fft.ifft2(np.fft.fft2(det) * np.conj(np.fft.fft2(G)))) / max(A.sum(), 1)
        rec = rec - np.median(rec)
        bg = rec[sky == 0]
        out[name]["image_snr"] = float(np.mean(rec[sky > 0]) / np.std(bg))
        pics[name] = dict(mask=A, psf=P, rec=rec, sky=sky)
    return out, pics


# --------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------


def _fig_networks(path, x7):
    from .explained import _plt, _finish, BLUE, ORANGE, AQUA, RED, INK, MUTED
    plt = _plt()
    fig, axs = plt.subplots(2, 2, figsize=(15, 11), dpi=100)
    cols = [INK, BLUE, AQUA, ORANGE, RED, MUTED]
    rows = x7["rows"]
    names = [r["name"] for r in rows]
    short = ["LPS prime", "random reg.", "crystal", "small-world", "scale-free", "cosmic-web"]
    ax = axs[0, 0]
    ax.barh(short[::-1], [r["spectral_gap"] for r in rows][::-1], color=cols[::-1])
    ax.set_xlabel("spectral gap of the normalised Laplacian (higher = more stable, faster mixing)")
    ax.set_title("Stability: how fast any disturbance spreads out", pad=8, fontsize=13)
    ax = axs[0, 1]
    ax.barh(short[::-1], [r["eigenratio"] for r in rows][::-1], color=cols[::-1])
    ax.set_xscale("log")
    ax.set_xlabel("eigenratio μmax/μ2 (lower = easier to synchronise; log)")
    ax.set_title("Synchronisability of coupled oscillators", pad=8, fontsize=13)
    ax = axs[1, 0]
    for r, col, s in zip(rows, cols, short):
        ax.plot(r["fs"], r["curve_attack"], color=col, lw=2.2, label=s)
        ax.plot(r["fs"], r["curve_random"], color=col, lw=1.0, ls=":")
    ax.set_xlabel("fraction of nodes removed")
    ax.set_ylabel("largest connected piece (share of all nodes)")
    ax.set_title("Robustness (solid: attack on hubs; dotted: random)", pad=8, fontsize=13)
    ax.legend(fontsize=10)
    ax = axs[1, 1]
    for name, col in zip(x7["spectra"], (INK, BLUE)):
        ev = np.array(x7["spectra"][name])
        ev = ev[np.abs(ev) < 5.999]
        ax.hist(ev, bins=120, histtype="step", lw=1.8, color=col, label=name, density=True)
    b = 2 * math.sqrt(5)
    ax.axvline(b, color=RED, ls="--")
    ax.axvline(-b, color=RED, ls="--")
    ax.text(b, ax.get_ylim()[1] * 0.9, " Ramanujan\n bound 2√5", color=RED, fontsize=10.5)
    ax.set_xlabel("adjacency eigenvalue (trivial ±6 removed)")
    ax.set_title("Why: prime-graph eigenvalues stay inside 2√p (proved)", pad=8, fontsize=13)
    ax.legend(fontsize=10, loc="upper left")
    fig.suptitle(f"Networks of {x7['info']['n']:,} nodes, about 6 links each: the prime-built graph vs the alternatives",
                 fontsize=15, y=0.995)
    fig.tight_layout()
    return _finish(fig, path)


def _fig_neural(path, x8):
    from .explained import _plt, _finish, BLUE, ORANGE, AQUA, RED, INK, MUTED
    plt = _plt()
    fig, ax = plt.subplots(figsize=(13, 7), dpi=100)
    cols = [INK, BLUE, ORANGE, RED]
    for (name, r), col in zip(x8["rows"].items(), cols):
        d = [int(k) for k in r["acc"]]
        ax.plot(d, list(r["acc"].values()), "o-", color=col, lw=2.4, ms=8,
                label=f"{name}  (read-out nodes {r['readout_distance']:.0f} hops from input)")
    ax.axhline(0.1, color=MUTED, ls="--")
    ax.text(x8["depths"][-1], 0.12, "chance (10%)", color=MUTED, ha="right")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("number of sparse layers (each node: 6 links + itself)")
    ax.set_ylabel("test accuracy, handwritten digits")
    ax.set_title(f"A deep sparse network of {x8['nodes']:,} neurons: the read-out sees only the neurons farthest from the input.\n"
                 "Prime-graph and random wiring carry the signal across; local wiring cannot", pad=10, fontsize=13)
    ax.legend(fontsize=10.5, loc="center right")
    return _finish(fig, path)


def _fig_diffuser(path, x9):
    from .explained import _plt, _finish, BLUE, ORANGE, AQUA, RED, INK, MUTED
    plt = _plt()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(15, 6.8), dpi=100)
    for N, col, lab in (("13", BLUE, "13 wells (prime)"), ("12", RED, "12 wells (composite)"), ("16", ORANGE, "16 wells (composite)")):
        E = np.array(x9["lobes"][N])
        m = np.arange(E.size)
        ax.plot(m / E.size, E * E.size, "o-", color=col, lw=1.6, ms=6, label=lab)
    ax.axhline(1, color=MUTED, ls="--")
    ax.set_xlabel("diffraction lobe (as a fraction of the lobes)")
    ax.set_ylabel("energy in the lobe × number of lobes (1 = perfectly even)")
    ax.set_title("Wells of depth n² mod N: prime N sends equal\nenergy into every lobe (Gauss sum |G| = √N)", pad=10, fontsize=13)
    ax.legend(fontsize=11)
    Ns = np.array([r["N"] for r in x9["rows"]])
    pr = np.array([r["prime"] for r in x9["rows"]])
    qm = np.array([r["qr_min"] for r in x9["rows"]])
    rd = np.array([r["random_mean"] for r in x9["rows"]])
    bx.bar(Ns[pr], qm[pr], color=BLUE, label="quadratic residues, prime N")
    bx.bar(Ns[~pr], qm[~pr], color=RED, label="quadratic residues, composite N")
    bx.plot(Ns, rd, "s", color=MUTED, label="random depths")
    bx.set_xlabel("number of wells N")
    bx.set_ylabel("worst-case diffusion coefficient over harmonics (1 = ideal)")
    bx.set_title("Worst frequency below the critical one:\nprime N never collapses, composite N does", pad=10, fontsize=13)
    bx.set_ylim(0, 1.25)
    bx.legend(fontsize=10.5, loc="upper center", ncol=3)
    return _finish(fig, path)


def _fig_aperture(path, x10, pics):
    from .explained import _plt, _finish, INK, MUTED
    plt = _plt()
    fig, axs = plt.subplots(3, 3, figsize=(13, 13), dpi=100)
    for i, (name, pc) in enumerate(pics.items()):
        r = x10[name]
        axs[i, 0].imshow(pc["mask"], cmap="gray", interpolation="nearest")
        axs[i, 0].set_title(name, fontsize=11.5)
        axs[i, 1].imshow(pc["psf"], cmap="magma", interpolation="nearest")
        pts = "∞ (zero side-lobes)" if r["peak_to_sidelobe"] > 1e6 else f"{r['peak_to_sidelobe']:.1f}"
        axs[i, 1].set_title(f"PSF peak/side-lobe {pts}", fontsize=11.5)
        axs[i, 2].imshow(np.clip(pc["rec"], 0, None), cmap="magma", interpolation="nearest")
        axs[i, 2].set_title(f"12 stars rebuilt: SNR {r['image_snr']:.1f}", fontsize=11.5)
        for a in axs[i]:
            a.set_xticks([])
            a.set_yticks([])
    fig.suptitle("Coded-aperture telescope: a mask built from quadratic residues mod a prime\n"
                 "gives a single clean spike (perfect PSF); composite or random masks leave ghosts", fontsize=14, y=0.995)
    fig.tight_layout()
    return _finish(fig, path)


def run(out="primeuses", quick=False):
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    R = {}
    x7 = x7_networks(quick=quick)
    R["X7"] = x7
    _fig_networks(os.path.join(out, "n09_networks.jpg"), x7)
    print(f"X7 done {time.time() - t0:.0f}s")
    x8 = x8_neural(quick=quick)
    R["X8"] = x8
    _fig_neural(os.path.join(out, "n10_neural.jpg"), x8)
    print(f"X8 done {time.time() - t0:.0f}s")
    x9 = x9_diffuser()
    R["X9"] = x9
    _fig_diffuser(os.path.join(out, "n11_diffuser.jpg"), x9)
    x10, pics = x10_aperture()
    R["X10"] = x10
    _fig_aperture(os.path.join(out, "n12_aperture.jpg"), x10, pics)
    print(f"X9-X10 done {time.time() - t0:.0f}s")
    R["seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(out, "uses.json"), "w") as f:
        json.dump(R, f, indent=1)
    return R

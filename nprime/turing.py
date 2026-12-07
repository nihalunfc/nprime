"""Turing robustness: when does a reaction-diffusion pattern appear, and how robustly?

The robustness problem (Maini et al. 2012; Scholes et al. 2019): classic Turing
instability needs finely tuned kinetics and a large diffusion ratio d = Dv/Du,
yet real tissues pattern reliably.  Three measurements, one yardstick.

  R1  Atlas of random 2- and 3-species kinetics: how often is the deterministic
      Turing condition met, and how often does a *noise-driven* pattern
      (a peak of the linear-noise structure factor at k > 0) appear instead?
      How robust is each to 10 % parameter jitter?
  R2  Onset size.  A Brusselator under intrinsic noise (chemical Langevin
      equation, Omega molecules per site) on a ring or a random network.  The
      twin test of the emergence study: Omega* is the smallest copy number at
      which the pattern amplitude at threshold+eps is 4x that at threshold-eps.
      Prediction from the onset rule N* ~ eps^-(2 beta + gamma) with
      beta = 1/2 and a Brazovskii-type susceptibility: gamma_eff = 1/2 when many
      modes sit in the unstable band (exponent 3/2), gamma = 1 when one mode is
      isolated (exponent 2).
  R3  Spectral law.  The below-threshold variance is a sum over the Laplacian
      spectrum of the domain or network, so Omega*(eps) can be predicted from
      the spectrum alone (no simulation) and compared with R2.

Seeded; the full run takes a few minutes on 4 cores, --quick seconds.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

# --------------------------------------------------------------------------- R1 atlas


def sample_jacobians(n, S, rng, lo=0.1, hi=10.0):
    """Random kinetics: entries log-uniform in [lo, hi] with random signs.

    Self-terms of mobile species are drawn the same way; nothing is tuned."""
    mag = np.exp(rng.uniform(math.log(lo), math.log(hi), size=(S, n, n)))
    sgn = rng.choice([-1.0, 1.0], size=(S, n, n))
    return mag * sgn


def stable_mask(J):
    ev = np.linalg.eigvals(J)
    return ev.real.max(axis=-1) < 0


def qgrid(K=160):
    return np.concatenate([[0.0], np.logspace(-4, 3, K)])


def growth_and_spectrum(J, Dg, q, B=None):
    """For each sample: max growth rate over q>0 and the linear-noise spectrum S_uu(q).

    J: (S,n,n), Dg: (S,n) diffusivities, q: (K,) values of k^2.
    Noise: white, covariance B (identity by default) at every k.
    Returns sigma (S,K) = max Re eig of J - qD, and Suu (S,K) (nan where unstable)."""
    S, n, _ = J.shape
    K = len(q)
    A = J[:, None, :, :] - q[None, :, None, None] * (Dg[:, None, :, None] * np.eye(n)[None, None])
    ev = np.linalg.eigvals(A)
    sig = ev.real.max(axis=-1)
    if B is None:
        B = np.eye(n)
    # Lyapunov A C + C A^T + B = 0 via (I (x) A + A (x) I) vec C = -vec B
    I = np.eye(n)
    L = np.einsum("ij,skab->skiajb", I, A) + np.einsum("skij,ab->skiajb", A, I)
    L = L.reshape(S, K, n * n, n * n)
    ok = sig < 0
    Suu = np.full((S, K), np.nan)
    rhs = -np.broadcast_to(B.reshape(n * n), (int(ok.sum()), n * n))
    if ok.any():
        C = np.linalg.solve(L[ok], rhs[..., None])[..., 0]
        Suu[ok] = C[:, 0]
    return sig, Suu


def classify(J, Dg, q, contrast=10.0):
    """Per sample: 'turing' (stable at q=0, unstable at some q>0),
    'noise' (stable everywhere, S_uu has an interior peak >= contrast * S_uu(0)),
    or neither.  Also returns the peak contrast Q and the margin -max sigma."""
    sig, Suu = growth_and_spectrum(J, Dg, q)
    st0 = sig[:, 0] < 0
    # Turing type I: a bounded band of unstable finite wavenumbers (stable again at the largest q).
    # Unbounded instabilities (an immobile self-activator grows at every short wavelength) are type II
    # and are not counted as patterns: their wavelength is set by the grid, not by the chemistry.
    turing = st0 & (sig[:, 1:].max(axis=1) > 0) & (sig[:, -1] < 0)
    allstable = sig.max(axis=1) < 0
    Q = np.full(len(J), np.nan)
    kp = np.full(len(J), np.nan)
    if allstable.any():
        s = Suu[allstable]
        i = np.nanargmax(s[:, 1:], axis=1) + 1
        Q[allstable] = s[np.arange(len(s)), i] / s[:, 0]
        kp[allstable] = q[i]
    noise = allstable & (Q >= contrast) & (kp < q[-2])
    margin = -sig.max(axis=1)
    return turing, noise, Q, margin, st0


def henrici(J):
    """Relative departure from normality sqrt(||J||_F^2 - sum|lambda|^2)/||J||_F."""
    ev = np.linalg.eigvals(J)
    f2 = (J ** 2).sum(axis=(-1, -2))
    d = np.sqrt(np.maximum(f2 - (np.abs(ev) ** 2).sum(axis=-1), 0.0))
    return d / np.sqrt(f2)


def rc2(J):
    """Two-species critical diffusion ratio r_c (Du=1, Dv=r) and which side is unstable.

    det(J - q D) = r q^2 - (a r + e) q + det.  Turing iff a r + e > 0 and (a r + e)^2 > 4 r det.
    Returns (r_lo, r_hi): roots of a^2 r^2 + (2 a e - 4 det) r + e^2 = 0 (nan if none)."""
    a, e = J[..., 0, 0], J[..., 1, 1]
    det = a * e - J[..., 0, 1] * J[..., 1, 0]
    rad = det * (det - a * e)
    with np.errstate(invalid="ignore", divide="ignore"):
        sq = 2 * np.sqrt(rad)
        lo = (2 * det - a * e - sq) / (a * a)
        hi = (2 * det - a * e + sq) / (a * a)
    return lo, hi


def margin2(J, r):
    """Log-distance of the diffusion ratio from the Turing threshold (positive = patterning)."""
    lo, hi = rc2(J)
    a, e = J[..., 0, 0], J[..., 1, 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.where(a > 0, np.log(r / hi), np.log(lo / r))
    return np.where((a > 0) | (e > 0), m, -np.inf)


def turing2(J, r):
    """Exact two-species Turing test (no grid): stable at q=0 and margin > 0."""
    tr = J[..., 0, 0] + J[..., 1, 1]
    det = J[..., 0, 0] * J[..., 1, 1] - J[..., 0, 1] * J[..., 1, 0]
    return (tr < 0) & (det > 0) & (margin2(J, r) > 0)


def margin_law(J, r, jitter, h=1e-4):
    """Delta-method robustness law.  Each condition f > 0 (Turing margin, det > 0, -tr > 0)
    survives log-normal jitter sigma with probability Phi(f / (sigma |grad_{ln p} f|));
    the law multiplies the three.  The Turing margin m = ln(r / r_c) usually dominates."""
    from scipy.stats import norm
    m0 = margin2(J, r)
    g2 = np.ones_like(m0)  # d m / d ln r = 1
    for i in range(2):
        for j in range(2):
            Jp = J.copy()
            Jp[:, i, j] *= math.exp(h)
            g2 += ((margin2(Jp, r) - m0) / h) ** 2
    gn = np.sqrt(g2)
    a, b, c, e = J[:, 0, 0], J[:, 0, 1], J[:, 1, 0], J[:, 1, 1]
    det = a * e - b * c
    gdet = np.sqrt(2 * (a * e) ** 2 + 2 * (b * c) ** 2)
    ptr = -(a + e) / np.sqrt(a * a + e * e)
    p_m = norm.cdf(m0 / (jitter * gn))
    pred = p_m * norm.cdf(det / (jitter * gdet)) * norm.cdf(ptr / jitter)
    return m0, gn, pred, p_m


def atlas(n, ratios, S, seed, contrast=10.0, jitter=0.1, n_jit=24, rob_max=300):
    """Fractions of random kinetics that pattern (deterministic / noise-driven)
    versus diffusion ratio, and their robustness to multiplicative jitter."""
    rng = np.random.default_rng(seed)
    q = qgrid(120 if n == 3 else 160)
    out = []
    for d in ratios:
        J = sample_jacobians(n, S, rng)
        st = stable_mask(J)
        J = J[st]
        Dg = np.ones((len(J), n))
        Dg[:, 1] = d
        if n == 3:
            Dg[:, 2] = 0.0  # one immobile species (Marcon et al. 2016)
        t, nz, Q, mg, _ = classify(J, Dg, q, contrast)
        sig_last = growth_and_spectrum(J, Dg, q[-1:])[0][:, 0]
        row = dict(d=float(d), stable=int(st.sum()), S=S,
                   p_typeII_given_stable=float((sig_last > 0).mean()),
                   p_noise_by_contrast={str(c): float((~t & (Q >= c) & ~np.isnan(Q)).sum() / S) for c in (2, 3, 5, 10, 30)},
                   p_turing=float(t.sum() / S), p_noise=float(nz.sum() / S),
                   p_turing_given_stable=float(t.mean()), p_noise_given_stable=float(nz.mean()))
        # non-normality of the noise-pattern class vs the stable non-pattern class
        none = ~t & ~nz & ~np.isnan(Q)
        if nz.any():
            row["henrici_noise"] = float(np.median(henrici(J[nz])))
        if none.any():
            row["henrici_none"] = float(np.median(henrici(J[none])))
        # robustness: jitter every kinetic entry and d by lognormal(jitter)
        for lab, m in (("turing", t), ("noise", nz)):
            idx = np.flatnonzero(m)[:rob_max]
            if len(idx) == 0:
                row["rob_" + lab] = None
                continue
            Jr = np.repeat(J[idx], n_jit, axis=0) * np.exp(jitter * rng.standard_normal((len(idx) * n_jit, n, n)))
            Dr = np.repeat(Dg[idx], n_jit, axis=0)
            Dr[:, 1] *= np.exp(jitter * rng.standard_normal(len(Dr)))
            t2, nz2, *_ = classify(Jr, Dr, q, contrast)
            keep_t = t2.reshape(len(idx), n_jit).mean(axis=1)
            if lab == "turing" and n == 2:
                keep_t = turing2(Jr, Dr[:, 1]).reshape(len(idx), n_jit).mean(axis=1)
                m0, gn, pred, p_m = margin_law(J[idx], d, jitter)
                row["law"] = dict(margin=m0.tolist(), grad=gn.tolist(), pred=pred.tolist(), meas=keep_t.tolist(),
                                  pred_margin_only=p_m.tolist(),
                                  mae=float(np.abs(pred - keep_t).mean()),
                                  corr=float(np.corrcoef(pred, keep_t)[0, 1]) if len(idx) > 2 else None)
            keep_any = (t2 | nz2).reshape(len(idx), n_jit).mean(axis=1)
            row["rob_" + lab] = float(keep_t.mean() if lab == "turing" else nz2.reshape(len(idx), n_jit).mean())
            row["rob_" + lab + "_any"] = float(keep_any.mean())
        out.append(row)
    return out


# --------------------------------------------------------------------------- R2 Brusselator CLE

BA = 1.5           # Brusselator a
DU, DV = 1.0, 10.0


def bc_inf(a=BA, du=DU, dv=DV):
    return (1.0 + a * math.sqrt(du / dv)) ** 2


def bruss_sigma(b, q, a=BA, du=DU, dv=DV):
    """Largest real growth rate of mode with Laplacian eigenvalue q (array)."""
    q = np.asarray(q, float)
    j11 = b - 1 - du * q
    j12 = a * a
    j21 = -b
    j22 = -a * a - dv * q
    tr = j11 + j22
    det = j11 * j22 - j12 * j21
    disc = tr * tr / 4 - det
    sq = np.sqrt(np.abs(disc))
    return np.where(disc >= 0, tr / 2 + sq, tr / 2)


def b_threshold(qs, a=BA, du=DU, dv=DV):
    """Turing threshold b_c for a finite set of Laplacian eigenvalues (q>0 only):
    smallest b where some mode has det(J - qD) = 0."""
    qs = np.asarray(qs, float)
    qs = qs[qs > 1e-12]
    # det = (b-1-du q)(-a^2-dv q) + a^2 b = 0  ->  b = (1+du q)(a^2+dv q)/(dv q)
    bq = (1 + du * qs) * (a * a + dv * qs) / (dv * qs)
    return float(bq.min())


def noise_matrix(b, a=BA):
    """Linear-noise covariance of the four Brusselator reactions at the fixed point."""
    ab = a * b
    return np.array([[2 * a + 2 * ab, -2 * ab], [-2 * ab, 2 * ab]])


@njit(cache=True)
def _cle_run(indptr, indices, b, a, du, dv, omega, dt, n_burn, n_meas, every, seed, l11, l21, l22):
    """Chemical Langevin Brusselator on a graph (unit edge weights, Laplacian = D - A).

    Additive noise with the fixed-point covariance (linear-noise level), drift fully nonlinear.
    Returns time-averaged spatial variance of u and the mean squared amplitude."""
    np.random.seed(seed)
    N = len(indptr) - 1
    u = np.full(N, a)
    v = np.full(N, b / a)
    lu = np.empty(N)
    lv = np.empty(N)
    s = math.sqrt(dt / omega)
    acc = 0.0
    cnt = 0
    for t in range(n_burn + n_meas):
        for i in range(N):
            su = 0.0
            sv = 0.0
            for p in range(indptr[i], indptr[i + 1]):
                j = indices[p]
                su += u[j] - u[i]
                sv += v[j] - v[i]
            lu[i] = su
            lv[i] = sv
        for i in range(N):
            ui = u[i]
            vi = v[i]
            r = ui * ui * vi
            z1 = np.random.standard_normal()
            z2 = np.random.standard_normal()
            u[i] = ui + dt * (a - (b + 1) * ui + r + du * lu[i]) + s * (l11 * z1)
            v[i] = vi + dt * (b * ui - r + dv * lv[i]) + s * (l21 * z1 + l22 * z2)
            if u[i] < 0:
                u[i] = 0.0
            if v[i] < 0:
                v[i] = 0.0
        if t >= n_burn and (t - n_burn) % every == 0:
            m = 0.0
            for i in range(N):
                m += u[i]
            m /= N
            var = 0.0
            for i in range(N):
                var += (u[i] - m) ** 2
            acc += var / N
            cnt += 1
    return acc / cnt


@njit(parallel=True, cache=True)
def _cle_batch(indptr, indices, bs, a, du, dv, omegas, dt, n_burn, n_meas, every, seeds, L):
    R = len(bs)
    out = np.empty(R)
    for r in prange(R):
        out[r] = _cle_run(indptr, indices, bs[r], a, du, dv, omegas[r], dt, n_burn, n_meas,
                          every, seeds[r], L[r, 0], L[r, 1], L[r, 2])
    return out


def ring_graph(M):
    indptr = np.arange(0, 2 * M + 1, 2, dtype=np.int64)
    idx = np.empty(2 * M, np.int64)
    for i in range(M):
        idx[2 * i] = (i - 1) % M
        idx[2 * i + 1] = (i + 1) % M
    return indptr, idx


def er_graph(N, c, seed):
    """Giant component of G(N, p=c/N), as CSR."""
    rng = np.random.default_rng(seed)
    A = np.triu(rng.random((N, N)) < c / N, 1)
    A = A | A.T
    # giant component
    seen = np.zeros(N, bool)
    best = []
    for s0 in range(N):
        if seen[s0]:
            continue
        comp = [s0]
        seen[s0] = True
        k = 0
        while k < len(comp):
            x = comp[k]
            k += 1
            for y in np.flatnonzero(A[x]):
                if not seen[y]:
                    seen[y] = True
                    comp.append(y)
        if len(comp) > len(best):
            best = comp
    best = np.array(sorted(best))
    A = A[np.ix_(best, best)]
    indptr = np.concatenate([[0], np.cumsum(A.sum(axis=1))]).astype(np.int64)
    indices = np.concatenate([np.flatnonzero(r) for r in A]).astype(np.int64)
    return indptr, indices


def laplacian_spectrum(indptr, indices):
    N = len(indptr) - 1
    Lm = np.zeros((N, N))
    for i in range(N):
        for p in range(indptr[i], indptr[i + 1]):
            Lm[i, indices[p]] -= 1
            Lm[i, i] += 1
    return np.linalg.eigvalsh(Lm)


def predicted_var_below(qs, b, omega, a=BA, du=DU, dv=DV):
    """Linear-noise spatial variance of u below threshold: (1/N) sum_{q>0} C_uu(q) / omega."""
    B = noise_matrix(b, a)
    tot = 0.0
    N = len(qs)
    for q in qs:
        if q < 1e-12:
            continue
        A = np.array([[b - 1 - du * q, a * a], [-b, -a * a - dv * q]])
        tr = np.trace(A)
        det = np.linalg.det(A)
        M = A - tr * np.eye(2)
        C = (det * B + M @ B @ M.T) / (-2 * tr * det)
        tot += C[0, 0]
    return tot / N / omega


def onset_scan(graph, eps_list, omegas, seeds, dt=0.01, T_burn=None, T_meas=None, every=10):
    """Variance of u at b_c(1 +- eps) for every omega and seed.  Times scale with 1/eps."""
    indptr, indices = graph
    qs = laplacian_spectrum(indptr, indices)
    bc = b_threshold(qs)
    dt = min(dt, 0.8 / (DV * qs[-1]))
    rows = []
    for eps in eps_list:
        tb = T_burn if T_burn is not None else min(2000.0, 20.0 / eps)
        tm = T_meas if T_meas is not None else min(2000.0, 30.0 / eps)
        nb, nm = int(tb / dt), int(tm / dt)
        bs, om, sd, sg = [], [], [], []
        for sgn in (+1, -1):
            for o in omegas:
                for s in seeds:
                    bs.append(bc * (1 + sgn * eps))
                    om.append(o)
                    sd.append(int(s + 1000 * sgn + 7919 * len(rows)))
                    sg.append(sgn)
        bs = np.array(bs)
        L = np.array([np.linalg.cholesky(noise_matrix(b)) for b in bs])
        Lp = np.stack([L[:, 0, 0], L[:, 1, 0], L[:, 1, 1]], axis=1)
        var = _cle_batch(indptr, indices, bs, BA, DU, DV, np.array(om, float), dt, nb, nm, every,
                         np.array(sd, np.int64), Lp)
        for i in range(len(bs)):
            rows.append(dict(eps=float(eps), sign=sg[i], omega=float(om[i]), seed=sd[i], var=float(var[i])))
    return dict(bc=bc, n=int(len(qs)), rows=rows)


def twin_omega(scan, factor=4.0):
    """Omega*(eps): smallest omega with amplitude ratio sqrt(var+/var-) >= factor (log interpolation)."""
    import collections
    agg = collections.defaultdict(list)
    for r in scan["rows"]:
        agg[(r["eps"], r["sign"], r["omega"])].append(r["var"])
    eps_vals = sorted({k[0] for k in agg})
    oms = sorted({k[2] for k in agg})
    out = []
    for e in eps_vals:
        ratio = np.array([math.sqrt(np.mean(agg[(e, 1, o)]) / np.mean(agg[(e, -1, o)])) for o in oms])
        star = None
        for i in range(len(oms)):
            if ratio[i] >= factor:
                if i == 0:
                    star = None
                else:
                    x0, x1 = math.log(oms[i - 1]), math.log(oms[i])
                    y0, y1 = math.log(ratio[i - 1]), math.log(ratio[i])
                    star = math.exp(x0 + (math.log(factor) - y0) * (x1 - x0) / (y1 - y0))
                break
        out.append(dict(eps=e, omega_star=star, ratio=ratio.tolist(), omegas=oms))
    return out


def fit_exponent(eps, ystar):
    e = np.array([x for x, y in zip(eps, ystar) if y])
    y = np.array([y for y in ystar if y])
    if len(e) < 3:
        return None
    p = np.polyfit(np.log(e), np.log(y), 1)
    return dict(nu=float(-p[0]), C=float(math.exp(p[1])), n=int(len(e)))


def spectral_prediction(graph, eps_list, amp2, factor=4.0):
    """Omega* from the spectrum: Omega* = factor^2 * omega*var_below(eps) / A^2(eps)
    with A^2(eps) the measured above-threshold variance at large omega."""
    qs = laplacian_spectrum(*graph)
    bc = b_threshold(qs)
    out = []
    for e, a2 in zip(eps_list, amp2):
        vb = predicted_var_below(qs, bc * (1 - e), 1.0)
        out.append(dict(eps=e, omega_star=factor ** 2 * vb / a2 if a2 else None, var_below_x_omega=vb))
    return out


def brazovskii_curve(qs, eps_list, a=BA):
    """omega * var_below(eps) for a spectrum: tells whether the sum is band-dominated (~eps^-1/2)
    or single-mode (~eps^-1)."""
    bc = b_threshold(qs)
    return [predicted_var_below(qs, bc * (1 - e), 1.0) for e in eps_list]


# --------------------------------------------------------------------------- driver


def compute_all(quick=False, log=print):
    import time
    t0 = time.time()
    res = {}
    S = 4000 if quick else 60000
    ratios = [1, 2, 5, 10, 20, 50, 100] if not quick else [1, 10, 100]
    res["atlas2"] = atlas(2, ratios, S, 1, n_jit=60 if not quick else 12)
    log(f"atlas2 {time.time()-t0:.0f}s")
    S3 = 1500 if quick else 12000
    res["atlas3"] = atlas(3, [1, 2, 5, 10, 100] if not quick else [1, 10], S3, 2, n_jit=12, rob_max=100 if not quick else 30)
    log(f"atlas3 {time.time()-t0:.0f}s")
    # onset scans
    if quick:
        eps_list = [0.1, 0.2]
        omegas = np.logspace(2, 5, 5)
        seeds = [0]
        graphs = {"ring32": ring_graph(32)}
        tb = tm = 300.0
    else:
        eps_list = [0.02, 0.035, 0.05, 0.08, 0.12, 0.2, 0.3]
        omegas = np.logspace(1, 7, 25)
        seeds = [0, 1]
        graphs = {"ring32": ring_graph(32), "ring256": ring_graph(256), "er256": er_graph(300, 4.0, 3)}
        tb = tm = None
    res["onset"] = {}
    for name, g in graphs.items():
        sc = onset_scan(g, eps_list, omegas, seeds, T_burn=tb, T_meas=tm)
        tw = twin_omega(sc, 4.0)
        tw2 = twin_omega(sc, 2.0)
        # A^2 above threshold at the largest omega (almost deterministic)
        big = max(omegas)
        amp2 = []
        for e in eps_list:
            v = [r["var"] for r in sc["rows"] if r["eps"] == e and r["sign"] == 1 and r["omega"] == big]
            amp2.append(float(np.mean(v)))
        qs = laplacian_spectrum(*g)
        sp = spectral_prediction(g, eps_list, amp2)
        # check linear-noise prediction against simulation below threshold (omega * var)
        lin = []
        for e in eps_list:
            v = [r["var"] * r["omega"] for r in sc["rows"] if r["eps"] == e and r["sign"] == -1 and r["omega"] >= 1e4]
            lin.append(dict(eps=e, sim=float(np.mean(v)), pred=predicted_var_below(qs, sc["bc"] * (1 - e), 1.0)))
        fine = np.logspace(-3, -0.3, 30)
        res["onset"][name] = dict(scan=sc, twin4=tw, twin2=tw2, amp2=amp2, spectral=sp, linear=lin,
                                  brazovskii=dict(eps=fine.tolist(), wvar=brazovskii_curve(qs, fine)),
                                  qs_summary=dict(n=int(len(qs)), qmin=float(qs[1]), qmax=float(qs[-1])))
        log(f"onset {name} {time.time()-t0:.0f}s")
    res["quenched"] = compute_quenched(quick)
    log(f"quenched {time.time()-t0:.0f}s")
    res["hysteresis"] = compute_hysteresis(quick)
    log(f"hysteresis {time.time()-t0:.0f}s")
    res["seconds"] = round(time.time() - t0, 1)
    return res


def compute_hysteresis(quick=False):
    if quick:
        return {"ring32": hysteresis_scan(ring_graph(32), [-0.05], T_=200.0)}
    eps = [-0.01, -0.02, -0.035, -0.05, -0.07, -0.1, -0.15]
    return {"ring256": hysteresis_scan(ring_graph(256), eps),
            "er256": hysteresis_scan(er_graph(300, 4.0, 3), eps)}


def compute_quenched(quick=False):
    if quick:
        graphs = {"ring32": ring_graph(32)}
        eps_list, hs, seeds = [0.1, 0.2], np.logspace(-3, -1, 4), [0, 1]
    else:
        graphs = {"ring32": ring_graph(32), "ring256": ring_graph(256)}
        eps_list = [0.02, 0.035, 0.05, 0.08, 0.12, 0.2, 0.3]
        hs, seeds = np.logspace(-4.5, -0.7, 14), list(range(4))
    out = {}
    for name, g in graphs.items():
        sc = quenched_scan(g, eps_list, hs, seeds)
        out[name] = dict(scan=sc, twin4=twin_h(sc, 4.0), twin2=twin_h(sc, 2.0))
    return out


def analyze(res):
    ana = {"atlas2": res["atlas2"], "atlas3": res["atlas3"], "onset": {}}
    for name, o in res["onset"].items():
        e = [r["eps"] for r in o["twin4"]]
        ana["onset"][name] = dict(
            bc=o["scan"]["bc"], n=o["scan"]["n"],
            twin4=[(r["eps"], r["omega_star"]) for r in o["twin4"]],
            twin2=[(r["eps"], r["omega_star"]) for r in o["twin2"]],
            fit4=fit_exponent(e, [r["omega_star"] for r in o["twin4"]]),
            fit2=fit_exponent(e, [r["omega_star"] for r in o["twin2"]]),
            spectral=[(r["eps"], r["omega_star"]) for r in o["spectral"]],
            fit_spectral=fit_exponent(e, [r["omega_star"] for r in o["spectral"]]),
            amp2=o["amp2"], linear=o["linear"],
            local_slope_wvar=_local_slopes(o["brazovskii"]["eps"], o["brazovskii"]["wvar"]))
    ana["hysteresis"] = res.get("hysteresis", {})
    ana["quenched"] = {}
    for name, o in res.get("quenched", {}).items():
        e = [r["eps"] for r in o["twin4"]]
        hs4 = [r["h_star"] for r in o["twin4"]]
        # h* ~ eps^mu ; in "group size" language N ~ 1/h^2 -> N* ~ eps^(-2 mu)
        f = fit_exponent(e, [1 / x ** 2 if x else None for x in hs4])
        # spectral prediction: h*^2 = A^2(eps) / (factor^2 * static var per h^2)
        a2 = res["onset"].get(name, {}).get("amp2")
        sp = None
        if a2:
            sp = [math.sqrt(a / (16 * p)) for a, p in zip(a2, o["scan"]["pred_var_per_h2"])]
        ana["quenched"][name] = dict(twin4=list(zip(e, hs4)), twin2=[(r["eps"], r["h_star"]) for r in o["twin2"]],
                                     fit_N=f, spectral_h=sp,
                                     fit_spectral_N=fit_exponent(e, [1 / x ** 2 for x in sp]) if sp else None)
    return ana


def _local_slopes(x, y):
    x, y = np.log(np.array(x)), np.log(np.array(y))
    s = -np.gradient(y, x)
    return dict(eps=np.exp(x).tolist(), gamma_eff=s.tolist())


@njit(cache=True)
def kymograph(M, b, omega, dt, n_steps, every, seed, a=BA, du=DU, dv=DV):
    """Ring Brusselator CLE; returns u(x, t) sampled every `every` steps (for pictures)."""
    np.random.seed(seed)
    ab = a * b
    b11, b12, b22 = 2 * a + 2 * ab, -2 * ab, 2 * ab
    l11 = math.sqrt(b11)
    l21 = b12 / l11
    l22 = math.sqrt(b22 - l21 * l21)
    u = np.full(M, a)
    v = np.full(M, b / a)
    nu = np.empty(M)
    nv = np.empty(M)
    s = math.sqrt(dt / omega)
    out = np.empty((n_steps // every, M))
    k = 0
    for t in range(n_steps):
        for i in range(M):
            ui, vi = u[i], v[i]
            lu = u[(i - 1) % M] + u[(i + 1) % M] - 2 * ui
            lv = v[(i - 1) % M] + v[(i + 1) % M] - 2 * vi
            r = ui * ui * vi
            z1 = np.random.standard_normal()
            z2 = np.random.standard_normal()
            nu[i] = max(ui + dt * (a - (b + 1) * ui + r + du * lu) + s * l11 * z1, 0.0)
            nv[i] = max(vi + dt * (b * ui - r + dv * lv) + s * (l21 * z1 + l22 * z2), 0.0)
        u[:] = nu
        v[:] = nv
        if t % every == 0 and k < out.shape[0]:
            out[k] = u
            k += 1
    return out


# --------------------------------------------------------------------------- R4 quenched heterogeneity


@njit(cache=True)
def _quenched_run(indptr, indices, barr, a, du, dv, dt, n_burn, n_meas, every, seed):
    """Deterministic Brusselator with frozen site-to-site spread in b (b_i = b (1 + h xi_i)).
    The homogeneous u* = a does not depend on b, so any variance of u is a pattern."""
    np.random.seed(seed)
    N = len(indptr) - 1
    u = a + 1e-4 * np.random.standard_normal(N)
    v = barr / a
    lu = np.empty(N)
    lv = np.empty(N)
    acc = 0.0
    cnt = 0
    for t in range(n_burn + n_meas):
        for i in range(N):
            su = 0.0
            sv = 0.0
            for p in range(indptr[i], indptr[i + 1]):
                j = indices[p]
                su += u[j] - u[i]
                sv += v[j] - v[i]
            lu[i] = su
            lv[i] = sv
        for i in range(N):
            ui = u[i]
            vi = v[i]
            r = ui * ui * vi
            u[i] = ui + dt * (a - (barr[i] + 1) * ui + r + du * lu[i])
            v[i] = vi + dt * (barr[i] * ui - r + dv * lv[i])
        if t >= n_burn and (t - n_burn) % every == 0:
            m = 0.0
            for i in range(N):
                m += u[i]
            m /= N
            var = 0.0
            for i in range(N):
                var += (u[i] - m) ** 2
            acc += var / N
            cnt += 1
    return acc / cnt


@njit(parallel=True, cache=True)
def _quenched_batch(indptr, indices, B, a, du, dv, dt, n_burn, n_meas, every, seeds):
    R = B.shape[0]
    out = np.empty(R)
    for r in prange(R):
        out[r] = _quenched_run(indptr, indices, B[r], a, du, dv, dt, n_burn, n_meas, every, seeds[r])
    return out


def predicted_static_var(graph_qs_vecs, b, a=BA, du=DU, dv=DV):
    """Linear static response to iid spread in b (unit relative std):
    var(u) = (1/N) sum_{q>0} b^2 |(A_q^{-1} (a, -a))_u|^2 ... per unit h^2."""
    qs = graph_qs_vecs
    tot = 0.0
    for q in qs:
        if q < 1e-12:
            continue
        A = np.array([[b - 1 - du * q, a * a], [-b, -a * a - dv * q]])
        F = np.array([-a, a]) * b  # d/db of the drift at the fixed point, times b
        x = np.linalg.solve(A, -F)
        tot += x[0] ** 2
    return tot / len(qs)


def quenched_scan(graph, eps_list, hs, seeds, dt=0.01):
    indptr, indices = graph
    qs = laplacian_spectrum(indptr, indices)
    bc = b_threshold(qs)
    dt = min(dt, 0.8 / (DV * qs[-1]))
    N = len(qs)
    rows = []
    for eps in eps_list:
        nb, nm = int(min(2000.0, 25.0 / eps) / dt), int(min(1000.0, 10.0 / eps) / dt)
        Bs, meta = [], []
        for sgn in (+1, -1):
            for h in hs:
                for s in seeds:
                    xi = np.random.default_rng(int(s) + 101).standard_normal(N)
                    Bs.append(bc * (1 + sgn * eps) * (1 + h * xi))
                    meta.append((sgn, h, s))
        var = _quenched_batch(indptr, indices, np.array(Bs), BA, DU, DV, dt, nb, nm, 20,
                              np.arange(len(Bs), dtype=np.int64))
        for (sgn, h, s), vv in zip(meta, var):
            rows.append(dict(eps=float(eps), sign=sgn, h=float(h), seed=int(s), var=float(vv)))
    pred = [predicted_static_var(qs, bc * (1 - e)) for e in eps_list]
    return dict(bc=bc, rows=rows, pred_var_per_h2=pred)


def twin_h(scan, factor=4.0):
    """h*(eps): largest frozen spread at which amplitude(+eps)/amplitude(-eps) >= factor."""
    import collections
    agg = collections.defaultdict(list)
    for r in scan["rows"]:
        agg[(r["eps"], r["sign"], r["h"])].append(r["var"])
    out = []
    for e in sorted({k[0] for k in agg}):
        hs = sorted({k[2] for k in agg})
        ratio = np.array([math.sqrt(np.mean(agg[(e, 1, h)]) / max(np.mean(agg[(e, -1, h)]), 1e-300)) for h in hs])
        star = None
        for i in range(len(hs) - 1, -1, -1):
            if ratio[i] >= factor:
                if i < len(hs) - 1:
                    x0, x1 = math.log(hs[i]), math.log(hs[i + 1])
                    y0, y1 = math.log(ratio[i]), math.log(ratio[i + 1])
                    star = math.exp(x0 + (math.log(factor) - y0) * (x1 - x0) / (y1 - y0))
                break
        out.append(dict(eps=e, h_star=star, ratio=ratio.tolist(), hs=hs))
    return out


# --------------------------------------------------------------------------- R5 hysteresis (subcritical onset)


def hysteresis_scan(graph, eps_list, amps=(1e-3, 0.5), T_=1500.0, seed=0):
    """Deterministic runs below threshold from a tiny and from a large random start.

    A large final variance from the large start only = a patterned state that coexists with the
    uniform one below the linear threshold (subcritical, hysteretic onset)."""
    import scipy.sparse as sp
    indptr, indices = graph
    N = len(indptr) - 1
    A = sp.csr_matrix((np.ones(len(indices)), indices, indptr), shape=(N, N))
    Lm = (A - sp.diags(np.asarray(A.sum(axis=1)).ravel())).tocsr()
    qs = laplacian_spectrum(indptr, indices)
    bc = b_threshold(qs)
    dt = min(0.01, 0.8 / (DV * qs[-1]))
    a = BA
    out = []
    for eps in eps_list:
        b = bc * (1 + eps)
        row = dict(eps=float(eps))
        for amp in amps:
            rng = np.random.default_rng(seed)
            u = a + amp * rng.standard_normal(N)
            v = b / a + amp * rng.standard_normal(N)
            for _ in range(int(T_ / dt)):
                r = u * u * v
                u, v = (np.maximum(u + dt * (a - (b + 1) * u + r + DU * (Lm @ u)), 0.0),
                        np.maximum(v + dt * (b * u - r + DV * (Lm @ v)), 0.0))
            du_ = np.abs(u - u.mean())
            row[f"var_start_{amp:g}"] = float(u.var())
            row[f"active_nodes_start_{amp:g}"] = int((du_ > 0.1).sum())
        out.append(row)
    return dict(n=N, bc=bc, rows=out)

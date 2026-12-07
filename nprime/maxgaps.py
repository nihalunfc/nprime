"""Study M1: maximal prime gaps and Cramer's conjecture.

Data: exact block maxima of prime gaps in fresh windows [H, H+W) (blocks of 1e8),
and the 85 known record gaps (OEIS A002386), re-verified with BPSW.
Models: Cramer, Gallagher (order 0), Hardy-Littlewood orders 1 and 2, Granville-type sieved model.
See docs/research/MAXGAP_PREREG.md.
"""
from __future__ import annotations

import math
import time

import numpy as np
from numba import njit, prange

from .sieve import simple_sieve, _mark_segment

BLOCK = 100_000_000
PAD = 8192

# start primes of the 85 known maximal gaps (OEIS A002386, b-file 2026-12-07)
RECORD_STARTS = [
    2, 3, 7, 23, 89, 113, 523, 887, 1129, 1327, 9551, 15683, 19609, 31397, 155921, 360653, 370261,
    492113, 1349533, 1357201, 2010733, 4652353, 17051707, 20831323, 47326693, 122164747, 189695659,
    191912783, 387096133, 436273009, 1294268491, 1453168141, 2300942549, 3842610773, 4302407359,
    10726904659, 20678048297, 22367084959, 25056082087, 42652618343, 127976334671, 182226896239,
    241160624143, 297501075799, 303371455241, 304599508537, 416608695821, 461690510011, 614487453523,
    738832927927, 1346294310749, 1408695493609, 1968188556461, 2614941710599, 7177162611713,
    13829048559701, 19581334192423, 42842283925351, 90874329411493, 171231342420521, 218209405436543,
    1189459969825483, 1686994940955803, 1693182318746371, 43841547845541059, 55350776431903243,
    80873624627234849, 203986478517455989, 218034721194214273, 305405826521087869, 352521223451364323,
    401429925999153707, 418032645936712127, 804212830686677669, 1425172824437699411,
    5733241593241196731, 6787988999657777797, 15570628755536096243, 17678654157568189057,
    18361375334787046697, 18470057946260698231, 18571673432051830099, 20733746510561442863,
    68068810283234182907, 101412319996363309069]


def records(verify: bool = True) -> list[dict]:
    """Record gaps with BPSW verification (gmpy2): start prime, gap to next prime, increasing."""
    import gmpy2
    out, prev = [], 0
    for k, p in enumerate(RECORD_STARTS, 1):
        q = int(gmpy2.next_prime(p))
        g = q - p
        ok = bool(gmpy2.is_prime(p)) and g > prev
        assert ok or not verify, (k, p, g)
        out.append(dict(k=k, p=p, g=g, L=math.log(p), csg=g / math.log(p) ** 2 if p > 2 else None))
        prev = g
    return out


@njit(cache=True)
def _block_max(buf, lo, n):
    m = buf.shape[0]
    cnt = 0
    best = 0
    where = -1
    last = -1
    for i in range(m):
        if buf[i]:
            if last >= 0 and last < n:
                g = 2 * (i - last)
                if g > best:
                    best = g
                    where = last
            if i < n:
                cnt += 1
            last = i
            if i >= n:
                break
    return cnt, best, lo + 2 * where + 1


@njit(parallel=True, cache=True)
def _window(H, nblk, blk, pad, base, cnt, gmax, start):
    for s in prange(nblk):
        lo = H + s * blk
        buf = np.empty((blk + pad) // 2, dtype=np.uint8)
        _mark_segment(buf, lo, lo + blk + pad, base)
        c, g, w = _block_max(buf, lo, blk // 2)
        cnt[s] = c; gmax[s] = g; start[s] = w


def window_maxima(H: int, W: int = 10 ** 10, blk: int = BLOCK) -> dict:
    """Largest gap starting in each block of [H, H+W): exact (sieve to sqrt)."""
    H = int(H); W = int(W)
    assert H % 2 == 0 and W % blk == 0
    nblk = W // blk
    base = simple_sieve(math.isqrt(H + W + PAD) + 1)
    cnt = np.zeros(nblk, np.int64); gm = np.zeros(nblk, np.int64); st = np.zeros(nblk, np.int64)
    t0 = time.time()
    _window(H, nblk, blk, PAD, base, cnt, gm, st)
    assert (gm < PAD).all()
    return dict(H=H, W=W, blk=blk, seconds=time.time() - t0, count=cnt, gmax=gm, start=st)


# ------------------------------------------------------------------ models
GM = 2400          # largest even gap modelled


@njit(parallel=True, cache=True)
def _B_numba(gs, primes, logf4, logf2, const):
    """B(g) = sum_{0<a<b<g} S(0,a,b,g)/S(0,g) over even a, b; primes 3..max(gs) explicit."""
    out = np.zeros(gs.shape[0])
    for gi in prange(gs.shape[0]):
        g = gs[gi]
        # explicit primes are those <= g; primes in (g, PMAX] and the tail are in const[gi]
        npg = 0
        while npg < primes.shape[0] and primes[npg] <= g:
            npg += 1
        # pair part: log S(0,g) local factors for p <= g
        lp2 = 0.0
        for j in range(npg):
            p = primes[j]
            lp2 += logf2[j, 1 if g % p == 0 else 2]
        tot = 0.0
        for a in range(2, g, 2):
            for b in range(a + 2, g, 2):
                lg = math.log(4.0) + const[gi] - lp2
                ok = True
                for j in range(npg):
                    p = primes[j]
                    ra = a % p; rb = b % p; rg = g % p
                    nu = 1
                    if ra != 0:
                        nu += 1
                    if rb != 0 and rb != ra:
                        nu += 1
                    if rg != 0 and rg != ra and rg != rb:
                        nu += 1
                    if nu >= p:
                        ok = False
                        break
                    lg += logf4[j, nu]
                if ok:
                    tot += math.exp(lg)
        out[gi] = tot
    return out


def model_tables(gmax: int = GM) -> dict:
    """S(0,g), A(g), B(g) for even g <= gmax (B with the numba kernel)."""
    from .anomaly import _A_fast, tail, _PR
    gs, S2, A = _A_fast(gmax)
    pr = _PR[(_PR > 2) & (_PR <= gmax)].astype(np.int64)
    logf4 = np.zeros((pr.size, 5)); logf2 = np.zeros((pr.size, 3))
    for j, p in enumerate(pr):
        for nu in range(1, 5):
            if nu < p:
                logf4[j, nu] = math.log1p(-nu / p) - 4 * math.log1p(-1 / p)
        for nu in range(1, 3):
            logf2[j, nu] = math.log1p(-nu / p) - 2 * math.log1p(-1 / p)
    # primes above g contribute nu4 = 4, nu2 = 2
    P = _PR[_PR > 3].astype(float)
    f = (np.log1p(-4 / P) - 4 * np.log1p(-1 / P)) - (np.log1p(-2 / P) - 2 * np.log1p(-1 / P))
    cs = np.concatenate([[0.0], np.cumsum(f)])
    const = np.zeros(gs.size)
    for i, g in enumerate(gs):
        j = np.searchsorted(P, g, side="right")
        const[i] = cs[-1] - cs[j]
    # beyond 2e5: difference of the two integral tails
    const += -(6 - 1) / (2e5 * math.log(2e5))
    t0 = time.time()
    B = _B_numba(gs.astype(np.int64), pr, logf4, logf2, const)
    return dict(g=gs, S2=S2, A=A, B=B, seconds=time.time() - t0)


def gap_law(L, tab, model: str):
    """Normalised gap distribution P(g) over tab['g'] at height e^L (L scalar or array -> rows)."""
    L = np.atleast_1d(np.asarray(L, float))[:, None]
    g = tab["g"][None, :].astype(float); S2 = tab["S2"][None, :]; A = tab["A"][None, :]
    if model == "C":
        # Cramer: P(gap = g) on all integers g >= 1 folded to even bins (g-1, g)
        q = 1 - 1 / L
        f = q ** (g - 2) * (1 - q ** 2)  # P(gap in {g-1, g})
    elif model == "G0":
        f = S2 * np.exp(-g / L)
    elif model == "HL1":
        f = S2 * np.exp(-A / L)
    elif model == "HL2":
        B = tab["B"][None, :]
        f = S2 * np.exp(-A / L + (B - A ** 2 / 2) / L ** 2)
    else:
        raise ValueError(model)
    return f / f.sum(axis=1, keepdims=True)


def tails(P):
    """T[i, j] = P(gap >= g_j) from the gap law rows."""
    return np.cumsum(P[:, ::-1], axis=1)[:, ::-1]


# ------------------------------------------------------------------ Granville-type sieved model
@njit(parallel=True, cache=True)
def _gs_hist(cop, P, jmax, kmax, nthreads):
    """H[t, k, j]: #coprime n (mod P) with N(n, 2j) = k (coprimes strictly inside (n, n+2j))."""
    D = np.zeros((nthreads, kmax + 2, jmax + 2), np.int64)
    chunk = (P + nthreads - 1) // nthreads
    for t in prange(nthreads):
        lo = t * chunk
        hi = min(P, lo + chunk)
        for n in range(lo, hi):
            if not cop[n]:
                continue
            k = 0
            prev = 0          # offset of the k-th coprime (d_0 = 0)
            d = 2
            while True:
                if d > 2 * jmax or cop[n + d]:
                    # N(n, G) = k for prev < G <= d, i.e. j in [prev/2 + 1, d/2]
                    a = prev // 2 + 1
                    b = min(d // 2, jmax)
                    if a <= b and k <= kmax:
                        D[t, k, a] += 1
                        D[t, k, b + 1] -= 1
                    if d > 2 * jmax:
                        break
                    k += 1
                    prev = d
                d += 2
    return D


def granville_hist(y: int, gmax: int = GM, nthreads: int = 8) -> dict:
    """Exact over one period: distribution of the number of y-rough integers inside (n, n+G), n y-rough."""
    ps = [int(p) for p in simple_sieve(y + 1) if p <= y]
    P = 1
    for p in ps:
        P *= p
    m = np.arange(P + gmax + 2)
    cop = np.ones(m.size, np.bool_)
    for p in ps:
        cop[m % p == 0] = False
    jmax = gmax // 2
    dens = np.prod([1 - 1 / p for p in ps])
    kmax = int(gmax * dens * 1.6) + 40
    t0 = time.time()
    D = _gs_hist(cop, P, jmax, kmax, nthreads).sum(0)
    H = np.cumsum(D, axis=1)[:, 1:jmax + 1]       # [k, j-1] for G = 2j
    phi = int(cop[:P].sum())
    assert (H.sum(0) == phi).all()
    c = 1 / dens
    return dict(y=y, P=P, phi=phi, c=c, H=H, G=2 * np.arange(1, jmax + 1), seconds=time.time() - t0)


def granville_tail(gh: dict, L):
    """T(G; L) = P(no prime in (n, n+G) | n prime) in the sieved model, rows over L."""
    L = np.atleast_1d(np.asarray(L, float))
    q = 1 - gh["c"] / L
    k = np.arange(gh["H"].shape[0])
    W = q[:, None] ** k[None, :]                   # [L, k]
    return (W @ gh["H"]) / gh["phi"]               # [L, G]


# ------------------------------------------------------------------ analysis
MODELS = ("C", "G0", "HL1", "HL2")
EULER_GAMMA = 0.5772156649015329


class Grid:
    """T(G; L) on an L grid for one model, with cumulative N_G(e^L) = int T e^L / L dL."""

    def __init__(self, T, Ls, G):
        self.T, self.Ls, self.G = T, Ls, G
        w = T * (np.exp(Ls) / Ls)[:, None]
        dL = np.diff(Ls)[:, None]
        self.N = np.vstack([np.zeros((1, T.shape[1])), np.cumsum(0.5 * (w[1:] + w[:-1]) * dL, axis=0)])

    def gi(self, G):
        return int(G) // 2 - 1

    def N_at(self, G, x):
        """Expected number of gaps >= G starting below x."""
        return float(np.interp(math.log(x), self.Ls, self.N[:, self.gi(G)]))

    def T_at(self, G, L):
        return float(np.interp(L, self.Ls, self.T[:, self.gi(G)]))


def make_grids(tab, ghs=(), Lmin=2.5, Lmax=60.0, dL=0.01) -> dict:
    Ls = np.arange(Lmin, Lmax + dL / 2, dL)
    out = {}
    for m in MODELS:
        out[m] = Grid(tails(gap_law(Ls, tab, m)), Ls, tab["g"])
    for gh in ghs:
        n = gh["H"].shape[1]
        T = np.zeros((Ls.size, tab["g"].size))
        Lc = np.maximum(Ls, gh["c"] * 1.0001)
        T[:, :n] = granville_tail(gh, Lc)
        out[f"GS{gh['y']}"] = Grid(T, Ls, tab["g"])
    return out


def test_H1(grids, recs, kmin=19, kmax=80):
    rs = [r for r in recs if kmin <= r["k"] <= kmax]
    res = {}
    for m, gr in grids.items():
        lu = np.array([math.log(gr.N_at(r["g"], r["p"])) for r in rs])
        n = lu.size
        z = (lu.mean() + EULER_GAMMA) / (math.pi / math.sqrt(6) / math.sqrt(n))
        jk = np.array([np.delete(lu, i).mean() for i in range(n)])
        se_jk = math.sqrt((n - 1) / n * ((jk - jk.mean()) ** 2).sum())
        res[m] = dict(mean_lnU=float(lu.mean()), z=float(z), se_jackknife=se_jk,
                      z_jackknife=float((lu.mean() + EULER_GAMMA) / se_jk), lnU=lu.tolist(),
                      passes=bool(abs(z) < 3))
    return res


def record_count(gr, R, a, b):
    """Expected number of new records in (a, b] given current record R at a (Poisson model)."""
    La, Lb = math.log(a), math.log(b)
    m = (gr.Ls >= La) & (gr.Ls <= Lb)
    Ls = gr.Ls[m]
    tot = 0.0
    for j, G in enumerate(gr.G):
        if G <= R:
            continue
        Texact = gr.T[m, j] - (gr.T[m, j + 1] if j + 1 < gr.T.shape[1] else 0.0)
        Na = np.interp(La, gr.Ls, gr.N[:, j])
        surv = np.exp(-(gr.N[m, j] - Na))
        f = Texact * surv * np.exp(Ls) / Ls
        tot += float(np.trapezoid(f, Ls))
    return tot


def test_H2(grids, a=2 ** 64, b=10 ** 20, R=1550, Mobs=1724, nrec_obs=4):
    res = {}
    for m, gr in grids.items():
        F = lambda G: math.exp(-(gr.N_at(G, b) - gr.N_at(G, a)))
        u = F(Mobs)                                  # P(max < Mobs)
        u_hi = F(Mobs + 2)                           # P(max <= Mobs)
        Gs = np.arange(R + 2, 2400, 2)
        cdf = np.array([F(G) for G in Gs])           # P(max < G) for max>R part
        med = int(Gs[np.searchsorted(cdf, 0.5)])
        res[m] = dict(u=u, u_le=u_hi, median_max=med, expected_records=record_count(gr, R, a, b),
                      rejected=bool(u_hi < 0.01 or u > 0.99))
    return res


def forecast(grids, x0, Gs=(1856, 1900, 2000, 2200)):
    """Median and 10-90% range of the first occurrence of a gap >= G after x0 (none known before)."""
    res = {}
    for m, gr in grids.items():
        row = {}
        for G in Gs:
            j = gr.gi(G)
            N0 = np.interp(math.log(x0), gr.Ls, gr.N[:, j])
            d = gr.N[:, j] - N0
            q = {}
            for name, target in (("p10", -math.log(0.9)), ("median", math.log(2)), ("p90", -math.log(0.1))):
                i = np.searchsorted(d, target)
                q[name] = float(math.exp(gr.Ls[i])) if i < d.size and d[-1] >= target else None
            row[str(G)] = q
        res[m] = row
    return res


def block_pit(grids, wins, seed=1):
    """Randomised PIT of each block maximum: P(M < G) = exp(-n_b T(G; L_b))."""
    rng = np.random.default_rng(seed)
    res = {}
    V = None
    for m, gr in grids.items():
        us = []
        rng = np.random.default_rng(seed)
        for w in wins:
            nb = w["gmax"].size
            for b in range(nb):
                L = math.log(w["H"] + (b + 0.5) * w["blk"])
                n = w["count"][b]; G = int(w["gmax"][b])
                lo = math.exp(-n * gr.T_at(G, L))
                hi = math.exp(-n * gr.T_at(G + 2, L))
                us.append(lo + rng.random() * (hi - lo))
        us = np.array(us)
        from scipy.stats import kstest
        ks = kstest(us, "uniform")
        res[m] = dict(mean_u=float(us.mean()), ks_D=float(ks.statistic), ks_p=float(ks.pvalue),
                      passes=bool(ks.pvalue > 0.01), u=us.tolist())
    return res


# ------------------------------------------------------------------ method 3: extreme values
def load_windows(d):
    import glob
    wins = []
    for f in sorted(glob.glob(f"{d}/m_*.npz")):
        z = np.load(f)
        wins.append({k: (int(z[k]) if z[k].ndim == 0 else z[k]) for k in z.files})
    wins.sort(key=lambda w: w["H"])
    return wins


def gev_fits(wins, seed=2):
    """Per-window GEV (and Gumbel) ML fits to dequantised block maxima."""
    from scipy.stats import genextreme, gumbel_r
    rng = np.random.default_rng(seed)
    out = []
    for w in wins:
        x = w["gmax"] + rng.uniform(-1, 1, w["gmax"].size)
        c, loc, sc = genextreme.fit(x)
        # standard errors of xi by parametric bootstrap (small)
        bs = []
        for _ in range(60):
            xb = genextreme.rvs(c, loc, sc, size=x.size, random_state=rng)
            bs.append(genextreme.fit(xb)[0])
        mu, beta = gumbel_r.fit(x)
        L = math.log(w["H"] + w["W"] / 2)
        nb = float(np.mean(w["count"]))
        out.append(dict(H=w["H"], L=L, n_b=nb, xi=float(-c), xi_se=float(np.std(bs)), mu=float(mu), beta=float(beta),
                        m=float(mu - beta * math.log(nb)), mean_max=float(w["gmax"].mean()), top=int(w["gmax"].max())))
    xi = np.array([f["xi"] for f in out]); se = np.array([f["xi_se"] for f in out])
    wgt = 1 / se ** 2
    pooled = dict(xi=float((xi * wgt).sum() / wgt.sum()), se=float(1 / math.sqrt(wgt.sum())))
    return out, pooled


def evt_tail_fit(fits):
    """Fit beta(L) = b0 + b1 L and m(L) = m0 + m1 L + m2 L^2 (Gumbel: n T(G) = exp(-(G - mu)/beta))."""
    L = np.array([f["L"] for f in fits]); beta = np.array([f["beta"] for f in fits]); m = np.array([f["m"] for f in fits])
    cb = np.polyfit(L, beta, 1)
    cm = np.polyfit(L, m, 2)
    return dict(beta=cb.tolist(), m=cm.tolist())


def evt_grid(fit, G, Lmin=2.5, Lmax=60.0, dL=0.01):
    Ls = np.arange(Lmin, Lmax + dL / 2, dL)
    beta = np.polyval(fit["beta"], Ls)[:, None]
    m = np.polyval(fit["m"], Ls)[:, None]
    T = np.minimum(1.0, np.exp(-(G[None, :] - m) / beta))
    return Grid(T, Ls, G)


@njit(parallel=True, cache=True)
def _C_numba(gs, primes, logf5, logf2, const):
    """C(g) = sum_{0<a<b<c<g} S(0,a,b,c,g)/S(0,g) over even a, b, c (third factorial moment / 3!)."""
    out = np.zeros(gs.shape[0])
    for gi in prange(gs.shape[0]):
        g = gs[gi]
        npg = 0
        while npg < primes.shape[0] and primes[npg] <= g:
            npg += 1
        lp2 = 0.0
        for j in range(npg):
            p = primes[j]
            lp2 += logf2[j, 1 if g % p == 0 else 2]
        tot = 0.0
        res = np.empty(4, np.int64)
        for a in range(2, g, 2):
            for b in range(a + 2, g, 2):
                for c in range(b + 2, g, 2):
                    lg = math.log(8.0) + const[gi] - lp2
                    ok = True
                    for j in range(npg):
                        p = primes[j]
                        res[0] = a % p; res[1] = b % p; res[2] = c % p; res[3] = g % p
                        nu = 1
                        for u in range(4):
                            r = res[u]
                            if r == 0:
                                continue
                            new = True
                            for v in range(u):
                                if res[v] == r:
                                    new = False
                                    break
                            if new:
                                nu += 1
                        if nu >= p:
                            ok = False
                            break
                        lg += logf5[j, nu]
                    if ok:
                        tot += math.exp(lg)
        out[gi] = tot
    return out


def third_order(gmax: int = 300) -> dict:
    """C(g) and the third factorial cumulant k3 = C - A B + A^3/3 for even g <= gmax."""
    from .anomaly import _PR
    tab = model_tables(gmax)
    gs = tab["g"]
    pr = _PR[(_PR > 2) & (_PR <= gmax)].astype(np.int64)
    logf5 = np.zeros((pr.size, 6)); logf2 = np.zeros((pr.size, 3))
    for j, p in enumerate(pr):
        for nu in range(1, 6):
            if nu < p:
                logf5[j, nu] = math.log1p(-nu / p) - 5 * math.log1p(-1 / p)
        for nu in range(1, 3):
            logf2[j, nu] = math.log1p(-nu / p) - 2 * math.log1p(-1 / p)
    P = _PR[_PR > 5].astype(float)
    f = (np.log1p(-5 / P) - 5 * np.log1p(-1 / P)) - (np.log1p(-2 / P) - 2 * np.log1p(-1 / P))
    cs = np.concatenate([[0.0], np.cumsum(f)])
    const = np.array([cs[-1] - cs[np.searchsorted(P, g, side="right")] for g in gs])
    const += -(10 - 1) / (2e5 * math.log(2e5))
    C = _C_numba(gs.astype(np.int64), pr, logf5, logf2, const)
    k3 = C - tab["A"] * tab["B"] + tab["A"] ** 3 / 3
    return dict(g=gs, A=tab["A"], B=tab["B"], C=C, k2=tab["B"] - tab["A"] ** 2 / 2, k3=k3)


# ------------------------------------------------------------------ driver
def hl3_tables(tab, k3fit):
    """Extend tab with an extrapolated third cumulant k3(g) = g (a ln^2 g + b ln g + c) (post hoc)."""
    g = tab["g"].astype(float)
    lg = np.log(g)
    a, b, c = k3fit
    t = dict(tab)
    t["K3"] = g * (a * lg ** 2 + b * lg + c)
    return t


def gap_law3(L, tab):
    L = np.atleast_1d(np.asarray(L, float))[:, None]
    S2 = tab["S2"][None, :]; A = tab["A"][None, :]; B = tab["B"][None, :]; K3 = tab["K3"][None, :]
    f = S2 * np.exp(-A / L + (B - A ** 2 / 2) / L ** 2 - K3 / L ** 3)
    return f / f.sum(axis=1, keepdims=True)


def fit_k3(t3, gmin=60):
    g = t3["g"].astype(float); m = g >= gmin
    lg = np.log(g[m])
    X = np.vstack([lg ** 2, lg, np.ones_like(lg)]).T
    coef, *_ = np.linalg.lstsq(X, t3["k3"][m] / g[m], rcond=None)
    return coef.tolist()


def run(out_dir: str, quick: bool = False, data_dir: str | None = None) -> dict:
    """Whole study M1. quick: tiny windows and tables (CI smoke test)."""
    import json, os
    os.makedirs(out_dir, exist_ok=True)
    recs = records()
    res = dict(records=recs)
    if quick:
        wins = [window_maxima(2 * 10 ** 9, 10 ** 9, 10 ** 8)]
        tab = model_tables(400)
        ghs = [granville_hist(13, 400)]
        g = make_grids(tab, ghs, Lmax=30)
        rs = [r for r in recs if r["k"] >= 19 and r["g"] <= 380]
        res["H1"] = {m: v["mean_lnU"] for m, v in test_H1(g, rs, 19, 85).items()}
        res["H3b"] = {m: v["ks_p"] for m, v in block_pit(g, wins).items()}
        json.dump(res, open(f"{out_dir}/quick.json", "w"), indent=1)
        return res
    raise SystemExit("full run: see scripts in docs/research/MAXGAP.md (python -m nprime.maxgaps_full)")

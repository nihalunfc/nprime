"""Study ABC1: the abc conjecture by three routes.

Method 1  exhaustive search for every abc hit (rad(abc) < c) with c < X (numba).
Method 2  a local, prime-by-prime model for D = ln(abc / rad(abc)); expected counts with no
          parameter fitted to abc data, compared with the reference counts (OEIS A216370).
Method 3  perfect powers: Hall triples x^3 - y^2 = k with |k| <= sqrt(x) read as abc triples.

Pre-registration: docs/research/ABC_PREREG.md.  Results: docs/research/ABC.md.
"""
from __future__ import annotations

import json
import math
import time

import numpy as np
from numba import njit, prange

# Number of abc hits with c < 10^n, n = 1..18 (Reken mee met ABC / ABC@Home). n = 1..17 as in OEIS A216370;
# n = 18 is the project's table value 14482065 (A216370 lists 14482059).
A216370 = [1, 6, 31, 120, 418, 1268, 3499, 8987, 22316, 51677, 116978, 252856, 528275,
           1075319, 2131671, 4119410, 7801334, 14482065]


# ----------------------------------------------------------------------------- Method 1
@njit(cache=True)
def rad_sieve(X):
    """rad(n) for 0 <= n <= X (uint32; X < 2^32)."""
    rad = np.ones(X + 1, dtype=np.uint32)
    comp = np.zeros(X + 1, dtype=np.uint8)
    for p in range(2, X + 1):
        if comp[p] == 0:
            for m in range(p, X + 1, p):
                rad[m] *= p
                comp[m] = 1
    rad[0] = 0
    return rad


@njit(cache=True)
def _gcd(a, b):
    while b:
        a, b = b, a % b
    return a


@njit(parallel=True, cache=True)
def _search(rad, X, xs, rx, gnext, out_a, out_c, nchunk):
    """xs: integers with small radical sorted by (radical, value); gnext[i] = start of the next radical group."""
    nx = len(xs)
    cap = out_a.shape[1]
    cnt = np.zeros(nchunk, dtype=np.int64)
    span = (X + nchunk - 1) // nchunk
    for ch in prange(nchunk):
        lo = max(3, ch * span)
        hi = min(X, (ch + 1) * span)      # c < X (c = X itself is not searched)
        nh = 0
        for c in range(lo, hi):
            rc = np.int64(rad[c])
            if 2 * rc >= c:
                continue
            i = 0
            while i < nx:
                r = rx[i]
                if r * r * rc >= c:
                    break
                x = xs[i]
                if x >= c:
                    i = gnext[i]
                    continue
                y = c - x
                ry = np.int64(rad[y])
                i += 1
                if r * ry * rc >= c:
                    continue
                if _gcd(x, y) != 1:
                    continue
                if ry * ry * rc < c and y < x:
                    continue
                if nh < cap:
                    out_a[ch, nh] = min(x, y)
                    out_c[ch, nh] = c
                nh += 1
        cnt[ch] = nh
    return cnt


def search(X, cap=20_000):
    """All abc hits with c < X: arrays a, b, c, q (sorted by c)."""
    t0 = time.time()
    rad = rad_sieve(X)
    rmax = int(math.isqrt(X // 2)) + 2
    small = np.nonzero(rad[1:] <= rmax)[0] + 1
    order = np.argsort(rad[small], kind="stable")
    xs = small[order].astype(np.int64)
    rx = rad[xs].astype(np.int64)
    gnext = np.empty(len(xs), dtype=np.int64)
    j = len(xs)
    for i in range(len(xs) - 1, -1, -1):
        if i + 1 < len(xs) and rx[i + 1] != rx[i]:
            j = i + 1
        gnext[i] = j
    nchunk = 256
    out_a = np.zeros((nchunk, cap), dtype=np.int64)
    out_c = np.zeros((nchunk, cap), dtype=np.int64)
    cnt = _search(rad, X, xs, rx, gnext, out_a, out_c, nchunk)
    if cnt.max() > cap:
        raise RuntimeError("raise cap")
    a = np.concatenate([out_a[i, :cnt[i]] for i in range(nchunk)])
    c = np.concatenate([out_c[i, :cnt[i]] for i in range(nchunk)])
    b = c - a
    k = rad[a].astype(np.float64) * rad[b].astype(np.float64) * rad[c].astype(np.float64)
    q = np.log(c.astype(np.float64)) / np.log(k)
    return dict(a=a, b=b, c=c, q=q, rad=k, seconds=time.time() - t0, X=X)


# ----------------------------------------------------------------------------- Method 2
def _primes(n):
    s = np.ones(n + 1, bool)
    s[:2] = False
    for i in range(2, int(n ** 0.5) + 1):
        if s[i]:
            s[i * i::i] = False
    return np.nonzero(s)[0]


def law_of_D(T=100.0, h=0.004, P=100_000):
    """Grid pmf f[j] = P(D in bin j) (D ~ j*h), plus mass beyond T, under the local model."""
    N = int(T / h) + 1
    f = np.zeros(N)
    f[0] = 1.0
    beyond = 0.0
    for p in _primes(P):
        p = float(p)
        lp = math.log(p)
        g = f * (1.0 - 3.0 / (p * (p + 1.0)))           # V_p <= 1: no contribution
        add_beyond = 0.0
        j = 2
        while True:
            prob = 3.0 * p ** (-j) * (p - 1.0) / (p + 1.0)  # P(V_p = j), j >= 1
            if prob < 1e-60:
                break
            s = int(round((j - 1) * lp / h))
            if s >= N:
                add_beyond += prob
            else:
                g[s:] += prob * f[:N - s]
                add_beyond += prob * f[N - s:].sum()
            j += 1
        beyond = beyond + add_beyond  # mass that leaves the grid stays beyond (D only grows)
        f = g
    # primes above P: V_p = 2 with rate 3/p^2, density of primes 1/ln p -> Levy density 3 e^{-u}/u
    u = np.arange(N) * h
    nu = np.where(u > math.log(P), 3.0 * np.exp(-u) / np.maximum(u, 1e-9) * h, 0.0)
    lam = nu.sum()
    conv = np.convolve(f, nu)[:N]
    f = (1.0 - lam) * f + conv
    return dict(h=h, T=T, f=f, beyond=beyond, P=P)


def tail_S(law):
    """S(t) = P(D > t) on the grid (t = j*h)."""
    f = law["f"]
    S = np.cumsum(f[::-1])[::-1] - f + law["beyond"]
    return S


def model_count(X, law, lam=1.0, A0=1000, nu_=600, nw=1500):
    """Expected number of coprime a < b, c = a + b <= X with D > ln(ab) + (1 - 1/lam) ln c."""
    h = law["h"]
    S = tail_S(law)

    def Sof(t):
        j = np.clip((t / h).astype(np.int64), 0, len(S) - 1)
        return np.where(t / h >= len(S) - 1, law["beyond"], S[j])

    lnX = math.log(X)
    tot = 0.0
    # small a: exact integers with coprime density phi(a)/a
    amax = min(A0, int(X // 2))
    phi = np.arange(amax + 1, dtype=np.float64)
    for p in _primes(max(amax, 2)):
        phi[p::p] *= (1 - 1 / p)
    for a in range(1, amax + 1):
        if a >= X - a:
            break
        w = np.linspace(math.log(a + 0.5), math.log(X - a), nw)
        b = np.exp(w)
        c = a + b
        t = math.log(a) + w + (1 - 1 / lam) * np.log(c)
        integrand = Sof(t) * b
        tot += phi[a] / a * np.trapezoid(integrand, w)
    if X / 2 > A0 + 1:
        uu = np.linspace(math.log(A0 + 0.5), math.log(X / 2), nu_)
        inner = np.zeros(nu_)
        for i, u_ in enumerate(uu):
            a = math.exp(u_)
            w = np.linspace(u_, math.log(X - a), nw)
            b = np.exp(w)
            t = u_ + w + (1 - 1 / lam) * np.log(a + b)
            inner[i] = np.trapezoid(Sof(t) * b, w)
        tot += 6 / math.pi ** 2 * np.trapezoid(inner * np.exp(uu), uu)
    return float(tot)


# ----------------------------------------------------------------------------- Method 3
@njit(parallel=True, cache=True)
def _hall(x0, x1, U, out):
    """x in [x0, x1): record (x, k) with 0 < |x^3 - y^2| = |k| <= U sqrt(x); uint64 wrap arithmetic is exact."""
    nchunk = 64
    span = (x1 - x0 + nchunk - 1) // nchunk
    cnt = np.zeros(nchunk, dtype=np.int64)
    cap = out.shape[1]
    for ch in prange(nchunk):
        lo = x0 + ch * span
        hi = min(x1, lo + span)
        for x in range(lo, hi):
            xf = float(x)
            y0 = np.int64(xf * math.sqrt(xf))
            x3 = np.uint64(x) * np.uint64(x) * np.uint64(x)
            lim = U * math.sqrt(xf)
            for y in range(y0 - 3, y0 + 4):
                if y <= 0:
                    continue
                k = np.int64(x3 - np.uint64(y) * np.uint64(y))
                if k != 0 and abs(k) <= lim:
                    j = cnt[ch]
                    if j < cap:
                        out[ch, j, 0] = x
                        out[ch, j, 1] = y
                        out[ch, j, 2] = k
                    cnt[ch] = j + 1
    return cnt


def hall_search(X, U=1.0, cap=4096):
    out = np.zeros((64, cap, 3), dtype=np.int64)
    cnt = _hall(2, X + 1, U, out)
    if cnt.max() > cap:
        raise RuntimeError("raise cap")
    rows = [tuple(int(v) for v in out[i, j]) for i in range(64) for j in range(cnt[i])]
    return sorted(rows)


def _rad_int(n):
    from sympy import factorint
    r = 1
    for p in factorint(abs(int(n))):
        r *= p
    return r


def hall_triples(rows):
    """Each (x, y, k): abc triple from y^2 + k = x^3 (or x^3 + |k| = y^2), primitive only."""
    res = []
    for x, y, k in rows:
        if math.gcd(x, y) != 1:
            continue
        X3, Y2 = x ** 3, y * y
        a, b, c = (abs(k), Y2, X3) if k > 0 else (abs(k), X3, Y2)
        g = math.gcd(a, b)
        a, b, c = a // g, b // g, c // g
        R = _rad_int(a) * _rad_int(b) * _rad_int(c)
        q = math.log(c) / math.log(R)
        r = math.sqrt(x) / abs(k)
        bound = 3 / (3 - math.log(r) / math.log(x)) if r > 0 else 0
        res.append(dict(x=x, y=y, k=k, hall_ratio=r, q=q, q_bound=bound, a=a, b=b, c=c))
    return res


# ----------------------------------------------------------------------------- fits / study
def growth_fits(counts=A216370, fit=range(4, 13), hold=range(13, 19)):
    n = np.arange(1, len(counts) + 1)
    lnX = n * math.log(10)
    y = np.log(np.array(counts, float))
    forms = {
        "power": lambda L: L,
        "exp_sqrt_log_over_loglog": lambda L: np.sqrt(L / np.log(L)),
        "exp_sqrt_log": lambda L: np.sqrt(L),
    }
    fi = np.array([i - 1 for i in fit])
    ho = np.array([i - 1 for i in hold])
    out = {}
    for name, g in forms.items():
        G = g(lnX)
        A = np.vstack([np.ones_like(G), G]).T
        coef, *_ = np.linalg.lstsq(A[fi], y[fi], rcond=None)
        pred = A @ coef
        out[name] = dict(lnA=float(coef[0]), slope=float(coef[1]),
                         fit_max_abs_log_err=float(np.max(np.abs(pred[fi] - y[fi]))),
                         hold_max_abs_log_err=float(np.max(np.abs(pred[ho] - y[ho]))),
                         hold_pred=[float(math.exp(v)) for v in pred[ho]])
    loc = [float((y[i + 1] - y[i]) / math.log(10)) for i in range(len(y) - 1)]
    return dict(forms=out, local_exponent=loc)


def study(out=None, quick=False, hits=None):
    """Run H1-H6.  hits: optional .npz from an earlier search(10^9) (a, c, q, rad)."""
    t0 = time.time()
    X = 10 ** 6 if quick else 10 ** 9
    nmax = 7 if quick else 18
    res = dict(quick=quick, X=X)
    # ---- Method 1
    if hits:
        z = np.load(hits)
        s = dict(a=z["a"], c=z["c"], q=z["q"], rad=z["rad"], seconds=None)
        s["b"] = s["c"] - s["a"]
    else:
        s = search(X)
    c = s["c"]
    dec = [int(np.sum(c < 10 ** n)) for n in range(1, int(round(math.log10(X))) + 1)]
    ref = A216370[:len(dec)]
    top = np.argsort(-s["q"])[:25]
    res["H1"] = dict(counts=dec, reference=ref, exact_match=dec == ref, seconds=s["seconds"], n_hits=int(len(c)),
                     top=[dict(a=int(s["a"][i]), b=int(s["b"][i]), c=int(s["c"][i]), q=float(s["q"][i])) for i in top])
    lams = [1.1, 1.2, 1.3, 1.4, 1.5]
    res["tail_counts"] = {str(l): int(np.sum(s["q"] > l)) for l in lams}
    res["tail_counts_by_decade"] = {str(l): [int(np.sum((s["q"] > l) & (c < 10 ** n))) for n in range(1, len(dec) + 1)] for l in lams}
    k = s["rad"]
    lk = np.log(k)
    rho = np.log(c / k) / (4 * np.sqrt(3 * lk / np.log(lk)))
    i = int(np.argmax(rho))
    merit = (s["q"] - 1) ** 2 * lk * np.log(lk)
    j = int(np.argmax(merit))
    res["H6"] = dict(max_rho=float(rho[i]), at=dict(a=int(s["a"][i]), b=int(s["b"][i]), c=int(c[i]), q=float(s["q"][i])),
                     merit_max=float(merit[j]), merit_at=dict(a=int(s["a"][j]), b=int(s["b"][j]), c=int(c[j]), q=float(s["q"][j])),
                     n_rho_above_1=int(np.sum(rho > 1)))
    res["q_hist"] = np.histogram(s["q"], bins=np.linspace(1, 1.65, 66))[0].tolist()
    res["per_decade_max_q"] = [float(s["q"][(c >= 10 ** (n - 1)) & (c < 10 ** n)].max()) if np.any((c >= 10 ** (n - 1)) & (c < 10 ** n)) else None
                               for n in range(1, len(dec) + 1)]
    # where hits sit: share with a < 10, split by decade of a (c < X)
    res["by_a_decade"] = [int(np.sum((s["a"] >= 10 ** d) & (s["a"] < 10 ** (d + 1)))) for d in range(0, len(dec))]
    # ---- Method 2: three model versions, none fitted
    ref_n = A216370[:nmax]
    law = law_of_D(T=100.0, h=0.004, P=100_000) if not quick else law_of_D(T=40.0, h=0.01, P=10_000)
    m0 = [model_count(10 ** n, law) for n in range(1, nmax + 1)]
    SM = SizeModel(T=44.0, h=0.05, P=30_000) if not quick else SizeModel(T=20.0, h=0.1, P=3000)
    m1 = [SM.count(10 ** n) for n in range(1, nmax + 1)]
    EM = ExclusiveModel(T=44.0, h=0.1, P=30_000) if not quick else ExclusiveModel(T=20.0, h=0.1, P=3000)
    sw = EM.sweep(10 ** nmax)
    m2 = [EM.at(sw, 10 ** n) for n in range(1, nmax + 1)]

    def judge(m):
        r = [x / y for x, y in zip(m, ref_n)]
        band = all(2 / 3 <= x <= 1.5 for x in r[3:])
        drift = r[-1] / r[5] if len(r) > 5 else None
        dpass = drift is not None and 1 / 1.5 < drift < 1.5
        loc = [math.log(r[n + 1] / r[n]) / math.log(10) for n in range(5, len(r) - 1)]
        return dict(model=m, ratio=r, band_pass=band, drift_6_to_max=drift, drift_pass=dpass,
                    passed=band and dpass, mean_log10_drift_per_decade=float(np.mean(loc)) if loc else None)
    res["H2"] = dict(reference=ref_n, simple=judge(m0), size_aware=judge(m1), exclusive=judge(m2))
    # ---- H3 growth law (reference counts only) and the same fits on the model curves
    g = growth_fits()
    best = min(g["forms"], key=lambda k_: g["forms"][k_]["hold_max_abs_log_err"])
    pe = g["forms"]["power"]["hold_max_abs_log_err"]
    be = g["forms"][best]["hold_max_abs_log_err"]
    g["best"] = best
    g["passed"] = best != "power" and pe >= 2 * be
    if not quick:
        g["model_local_exponent"] = {nm: [float(math.log10(m[n + 1] / m[n])) for n in range(len(m) - 1)]
                                     for nm, m in (("simple", m0), ("size_aware", m1), ("exclusive", m2))}
    res["H3"] = g
    # ---- H4 quality tail at X (size-aware model, as registered in A1) and exclusive model for comparison
    h4 = {}
    for l in [1.1, 1.2, 1.3, 1.4]:
        ms = SM.count(X, lam=l)
        swl = EM.sweep(X, lam=l)
        me = EM.at(swl, X)
        o = res["tail_counts"][str(l)]
        h4[str(l)] = dict(observed=o, size_aware=ms, exclusive=me, ratio_size=o / ms if ms > 0 else None,
                          ratio_exclusive=o / me if me > 0 else None)
    conv = {}
    if not quick:
        lb = law_big()
        for l in [1.2, 1.4]:
            conv[str(l)] = {str(e): model_count(10.0 ** e, lb, lam=l) for e in (9, 18, 30, 50, 100)}
    res["H4"] = dict(rows=h4, passed=all(r["ratio_size"] and 0.5 <= r["ratio_size"] <= 2 for r in h4.values()),
                     totals_simple_model=conv)
    # ---- Method 3: Hall triples
    HX = 10 ** 6 if quick else 10 ** 9
    rows = hall_search(HX, U=1.0)
    tri = hall_triples(rows)
    ok = all(t["q"] >= t["q_bound"] - 1e-12 for t in tri)
    per = {}
    for t in tri:
        d = int(math.floor(math.log10(t["x"])))
        per[d] = max(per.get(d, 0), t["q"])
    best_h = sorted(tri, key=lambda t: -t["hall_ratio"])
    for t in best_h:
        for kk in ("a", "b", "c"):
            t[kk] = str(t[kk])
    res["H5"] = dict(X=HX, n_rows=len(rows), n_primitive=len(tri), bound_holds=ok,
                     max_q_per_decade={str(k_): v for k_, v in sorted(per.items())}, all=best_h)
    res["seconds"] = time.time() - t0
    if out:
        import os
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "results.json"), "w") as f:
            json.dump(res, f, indent=1)
    return res


_BIG = {}


def law_big():
    if "law" not in _BIG:
        _BIG["law"] = law_of_D(T=480.0, h=0.02, P=100_000)
    return _BIG["law"]


def summary(r):
    h1, h2, h3, h4, h5 = r["H1"], r["H2"], r["H3"], r["H4"], r["H5"]
    lines = [f"H1 exhaustive to {r['X']:.0e}: {h1['n_hits']} hits, match OEIS = {h1['exact_match']}, best q = {h1['top'][0]['q']:.4f}"]
    for nm in ("simple", "size_aware", "exclusive"):
        lines.append(f"H2 {nm}: ratios " + ", ".join(f"{x:.2f}" for x in h2[nm]["ratio"]) + f"  pass={h2[nm]['passed']}")
    lines += [f"H3 best hold-out form: {h3['best']} pass={h3['passed']}",
              "H4 " + ", ".join(f"q>{k}: {v['observed']} vs {v['size_aware']:.1f}/{v['exclusive']:.1f}" for k, v in h4["rows"].items()) + f" pass={h4['passed']}",
              f"H5 Hall x<={h5['X']:.0e}: {h5['n_primitive']} primitive, bound holds {h5['bound_holds']}",
              f"H6 max rho {r['H6']['max_rho']:.3f}"]
    return "\n".join(lines)



# ----------------------------------------------------------------------------- Method 2' (size-aware)
def joint_law(T=44.0, h=0.05, P=100_000):
    """Per-number joint law J[iM, ie] of M = ln(powerful part) and e = ln(n / rad n) restricted to
    the powerful part, for one member of a random coprime triple (share p^{1-v}/(p+1) of p^v)."""
    N = int(round(T / h)) + 1
    J = np.zeros((N, N))
    J[0, 0] = 1.0
    for p in _primes(P):
        p = float(p)
        lp = math.log(p)
        if 2 * lp > T:
            break
        G = J * (1.0 - 1.0 / (p * (p + 1.0)))
        v = 2
        while v * lp <= T:
            prob = p ** (-v) * (p - 1.0) / (p + 1.0)
            sM = int(round(v * lp / h))
            xe = (v - 1) * lp / h          # split e-shift between neighbouring bins (unbiased)
            se = int(math.floor(xe))
            fr = xe - se
            G[sM:, se:] += prob * (1 - fr) * J[:N - sM, :N - se]
            if se + 1 < N:
                G[sM:, se + 1:] += prob * fr * J[:N - sM, :N - se - 1]
            v += 1
        J = G
    # primes above P with v = 2: rate ~ 1/p^2, prime density 1/ln p -> Levy density e^{-u}/u du (u = ln p)
    u0 = math.log(P)
    G = J.copy()
    lam = 0.0
    j = int(math.ceil(u0 / h))
    while 2 * j * h <= T:
        u = j * h
        w = math.exp(-u) / u * h
        lam += w
        G[2 * j:, j:] += w * J[:N - 2 * j, :N - j]
        j += 1
    G -= lam * J
    return dict(J=G, h=h, T=T, P=P, N=N)


def size_laws(jl):
    """law[iL, ie]: law of e for a number of size ln n = iL*h (condition M <= ln n), normalised."""
    C = np.cumsum(jl["J"], axis=0)
    C = np.maximum(C, 0.0)
    return C / C.sum(axis=1, keepdims=True)


class SizeModel:
    def __init__(self, T=44.0, h=0.05, P=100_000):
        self.jl = joint_law(T=T, h=h, P=P)
        self.h = h
        self.law = size_laws(self.jl)
        self.N = self.law.shape[0]
        # tails per size: S[iL, i] = P(e > i*h) (strict, by bins)
        self.tail = np.cumsum(self.law[:, ::-1], axis=1)[:, ::-1] - self.law
        self._bc = {}

    def idx(self, lnn):
        return min(int(round(lnn / self.h)), self.N - 1)

    def p_exceed(self, ia, ib, ic, t):
        """P(e_a + e_b + e_c > t)."""
        key = (ia, ib)
        ab = self._bc.get(key)
        if ab is None:
            ab = np.convolve(self.law[ia], self.law[ib])
            nz = np.nonzero(ab > 1e-300)[0]
            ab = ab[: nz[-1] + 1] if len(nz) else ab[:1]
            self._bc[key] = ab
            if len(self._bc) > 200_000:
                self._bc.clear()
        k = np.arange(len(ab))
        j = np.floor(t / self.h - k).astype(np.int64)   # e_c bin needed: e_c > t - k h
        sc = self.tail[ic]
        val = np.where(j < 0, 1.0, np.where(j >= self.N, 0.0, sc[np.clip(j, 0, self.N - 1)]))
        return float(np.dot(ab, val))

    def count(self, X, lam=1.0, A0=300, dw=0.05):
        lnX = math.log(X)
        tot = 0.0
        phi = np.arange(A0 + 1, dtype=np.float64)
        for p in _primes(A0):
            phi[p::p] *= (1 - 1 / p)
        for a in range(1, A0 + 1):
            if 2 * a + 1 > X:
                break
            la = math.log(a)
            w = np.arange(math.log(a + 0.5), math.log(X - a), dw)
            if len(w) < 2:
                continue
            vals = np.empty(len(w))
            for i, ww in enumerate(w):
                lc = math.log(a + math.exp(ww))
                t = la + ww + (1 - 1 / lam) * lc
                vals[i] = self.p_exceed(self.idx(la), self.idx(ww), self.idx(lc), t) * math.exp(ww)
            tot += phi[a] / a * np.trapezoid(vals, w)
        if X / 2 > A0 + 1:
            uu = np.arange(math.log(A0 + 0.5), math.log(X / 2), dw)
            inner = np.zeros(len(uu))
            for i, u in enumerate(uu):
                a = math.exp(u)
                w = np.arange(u, math.log(X - a), dw)
                if len(w) < 2:
                    continue
                vals = np.empty(len(w))
                for k_, ww in enumerate(w):
                    lc = math.log(a + math.exp(ww))
                    t = u + ww + (1 - 1 / lam) * lc
                    vals[k_] = self.p_exceed(self.idx(u), self.idx(ww), self.idx(lc), t) * math.exp(ww)
                inner[i] = np.trapezoid(vals, w)
            tot += 6 / math.pi ** 2 * np.trapezoid(inner * np.exp(uu), uu)
        return float(tot)


def size_model_by_a(M, X, a_values, dw=0.05):
    """Size-aware model count for single integers a (coprime density phi(a)/a), c <= X."""
    from sympy import totient
    out = {}
    for a in a_values:
        la = math.log(a)
        w = np.arange(math.log(a + 0.5), math.log(X - a), dw)
        vals = np.array([M.p_exceed(M.idx(la), M.idx(ww), M.idx(math.log(a + math.exp(ww))), la + ww) * math.exp(ww)
                         for ww in w])
        out[a] = float(int(totient(a)) / a * np.trapezoid(vals, w))
    return out


def size_model_a_band(M, X, a_lo, a_hi, dw=0.05):
    """Size-aware model count of hits with a in [a_lo, a_hi) (continuous a, density 6/pi^2), c <= X."""
    a_hi = min(a_hi, X / 2)
    if a_hi <= a_lo:
        return 0.0
    uu = np.arange(math.log(a_lo), math.log(a_hi), dw)
    inner = np.zeros(len(uu))
    for i, u in enumerate(uu):
        a = math.exp(u)
        w = np.arange(u, math.log(X - a), dw)
        if len(w) < 2:
            continue
        vals = np.array([M.p_exceed(M.idx(u), M.idx(ww), M.idx(math.log(a + math.exp(ww))), u + ww) * math.exp(ww)
                         for ww in w])
        inner[i] = np.trapezoid(vals, w)
    return float(6 / math.pi ** 2 * np.trapezoid(inner * np.exp(uu), uu))


# ----------------------------------------------------------------------------- Method 2'' (exclusive small primes)
def _shift_add(G, J, prob, xM, xe, h):
    N = J.shape[0]
    sM = int(round(xM / h))
    xe = xe / h
    se = int(math.floor(xe))
    fr = xe - se
    if sM >= N or se >= N:
        return
    G[sM:, se:] += prob * (1 - fr) * J[:N - sM, :N - se]
    if se + 1 < N:
        G[sM:, se + 1:] += prob * fr * J[:N - sM, :N - se - 1]


def joint_law_base(T=44.0, h=0.1, P=30_000, pmin=5):
    """As joint_law, but only primes >= pmin (2 and 3 are handled exactly by the triple)."""
    N = int(round(T / h)) + 1
    J = np.zeros((N, N))
    J[0, 0] = 1.0
    for p in _primes(P):
        if p < pmin:
            continue
        p = float(p)
        lp = math.log(p)
        if 2 * lp > T:
            break
        G = J * (1.0 - 1.0 / (p * (p + 1.0)))
        v = 2
        while v * lp <= T:
            _shift_add(G, J, p ** (-v) * (p - 1.0) / (p + 1.0), v * lp, (v - 1) * lp, h)
            v += 1
        J = G
    u0 = math.log(P)
    G = J.copy()
    lam = 0.0
    j = int(math.ceil(u0 / h))
    while 2 * j * h <= T:
        u = j * h
        w = math.exp(-u) / u * h
        lam += w
        _shift_add(G, J, w, 2 * u, u, h)
        j += 1
    G -= lam * J
    return G


class ExclusiveModel:
    """Triple model: primes 2, 3 owned by at most one of a, b, c (exactly as in a coprime triple),
    primes >= 5 independent per number; every number's powerful part <= the number."""

    SMALL = (2, 3)

    def __init__(self, T=44.0, h=0.1, P=30_000):
        self.h = h
        base = joint_law_base(T=T, h=h, P=P)
        N = base.shape[0]
        self.N = N
        subsets = [(), (2,), (3,), (2, 3)]
        self.U, self.tail = {}, {}
        for Tset in subsets:
            J = base
            for p in Tset:
                G = np.zeros_like(J)
                pf = float(p)
                pv2 = 1.0 / (pf * (pf + 1.0))
                v = 2
                while v * math.log(pf) <= T:
                    _shift_add(G, J, pf ** (-v) * (pf - 1.0) / (pf + 1.0) / pv2, v * math.log(pf), (v - 1) * math.log(pf), h)
                    v += 1
                J = G
            U = np.maximum(np.cumsum(J, axis=0), 0.0)       # U[iL, ie]: mass with M <= iL*h
            self.U[Tset] = U
            self.tail[Tset] = np.cumsum(U[:, ::-1], axis=1)[:, ::-1] - U   # mass with e > ie*h
        # owner assignments for 2 and 3: owner in {a, b, c, none}
        self.assign = []
        for o2 in range(4):
            for o3 in range(4):
                w = 1.0
                sets = [[], [], []]
                for p, o in ((2, o2), (3, o3)):
                    pv2 = 1.0 / (p * (p + 1.0))
                    if o == 3:
                        w *= 1 - 3 * pv2
                    else:
                        w *= pv2
                        sets[o].append(p)
                self.assign.append((w, tuple(tuple(s) for s in sets)))
        self._ab = {}

    def idx(self, lnn):
        return min(int(round(lnn / self.h)), self.N - 1)

    def p_exceed(self, ia, ib, ic, t):
        num = den = 0.0
        h = self.h
        for w, (Ta, Tb, Tc) in self.assign:
            mass = self.U[Ta][ia].sum() * self.U[Tb][ib].sum() * self.U[Tc][ic].sum()
            if mass <= 0:
                continue
            den += w * mass
            key = (ia, Ta, ib, Tb)
            ab = self._ab.get(key)
            if ab is None:
                ab = np.convolve(self.U[Ta][ia], self.U[Tb][ib])
                nz = np.nonzero(ab > 1e-300)[0]
                ab = ab[: nz[-1] + 1] if len(nz) else ab[:1]
                self._ab[key] = ab
            k = np.arange(len(ab))
            j = np.floor(t / h - k).astype(np.int64)
            sc = self.tail[Tc][ic]
            tot_c = self.U[Tc][ic].sum()
            val = np.where(j < 0, tot_c, np.where(j >= self.N, 0.0, sc[np.clip(j, 0, self.N - 1)]))
            num += w * float(np.dot(ab, val))
        return num / den if den > 0 else 0.0

    def sweep(self, Xmax, lam=1.0, A0=300, dw=0.1):
        """One pass over (a, b); returns f(X) = expected count with c <= X, as arrays (lnc, weight)."""
        lnc_all, wt_all = [], []
        phi = np.arange(A0 + 1, dtype=np.float64)
        for p in _primes(A0):
            phi[p::p] *= (1 - 1 / p)
        lnXm = math.log(Xmax)
        for a in range(1, A0 + 1):
            la = math.log(a)
            w = np.arange(math.log(a + 0.5), math.log(Xmax), dw)
            for ww in w:
                lc = math.log(a + math.exp(ww))
                if lc > lnXm:
                    break
                t = la + ww + (1 - 1 / lam) * lc
                lnc_all.append(lc)
                wt_all.append(phi[a] / a * self.p_exceed(self.idx(la), self.idx(ww), self.idx(lc), t) * math.exp(ww) * dw)
        uu = np.arange(math.log(A0 + 0.5), math.log(Xmax / 2), dw)
        for u in uu:
            for ww in np.arange(u, lnXm, dw):
                lc = math.log(math.exp(u) + math.exp(ww))
                if lc > lnXm:
                    break
                t = u + ww + (1 - 1 / lam) * lc
                lnc_all.append(lc)
                wt_all.append(6 / math.pi ** 2 * self.p_exceed(self.idx(u), self.idx(ww), self.idx(lc), t)
                              * math.exp(u + ww) * dw * dw)
        o = np.argsort(lnc_all)
        return np.array(lnc_all)[o], np.cumsum(np.array(wt_all)[o])

    @staticmethod
    def at(sw, X):
        lnc, cum = sw
        i = np.searchsorted(lnc, math.log(X), side="right")
        return float(cum[i - 1]) if i > 0 else 0.0

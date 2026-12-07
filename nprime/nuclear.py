"""Phase 7 study Z1: Riemann zeros against real nuclear spectra.

Montgomery (1973) and Dyson noticed that the pair correlation of the zeta zeros
equals that of eigenvalues of random Hermitian matrices (GUE).  The same random-
matrix theory describes compound-nucleus resonances (Wigner, Dyson, Porter,
Bohigas-Haq-Pandey), but nuclei keep time-reversal symmetry, so their class is
GOE, not GUE.  This module tests both sides on public data with one pipeline:

* zeros: Odlyzko's tables (first 100,000 zeros; 10,000 zeros each at heights
  near zero #10^12, 10^21, 10^22), unfolded with the exact smooth count N(T);
* nuclei: s-wave neutron resonances of even-even targets (one J^pi = 1/2+
  sequence each) from the evaluated libraries ENDF/B-VIII.1, JENDL-5 and
  JEFF-4 (MF2/MT151 as distributed with TALYS), unfolded by a low-order fit
  to their own staircase.

Every statistic is calibrated by Monte Carlo on beta-Hermite (Dumitriu-Edelman)
sequences of the same length that go through the same unfolding, so sample
size and unfolding bias are inside the reference bands, not left out of them.

Data are downloaded to a cache (default ``data/nuclear``, git-ignored) from
commit-pinned GitHub raw URLs; nothing large is committed.
"""
from __future__ import annotations

import json
import math
import os
import urllib.request

import numpy as np
from scipy import special, stats
from scipy.linalg import eigvalsh_tridiagonal

# ----------------------------------------------------------------------------- sources
ODLYZKO_SHA = "a49d7d5e9908db5c702be35031d7ab9c2bf117cd"   # github.com/nightbay/odzeros (mirror of Odlyzko's tables)
TALYS_SHA = "5a8e4f8e6f7800ed85a5c381b3cb257f9a6567db"     # github.com/arjankoning1/talys (structure/resfiles)
ODLYZKO_URL = f"https://raw.githubusercontent.com/nightbay/odzeros/{ODLYZKO_SHA}/odlyzko_data/{{name}}"
TALYS_URL = f"https://raw.githubusercontent.com/arjankoning1/talys/{TALYS_SHA}/structure/resfiles/{{lib}}/n-{{nuc}}.res.{{lib}}"
LIBS = ["endfb8.1", "jendl5.0", "jeff4.0"]
LIB_NAME = {"endfb8.1": "ENDF/B-VIII.1", "jendl5.0": "JENDL-5", "jeff4.0": "JEFF-4.0"}

# even-even targets (spin 0): every s-wave resonance has J^pi = 1/2+, one pure sequence
TARGETS = ["Th232", "U234", "U236", "U238", "Pu240", "Pu242", "Cm244", "Cm246",
           "Sm152", "Sm154", "Gd154", "Gd156", "Gd158", "Gd160", "Dy160", "Dy162", "Dy164",
           "Er164", "Er166", "Er168", "Er170", "Yb170", "Yb172", "Yb174", "Yb176",
           "Hf176", "Hf178", "Hf180", "W182", "W184", "W186", "Os188", "Os190", "Os192",
           "Pt192", "Pt194", "Pt196", "Pt198", "Hg198", "Hg200", "Hg202", "Pb206",
           "Nd142", "Nd144", "Nd146", "Nd148", "Nd150", "Ba136", "Ba138", "Ce140",
           "Sn116", "Sn118", "Sn120", "Cd112", "Cd114", "Mo096", "Mo098", "Ru100",
           "Pd106", "Pd108", "Te126", "Te128", "Xe132", "Fe056", "Ni058", "Ni060"]
ZERO_TABLES = {"zeros1": ("low", 1), "zeros3": ("1e12", 10**12 + 1),
               "zeros4": ("1e21", 10**21 + 1), "zeros5": ("1e22", 10**22 + 1)}

MIN_LEVELS = 60          # shorter sequences cannot tell GOE from GUE at all (see power curve)


def _get(url, path):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".part"
        try:
            urllib.request.urlretrieve(url, tmp)
        except Exception:
            if os.path.exists(tmp):
                os.remove(tmp)
            return None
        os.replace(tmp, path)
    return path


def fetch(cache="data/nuclear", targets=TARGETS, libs=LIBS, zero_tables=ZERO_TABLES):
    got = {"zeros": {}, "res": {}}
    for z in zero_tables:
        got["zeros"][z] = _get(ODLYZKO_URL.format(name=z), os.path.join(cache, "zeros", z))
    for nuc in targets:
        for lib in libs:
            p = _get(TALYS_URL.format(lib=lib, nuc=nuc), os.path.join(cache, "res", lib, f"n-{nuc}.res.{lib}"))
            if p:
                got["res"][(nuc, lib)] = p
    return got


# ----------------------------------------------------------------------------- zeros
def read_zeros(path):
    """Heights as (offset C as exact int/str, float64 array of gamma - C)."""
    lines = open(path).read().splitlines()
    head, vals = [], []
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        try:
            vals.append(float(s))
        except ValueError:
            head.append(s)
    C = 0
    if head:
        import re
        m = re.search(r"gamma\s*-\s*(\d+)", " ".join(head))
        C = int(m.group(1)) if m else 0
    return C, np.array(vals)


def zeros_unfolded(path, n0):
    """x_n = Nbar(gamma_n) - (n0 - 1): exact smooth Riemann-von Mangoldt count, in high precision."""
    import mpmath as mp
    C, d = read_zeros(path)
    mp.mp.dps = 40
    if C == 0:
        t = d
        x = t / (2 * np.pi) * np.log(t / (2 * np.pi * np.e)) + 7 / 8 + _nbar_tail(t)
        return t, x - (n0 - 1)
    # write gamma = C + d, expand Nbar about C exactly: Nbar(C+d) = Nbar(C) + d*N'(C) + d^2 N''/2 ...
    Cm = mp.mpf(C)
    t0 = Cm
    nb0 = t0 / (2 * mp.pi) * mp.log(t0 / (2 * mp.pi * mp.e)) + mp.mpf(7) / 8 + 1 / (48 * mp.pi * t0)
    d1 = mp.log(t0 / (2 * mp.pi)) / (2 * mp.pi)
    d2 = 1 / (2 * mp.pi * t0)
    base = float(nb0 - (n0 - 1) - mp.floor(nb0 - (n0 - 1)))   # keep a small number; only differences matter
    x = base + d * float(d1) + d * d * float(d2) / 2
    return C + d, x


def _nbar_tail(t):
    return 1 / (48 * np.pi * t) + 7 / (5760 * np.pi**3 * t**3)


# ----------------------------------------------------------------------------- ENDF MF2
def _f(s):
    s = s.strip()
    if not s:
        return 0.0
    try:
        return float(s)
    except ValueError:
        for i in range(len(s) - 1, 0, -1):
            if s[i] in "+-" and s[i - 1] not in "eE":
                return float(s[:i] + "e" + s[i:])
        raise


class _Tape:
    def __init__(self, path):
        self.L = [ln for ln in open(path) if ln[70:72] == " 2" and ln[72:75] == "151"]
        self.i = 0

    def cont(self):
        ln = self.L[self.i]
        self.i += 1
        return (_f(ln[0:11]), _f(ln[11:22]), int(_f(ln[22:33])), int(_f(ln[33:44])),
                int(_f(ln[44:55])), int(_f(ln[55:66])))

    def values(self, n):
        out = []
        while len(out) < n:
            ln = self.L[self.i]
            self.i += 1
            out += [_f(ln[11 * k:11 * k + 11]) for k in range(6)]
        return out[:n]

    def list_(self):
        c1, c2, l1, l2, npl, n2 = self.cont()
        return (c1, c2, l1, l2, npl, n2), self.values(npl)

    def tab1(self):
        c1, c2, l1, l2, nr, np_ = self.cont()
        self.values(2 * nr)
        self.values(2 * np_)


def read_mf2(path):
    """Resolved resonances: dict with spin I, ranges [(EL, EH, LRF)], rows (E, J, l, Gn, Gg)."""
    t = _Tape(path)
    za, awr, _, _, nis, _ = t.cont()
    rows, ranges, spi = [], [], None
    for _ in range(nis):
        zai, abn, _, lfw, ner, _ = t.cont()
        for _ in range(ner):
            el, eh, lru, lrf, nro, naps = t.cont()
            if nro:
                t.tab1()
            if lru == 0:
                t.cont()
                continue
            if lru != 1:
                return dict(I=spi, ranges=ranges, rows=np.array(rows).reshape(-1, 5))
            ranges.append((el, eh, lrf))
            if lrf in (1, 2, 3):
                spi, ap, lad, _, nls, nlsc = t.cont()
                for _ in range(nls):
                    (awri, qx, l, lrx, npl, nrs), v = t.list_()
                    v = np.array(v).reshape(nrs, 6)
                    for r in v:
                        # LRF 1/2: ER AJ GT GN GG GF ; LRF 3: ER AJ GN GG GFA GFB
                        gn, gg = (r[3], r[4]) if lrf in (1, 2) else (r[2], r[3])
                        rows.append((r[0], r[1], l, gn, gg))
            elif lrf == 7:
                _, _, ifg, krm, njs, krl = t.cont()
                (_, _, npp, _, _, _), pp = t.list_()
                pp = np.array(pp).reshape(npp, 12)
                # pair record: MA MB ZA ZB IA IB / Q PNT SHF MT PA PB
                spi = None
                for _ in range(njs):
                    (aj, pj, kbk, kps, _, nch), ch = t.list_()
                    ch = np.array(ch).reshape(nch, 6)        # PPI L SCH BND APE APT
                    (_, _, _, nrs, _, nx), res = t.list_()
                    per = int(math.ceil((nch + 1) / 6)) * 6
                    res = np.array(res).reshape(nrs, per) if nrs else np.zeros((0, per))
                    # neutron channel = particle pair whose MT is 2 (elastic)
                    ppmt = pp[:, 9]
                    for k in range(nch):
                        ppi = int(ch[k, 0]) - 1
                        if int(ppmt[ppi]) == 2:
                            spi = abs(pp[ppi, 5]) if spi is None else spi   # spin of target
                            lk = int(ch[k, 1])
                            gcol = 1 + k
                            gam = [r for r in range(nch) if int(pp[int(ch[r, 0]) - 1, 9]) == 102]
                            for r in res:
                                gg = sum(r[1 + g] for g in gam)
                                rows.append((r[0], abs(aj), lk, r[gcol], gg))
                    if kbk:
                        for _ in range(kbk):
                            raise NotImplementedError("LRF7 background R-matrix")
                    if kps:
                        raise NotImplementedError("LRF7 phase shifts")
            else:
                raise NotImplementedError(f"LRF {lrf}")
    return dict(I=spi, ranges=ranges, rows=np.array(rows).reshape(-1, 5))


def swave_sequence(path):
    """Positive-energy l=0 resonances of an even-even target, inside the resolved range."""
    d = read_mf2(path)
    r = d["rows"]
    if not len(r) or not d["ranges"]:
        return None
    el = min(a for a, _, _ in d["ranges"])
    eh = max(b for _, b, _ in d["ranges"])
    m = (r[:, 2] == 0) & (r[:, 0] > 0) & (r[:, 0] >= el) & (r[:, 0] <= eh) & (r[:, 3] != 0)
    s = r[m]
    s = s[np.argsort(s[:, 0])]
    # (near-)duplicate energies, closer than 1/1000 of the mean spacing, are evaluation artefacts
    D = (s[-1, 0] - s[0, 0]) / max(len(s) - 1, 1) if len(s) > 1 else 1.0
    keep = np.concatenate([[True], np.diff(s[:, 0]) > 1e-3 * D])
    return dict(E=s[keep, 0], Gn=np.abs(s[keep, 3]), J=s[keep, 1], EH=eh, I=d["I"], dupes=int((~keep).sum()))


def density_drift(E):
    """Mean spacing in the top quarter over the bottom quarter.  The true s-wave level density changes by
    well under 1% across a few keV at the neutron separation energy, so a drift means levels are missing
    (or added) as energy rises.  Uses only the mean density, never the fluctuations that are tested."""
    n = len(E)
    q = n // 4
    return float(np.mean(np.diff(E[-q:])) / np.mean(np.diff(E[:q])))


MAX_DRIFT = 0.25      # |drift - 1| above this: sequence flagged as incomplete, kept out of the clean pool


# ----------------------------------------------------------------------------- unfolding + statistics
def unfold_poly(E, deg=2):
    """Fit the staircase N(E) (midpoint convention) with a polynomial in E; return unfolded levels."""
    E = np.asarray(E, float)
    n = np.arange(1, len(E) + 1) - 0.5
    u = (E - E[0]) / (E[-1] - E[0])
    c = np.polynomial.polynomial.polyfit(u, n, deg)
    x = np.polynomial.polynomial.polyval(u, c)
    # a fit that is not monotone would reorder levels: fall back to linear
    if np.any(np.diff(x) <= 0):
        c = np.polynomial.polynomial.polyfit(u, n, 1)
        x = np.polynomial.polynomial.polyval(u, c)
    return x


def spacings(x):
    s = np.diff(x)
    return s / s.mean()


def r_ratio(levels):
    """Oganesyan-Huse ratio: needs no unfolding at all."""
    s = np.diff(levels)
    a, b = s[:-1], s[1:]
    return float(np.mean(np.minimum(a, b) / np.maximum(a, b)))


def sigma2(x, L, nwin=None, rng=None):
    """Number variance of unfolded levels x: variance of counts in windows of length L."""
    x = np.sort(x)
    lo, hi = x[0], x[-1] - L
    if hi <= lo:
        return np.nan
    starts = np.linspace(lo, hi, nwin or max(200, int(4 * (hi - lo))))
    c = np.searchsorted(x, starts + L) - np.searchsorted(x, starts)
    return float(np.var(c))


def delta3(x, L, nwin=None):
    """Dyson-Mehta rigidity: mean least-squares deviation of the staircase from a line over windows of length L."""
    x = np.sort(np.asarray(x, float))
    lo, hi = x[0], x[-1] - L
    if hi <= lo:
        return np.nan
    starts = np.linspace(lo, hi, nwin or max(50, int((hi - lo) / max(L / 4, 0.5))))
    out = []
    for a in starts:
        i0 = np.searchsorted(x, a)
        i1 = np.searchsorted(x, a + L)
        y = x[i0:i1] - a                       # levels inside, shifted to [0, L)
        n = len(y)
        # exact integrals of the staircase n(t) = k for t in [y_k, y_{k+1}) with offset count 0 at t=0
        k = np.arange(1, n + 1)
        I1 = np.sum(L - y)                                     # int n dt
        I2 = np.sum((2 * k - 1) * (L - y))                     # int n^2 dt
        I3 = np.sum((L**2 - y**2) / 2)                         # int t n dt
        # minimise int (n - A - B t)^2 dt over [0, L]
        M = np.array([[L, L**2 / 2], [L**2 / 2, L**3 / 3]])
        A, B = np.linalg.solve(M, [I1, I3])
        val = I2 - 2 * A * I1 - 2 * B * I3 + A * A * L + A * B * L**2 + B * B * L**3 / 3
        out.append(val / L)
    return float(np.mean(out))


# Wigner-type surmise with continuous Dyson index (mean spacing 1); beta=1 GOE, 2 GUE, 4 GSE
def surmise_logpdf(s, beta):
    b = (special.gamma((beta + 2) / 2) / special.gamma((beta + 1) / 2)) ** 2
    a = 2 * b ** ((beta + 1) / 2) / special.gamma((beta + 1) / 2)
    with np.errstate(divide="ignore"):
        return np.log(a) + beta * np.log(s) - b * s * s


def brody_logpdf(s, w):
    b = special.gamma((w + 2) / (w + 1)) ** (w + 1)
    with np.errstate(divide="ignore"):
        return np.log((w + 1) * b) + w * np.log(s) - b * s ** (w + 1)


def fit_beta(s):
    s = s[s > 0]
    grid = np.linspace(0.05, 5, 496)
    ll = np.array([surmise_logpdf(s, b).sum() for b in grid])
    k = int(np.argmax(ll))
    inside = grid[ll >= ll[k] - 0.5]            # profile-likelihood 68% interval
    return float(grid[k]), float(inside.min()), float(inside.max())


def fit_brody(s):
    s = s[s > 0]
    grid = np.linspace(0, 1, 201)
    ll = np.array([brody_logpdf(s, w).sum() for w in grid])
    return float(grid[int(np.argmax(ll))])


def llr_gue_goe(s):
    """Mean log-likelihood ratio per spacing, GUE surmise over GOE surmise (> 0 favours GUE).
    Used as a statistic only: its null distributions come from simulation, not from theory."""
    s = s[s > 0]
    return float(np.mean(surmise_logpdf(s, 2) - surmise_logpdf(s, 1)))


# ----------------------------------------------------------------------------- random-matrix references
def beta_hermite_levels(N, beta, rng):
    """Eigenvalues of the Dumitriu-Edelman tridiagonal beta-Hermite matrix, unfolded by the semicircle."""
    d = rng.normal(0, np.sqrt(2), N)
    e = np.sqrt(rng.chisquare(beta * np.arange(N - 1, 0, -1)))
    lam = eigvalsh_tridiagonal(d / np.sqrt(2), e / np.sqrt(2))
    R = np.sqrt(2 * beta * N)
    u = np.clip(lam / R, -1, 1)
    return N * (0.5 + (u * np.sqrt(1 - u * u) + np.arcsin(u)) / np.pi)


def rmt_sequence(n, beta, rng, pad=4):
    """n+1 consecutive unfolded levels from the bulk of a large beta-Hermite matrix (beta=0: Poisson)."""
    if beta == 0:
        return np.cumsum(rng.exponential(1, n + 1))
    N = pad * (n + 1)
    x = beta_hermite_levels(N, beta, rng)
    i0 = (N - (n + 1)) // 2
    return x[i0:i0 + n + 1]


def sigma2_theory(L, beta):
    """Large-N number variance (Mehta): Poisson L; GUE and GOE closed forms."""
    L = np.asarray(L, float)
    if beta == 0:
        return L
    z = 2 * np.pi * L
    si, ci = special.sici(z)
    g2 = (np.log(z) + np.euler_gamma + 1 - np.cos(z) - ci) / np.pi**2 + L * (1 - 2 * si / np.pi)
    if beta == 2:
        return g2
    si1, _ = special.sici(np.pi * L)
    return 2 * g2 + (si1 / np.pi) ** 2 - si1 / np.pi


def delta3_theory(L, beta):
    """Delta3(L) = 2/L^4 int_0^L (L^3 - 2 L^2 r + r^3) Sigma2(r) dr."""
    out = []
    for Lv in np.atleast_1d(L):
        r = np.linspace(1e-9, Lv, 4001)
        out.append(2 / Lv**4 * np.trapezoid((Lv**3 - 2 * Lv**2 * r + r**3) * sigma2_theory(r, beta), r))
    return np.array(out)


R_RATIO = {0: 2 * np.log(2) - 1, 1: 0.5307, 2: 0.5996, 4: 0.6744}   # Atas et al. 2013 (large N)


# ----------------------------------------------------------------------------- per-sequence analysis
def analyse(x_unfolded, raw=None, Ls=(1, 2, 5, 10, 15, 20)):
    s = spacings(x_unfolded)
    out = dict(n_levels=len(x_unfolded), n_spacings=len(s))
    out["beta"], out["beta_lo"], out["beta_hi"] = fit_beta(s)
    out["brody"] = fit_brody(s)
    out["llr"] = llr_gue_goe(s)
    out["r"] = r_ratio(raw if raw is not None else x_unfolded)
    xs = (x_unfolded - x_unfolded[0]) / np.mean(np.diff(x_unfolded))
    out["sigma2"] = {str(L): sigma2(xs, L) for L in Ls}
    out["delta3"] = {str(L): delta3(xs, L) for L in Ls}
    out["small_s"] = float(np.mean(s < 0.25))       # fraction of very small spacings
    return out


def calibrate(n, reps, rng, unfold_deg=2, betas=(0, 1, 2), Ls=(5, 10, 15, 20)):
    """Distributions of every statistic for beta-ensemble sequences of length n, with the data's unfolding."""
    res = {}
    for b in betas:
        rows = []
        for _ in range(reps):
            lv = rmt_sequence(n - 1, b, rng)
            x = unfold_poly(lv, unfold_deg) if unfold_deg is not None else lv
            s = spacings(x)
            xs = (x - x[0]) / np.mean(np.diff(x))
            rows.append([llr_gue_goe(s), fit_beta(s)[0], r_ratio(lv), float(np.mean(s < 0.25))]
                        + [delta3(xs, L, nwin=40) for L in Ls])
        res[b] = np.array(rows)
    return res


# ----------------------------------------------------------------------------- widths (Porter-Thomas)
def reduced_widths(q):
    """s-wave reduced neutron widths Gn0 = Gn * sqrt(1 eV / E)."""
    return q["Gn"] / np.sqrt(q["E"])


def fit_nu(g, cut=0.1):
    """Chi-square degrees of freedom nu of reduced widths, fitted only above a threshold cut*mean
    (weak resonances are the ones an experiment misses).  GOE: nu = 1, GUE: nu = 2."""
    x = np.asarray(g, float) / np.mean(g)
    t = cut
    x = x[x > t]
    from scipy.optimize import minimize_scalar

    def nll(nu):
        m = 1.0
        # profile the mean: one-dimensional search for each nu
        best = None
        for m in np.exp(np.linspace(np.log(0.3), np.log(3), 61)):
            sc = 2 * m / nu
            v = -(stats.gamma.logpdf(x, nu / 2, scale=sc).sum() - len(x) * np.log(stats.gamma.sf(t, nu / 2, scale=sc)))
            best = v if best is None or v < best else best
        return best
    grid = np.linspace(0.3, 4, 75)
    ll = np.array([nll(v) for v in grid])
    k = int(np.argmin(ll))
    inside = grid[ll <= ll[k] + 0.5]
    return dict(nu=float(grid[k]), lo=float(inside.min()), hi=float(inside.max()), n=int(len(x)), cut=cut)


# ----------------------------------------------------------------------------- imperfections
def merge_close(x, d):
    """Merge neighbours closer than d (in mean spacings): an experiment that cannot resolve a doublet."""
    out = [x[0]]
    for v in x[1:]:
        if v - out[-1] < d:
            out[-1] = (out[-1] + v) / 2
        else:
            out.append(v)
    return np.array(out)


def imperfection_grid(rng, n=600, reps=30, merges=(0, 0.1, 0.2, 0.3, 0.4), misses=(0, 0.1, 0.2, 0.3)):
    """beta and r of GOE sequences after missing a fraction of levels and merging close pairs."""
    out = []
    for m in misses:
        for d in merges:
            B, R, D = [], [], []
            for _ in range(reps):
                x = rmt_sequence(int(n / (1 - m)) + 5, 1, rng)
                x = x[rng.random(len(x)) > m]
                if d:
                    x = merge_close(x, d)
                u = unfold_poly(x, 2)
                s = spacings(u)
                B.append(fit_beta(s)[0])
                R.append(r_ratio(x))
                D.append(delta3((u - u[0]) / np.mean(np.diff(u)), 10, nwin=40))
            out.append(dict(miss=m, merge=d, beta=float(np.mean(B)), beta_sd=float(np.std(B)),
                            r=float(np.mean(R)), r_sd=float(np.std(R)), d3=float(np.mean(D))))
    gue = []
    for _ in range(reps):
        x = rmt_sequence(n, 2, rng)
        u = unfold_poly(x, 2)
        gue.append([fit_beta(spacings(u))[0], r_ratio(x), delta3(u - u[0], 10, nwin=40)])
    gue = np.array(gue)
    return dict(grid=out, gue=dict(beta=float(gue[:, 0].mean()), r=float(gue[:, 1].mean()), d3=float(gue[:, 2].mean())))


# ----------------------------------------------------------------------------- power: how many levels tell GOE from GUE
def power_curve(rng, ns=(30, 60, 100, 200, 400, 800, 1600), reps=200):
    rows = []
    for n in ns:
        cal = calibrate(n, reps, rng, betas=(1, 2), Ls=(min(10, n // 6),))
        out = dict(n=n)
        for j, name in [(0, "llr"), (2, "r"), (4, "d3")]:
            a, b = cal[1][:, j], cal[2][:, j]
            # best threshold between the two clouds; accuracy = mean of both correct rates
            th = np.quantile(np.concatenate([a, b]), np.linspace(0.01, 0.99, 99))
            sign = 1 if np.median(b) > np.median(a) else -1
            acc = max(0.5 * (np.mean(sign * a < sign * t) + np.mean(sign * b >= sign * t)) for t in th)
            out[name] = float(acc)
        rows.append(out)
    return rows


# ----------------------------------------------------------------------------- the whole study
def _pct(v, ref):
    """Two-sided percentile p-value of v inside a simulated reference sample."""
    ref = np.asarray(ref)
    lo = (np.sum(ref <= v) + 1) / (len(ref) + 1)
    hi = (np.sum(ref >= v) + 1) / (len(ref) + 1)
    return float(min(1.0, 2 * min(lo, hi)))


def choose_sequences(cache, targets=TARGETS):
    """Primary sequence per nucleus: ENDF/B-VIII.1 if it has >= MIN_LEVELS s-wave levels, else the longest library."""
    seqs = {}
    for nuc in targets:
        cand = {}
        for lib in LIBS:
            p = os.path.join(cache, "res", lib, f"n-{nuc}.res.{lib}")
            if os.path.exists(p):
                q = swave_sequence(p)
                if q is not None and len(q["E"]) >= MIN_LEVELS:
                    cand[lib] = q
        if not cand:
            continue
        lib = "endfb8.1" if "endfb8.1" in cand else max(cand, key=lambda k: len(cand[k]["E"]))
        seqs[nuc] = dict(primary=lib, q=cand[lib], others={k: v for k, v in cand.items() if k != lib})
    return seqs


def _pool(nuc, seqs, cal_cache, names):
    S = np.concatenate([spacings(unfold_poly(seqs[k]["q"]["E"], 2)) for k in names])
    w = np.array([nuc[k]["n_spacings"] for k in names], float)
    out = dict(names=names, n_nuclei=len(names), n_spacings=int(len(S)), beta=fit_beta(S), brody=fit_brody(S),
               small_s=float(np.mean(S < 0.25)), hist=np.histogram(S, bins=np.linspace(0, 3.5, 36))[0].tolist())
    for key, j in (("llr", 0), ("r", 2), ("d3", 4)):
        vals = [nuc[k]["delta3"]["10"] if key == "d3" else nuc[k][key] for k in names]
        v = float(np.sum(w * np.array(vals)) / w.sum())
        sim = {b: np.sum(w[:, None] * np.array([cal_cache[k][b][:, j] for k in names]), 0) / w.sum() for b in (0, 1, 2)}
        out[key] = v
        out["sim_" + key] = {str(b): [float(np.mean(x)), float(np.std(x))] for b, x in sim.items()}
        out["z_" + key] = {str(b): float((v - x.mean()) / x.std()) for b, x in sim.items()}
    allg = np.concatenate([reduced_widths(seqs[k]["q"]) / np.mean(reduced_widths(seqs[k]["q"])) for k in names])
    out["pt"] = {str(c): fit_nu(allg, c) for c in (0.05, 0.1, 0.2)}
    return out


def run(cache="data/nuclear", out="zeta_nuclear", quick=False, seed=7):
    rng = np.random.default_rng(seed)
    reps = 60 if quick else 300
    fetch(cache)
    R = dict(meta=dict(seed=seed, reps=reps, odlyzko_mirror=f"github.com/nightbay/odzeros@{ODLYZKO_SHA[:10]}",
                       talys=f"github.com/arjankoning1/talys@{TALYS_SHA[:10]}", min_levels=MIN_LEVELS))
    Ls_long = [0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 75, 100]
    R["theory"] = {str(b): dict(sigma2=[float(v) for v in (sigma2_theory(Ls_long, b))],
                                delta3=[float(v) for v in (delta3_theory(Ls_long, b) if b else np.array(Ls_long) / 15)])
                   for b in (0, 1, 2)}
    R["L"] = Ls_long

    # ---- zeros
    Zs = {}
    for name, (lab, n0) in ZERO_TABLES.items():
        p = os.path.join(cache, "zeros", name)
        t, x = zeros_unfolded(p, n0)
        if quick:
            x = x[:5000]
        xs = x - x[0]
        s = spacings(x)
        z = dict(label=lab, n=len(x), height=float(np.median(t[:len(x)])),
                 beta=fit_beta(s), r=r_ratio(x), llr=llr_gue_goe(s), small_s=float(np.mean(s < 0.25)),
                 sigma2=[sigma2(xs, L) for L in Ls_long], delta3=[delta3(xs, L, nwin=400) for L in Ls_long],
                 hist=np.histogram(s, bins=np.linspace(0, 3.5, 36))[0].tolist())
        Zs[lab] = z
    # r and beta against height inside the first 100,000 zeros
    t, x = zeros_unfolded(os.path.join(cache, "zeros", "zeros1"), 1)
    bins = []
    for k in range(0, len(x) - 1, 10000 if not quick else 2500):
        xx = x[k:k + 10000]
        if len(xx) < 1000:
            break
        bins.append(dict(height=float(np.median(t[k:k + 10000])), r=r_ratio(xx), beta=fit_beta(spacings(xx))[0]))
    R["zeros"] = Zs
    R["zeros_height"] = bins
    R["r_sd_gue_10k"] = float(np.std([r_ratio(rmt_sequence(9999, 2, rng, pad=2)) for _ in range(6 if quick else 16)]))

    # ---- nuclei
    seqs = choose_sequences(cache)
    nuc = {}
    cal_cache = {}
    for name, d in seqs.items():
        q = d["q"]
        E = q["E"]
        x = unfold_poly(E, 2)
        a = analyse(x, raw=E, Ls=(1, 2, 5, 10, 15, 20))
        a["lib"] = LIB_NAME[d["primary"]]
        a["E_range"] = [float(E[0]), float(E[-1])]
        a["D0"] = float(np.mean(np.diff(E)))
        a["drift"] = density_drift(E)
        a["clean"] = bool(abs(a["drift"] - 1) <= MAX_DRIFT)
        a["dupes"] = q.get("dupes", 0)
        a["unfold_sens"] = {str(k): fit_beta(spacings(unfold_poly(E, k)))[0] for k in (1, 3)}
        a["other_libs"] = {LIB_NAME[k]: dict(n=len(v["E"]), beta=fit_beta(spacings(unfold_poly(v["E"], 2)))[0])
                           for k, v in d["others"].items()}
        half = E[: len(E) // 2]
        a["low_half"] = dict(n=len(half), beta=fit_beta(spacings(unfold_poly(half, 2)))[0], r=r_ratio(half))
        quart = []
        for k in range(4):
            e = E[k * len(E) // 4:(k + 1) * len(E) // 4]
            quart.append(dict(E=[float(e[0]), float(e[-1])], beta=fit_beta(spacings(unfold_poly(e, 1)))[0], r=r_ratio(e),
                              small=float(np.mean(spacings(unfold_poly(e, 1)) < 0.25))))
        a["quartiles"] = quart
        n = len(E)
        cal = calibrate(n, reps, rng, betas=(0, 1, 2), Ls=(10,))
        cal_cache[name] = cal
        stat = dict(llr=a["llr"], beta=a["beta"], r=a["r"], small=a["small_s"], d3=a["delta3"]["10"])
        a["p"] = {cls: {k: _pct(v, cal[b][:, j]) for j, (k, v) in enumerate(stat.items())}
                  for cls, b in (("Poisson", 0), ("GOE", 1), ("GUE", 2))}
        a["pt"] = {str(c): fit_nu(reduced_widths(q), c) for c in (0.05, 0.1, 0.2)}
        s = spacings(x)
        a["hist"] = np.histogram(s, bins=np.linspace(0, 3.5, 36))[0].tolist()
        nuc[name] = a
    R["nuclei"] = nuc
    R["pooled"] = _pool(nuc, seqs, cal_cache, list(nuc))
    R["pooled_clean"] = _pool(nuc, seqs, cal_cache, [k for k in nuc if nuc[k]["clean"]])
    # the cleanest sequences: low-energy half of the longest ones (best resolution)
    # ---- zeros cut to nuclear lengths, same unfolding as the nuclei
    t1, x1 = zeros_unfolded(os.path.join(cache, "zeros", "zeros5"), ZERO_TABLES["zeros5"][1])
    chunks = []
    for n in (100, 250, 900):
        cal = calibrate(n, reps, rng, betas=(1, 2), Ls=(10,))
        th = 0.5 * (np.median(cal[1][:, 0]) + np.median(cal[2][:, 0]))
        got = []
        for k in range(0, len(x1) - n, n):
            xx = unfold_poly(x1[k:k + n], 2)
            got.append(llr_gue_goe(spacings(xx)))
        got = np.array(got)
        chunks.append(dict(n=n, chunks=len(got), frac_gue=float(np.mean(got > th)),
                           goe_as_gue=float(np.mean(cal[1][:, 0] > th)), gue_as_gue=float(np.mean(cal[2][:, 0] > th))))
    R["zero_chunks"] = chunks
    R["power"] = power_curve(rng, reps=60 if quick else 200)
    R["imperfect"] = imperfection_grid(rng, reps=8 if quick else 30)
    R["ensdf"] = ensdf_study(cache, rng, reps=200, quick=quick)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(R, f, indent=1, default=float)
    return R


def markdown(R):
    z = R["zeros"]
    pc, pa = R["pooled_clean"], R["pooled"]
    L = []
    L.append("# Study Z1: Riemann zeros against real nuclear spectra\n")
    L.append(f"Monte Carlo repetitions per sequence: {R['meta']['reps']}; seed {R['meta']['seed']}. "
             f"Zeros: Odlyzko tables via {R['meta']['odlyzko_mirror']}. Resonances: {R['meta']['talys']} (structure/resfiles).\n")
    L.append("## Zeros\n")
    L.append("| block | zeros | median height | beta (68%) | <r> | GUE-vs-GOE LLR per spacing |")
    L.append("|---|---|---|---|---|---|")
    for k, v in z.items():
        b = v["beta"]
        L.append(f"| {k} | {v['n']:,} | {v['height']:.4g} | {b[0]:.2f} ({b[1]:.2f}-{b[2]:.2f}) | {v['r']:.4f} | {v['llr']:+.3f} |")
    L.append("\nReference <r>: Poisson 0.3863, GOE 0.5307, GUE 0.5996 (Atas et al. 2013).\n")
    L.append("## Nuclei (s-wave neutron resonances, even-even targets, J^pi = 1/2+)\n")
    L.append("| nucleus | library | levels | E range (eV) | density drift | beta (68%) | <r> | Delta3(10) | p GOE | p GUE | p Poisson | nu (PT, cut 0.1) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k, a in sorted(R["nuclei"].items(), key=lambda kv: -kv[1]["beta"]):
        p = a["p"]
        pt = a["pt"]["0.1"]
        L.append(f"| {k} | {a['lib']} | {a['n_levels']} | {a['E_range'][0]:.4g}-{a['E_range'][1]:.4g} | {a['drift']:.2f}{'' if a['clean'] else ' (flag)'} | "
                 f"{a['beta']:.2f} ({a['beta_lo']:.2f}-{a['beta_hi']:.2f}) | {a['r']:.3f} | {a['delta3']['10']:.3f} | "
                 f"{p['GOE']['llr']:.3f} | {p['GUE']['llr']:.3f} | {p['Poisson']['llr']:.3f} | {pt['nu']:.2f} ({pt['lo']:.2f}-{pt['hi']:.2f}) |")
    L.append("\np values: two-sided, from the spacing likelihood-ratio statistic against same-length simulated sequences with the same quadratic unfolding.\n")
    for lab, p in (("complete-looking (density drift within 25%)", pc), ("all", pa)):
        L.append(f"### Pooled, {lab}: {p['n_nuclei']} nuclei, {p['n_spacings']:,} spacings\n")
        L.append(f"- beta {p['beta'][0]:.2f} ({p['beta'][1]:.2f}-{p['beta'][2]:.2f}), Brody {p['brody']:.2f}, fraction s < 0.25: {p['small_s']:.3f}")
        for key, nm in (("llr", "LLR"), ("r", "<r>"), ("d3", "Delta3(10)")):
            zz = p["z_" + key]
            L.append(f"- {nm} = {p[key]:.4f}; distance from simulation in s.d.: Poisson {zz['0']:+.1f}, GOE {zz['1']:+.1f}, GUE {zz['2']:+.1f}")
        pt = p["pt"]
        L.append("- Porter-Thomas nu: " + ", ".join(f"cut {c}: {v['nu']:.2f} ({v['lo']:.2f}-{v['hi']:.2f}, n={v['n']})" for c, v in pt.items()) + "\n")
    L.append("## Zeros cut to nuclear lengths (same unfolding as the nuclei), zeros near #10^22\n")
    L.append("| levels | chunks | classified GUE | GOE sims classified GUE | GUE sims classified GUE |")
    L.append("|---|---|---|---|---|")
    for c in R["zero_chunks"]:
        L.append(f"| {c['n']} | {c['chunks']} | {c['frac_gue']:.2f} | {c['goe_as_gue']:.2f} | {c['gue_as_gue']:.2f} |")
    L.append("\n## Power: fraction of perfect sequences classified correctly, GOE vs GUE\n")
    L.append("| levels | LLR | <r> | Delta3(10 or n/6) |")
    L.append("|---|---|---|---|")
    for p in R["power"]:
        L.append(f"| {p['n']} | {p['llr']:.2f} | {p['r']:.2f} | {p['d3']:.2f} |")
    L.append("\n## Imperfect GOE (600 levels): missed fraction x merge distance\n")
    L.append("| missed | merge < | beta | <r> | Delta3(10) |")
    L.append("|---|---|---|---|---|")
    for g in R["imperfect"]["grid"]:
        L.append(f"| {g['miss']:.0%} | {g['merge']:.2f} | {g['beta']:.2f} | {g['r']:.3f} | {g['d3']:.3f} |")
    gg = R["imperfect"]["gue"]
    L.append(f"| GUE | - | {gg['beta']:.2f} | {gg['r']:.3f} | {gg['d3']:.3f} |\n")
    if "ensdf" in R:
        L.append("## Round 2: low-lying levels (ENSDF), even-even nuclei Z >= 50, same J^pi, firm assignments, up to the completeness cut-off\n")
        L.append("| shape class | nuclei | sequences | spacings | Brody | <r> | sim Brody P / GOE / GUE | sim <r> P / GOE / GUE |")
        L.append("|---|---|---|---|---|---|---|---|")
        for k, v in R["ensdf"].items():
            sb = " / ".join(f"{v['sim'][b]['brody'][0]:.2f}" for b in "012")
            sr = " / ".join(f"{v['sim'][b]['r'][0]:.3f}±{v['sim'][b]['r'][1]:.3f}" for b in "012")
            L.append(f"| {k} | {v['nuclei']} | {v['sequences']} | {v['spacings']} | {v['brody']:.2f} | {v['r']:.3f} | {sb} | {sr} |")
        L.append("")
    return "\n".join(L) + "\n"


# ----------------------------------------------------------------------------- round 2: low-lying ENSDF levels
LEV_URL = f"https://raw.githubusercontent.com/arjankoning1/talys/{TALYS_SHA}/structure/levels/exp/{{el}}.lev"
HEAVY_ELEMENTS = ["Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy",
                  "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi",
                  "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm"]


def read_ensdf_levels(path):
    """ENSDF levels as distributed with TALYS (RIPL format): {name: dict(Z, A, ncomp, levels=[(E MeV, Jpi str)])}."""
    import re
    out, cur = {}, None
    for ln in open(path):
        if ln.startswith("                    "):
            continue                                   # gamma branching lines
        p = ln.split()
        if not p:
            continue
        if len(ln) > 70 and len(p) >= 5 and "." not in p[1] and re.match(r"^[A-Z][a-z]?\d+$", ln[70:].strip() or "x"):
            Zn, A, nl, nc = (int(v) for v in p[:4])
            cur = dict(Z=Zn, A=A, ncomp=nc, levels=[])
            out[ln[70:].strip()] = cur
            continue
        if cur is None:
            continue
        idx, E = int(p[0]), float(p[1])
        jp = ln[60:].strip().split()[-1] if ln[60:].strip() else ""
        cur["levels"].append((idx, E, jp))
    return out


_FIRM = None


def firm_jpi(s):
    """Return 'J+' / 'J-' when ENSDF gives one firm spin and parity (no brackets, no lists)."""
    import re
    global _FIRM
    _FIRM = _FIRM or re.compile(r"^(\d+(?:/2)?)([+-])$")
    m = _FIRM.match(s)
    return m.group(0) if m else None


def lowlying_sequences(nuc, min_len=5):
    """Same-J^pi sequences among levels up to the completeness cut-off (excluding the ground state)."""
    lv = [(E, firm_jpi(j)) for i, E, j in nuc["levels"] if 0 < i <= nuc["ncomp"]]
    groups = {}
    for E, j in lv:
        if j:
            groups.setdefault(j, []).append(E)
    return {j: np.sort(np.array(v)) for j, v in groups.items() if len(v) >= min_len}


def r42(nuc):
    """E(4+_1)/E(2+_1): about 3.33 for a rigid rotor (deformed), 2 for a vibrator, lower near closed shells."""
    e2 = e4 = None
    for i, E, j in nuc["levels"]:
        if i == 0:
            continue
        if j == "2+" and e2 is None:
            e2 = E
        if j == "4+" and e4 is None:
            e4 = E
    return e4 / e2 if (e2 and e4) else None


def ensdf_study(cache, rng, reps=200, quick=False):
    """Pool same-J^pi spacings of low-lying levels by nuclear shape; calibrate against same-length sequences."""
    nucs = {}
    for el in (HEAVY_ELEMENTS[::4] if quick else HEAVY_ELEMENTS):
        p = _get(LEV_URL.format(el=el), os.path.join(cache, "levels", f"{el}.lev"))
        if p:
            nucs.update(read_ensdf_levels(p))
    classes = {"spherical / vibrational (R4/2 < 2.4)": (0, 2.4), "transitional (2.4 to 3.0)": (2.4, 3.0),
               "deformed / rotational (R4/2 >= 3.0)": (3.0, 9)}
    out = {}
    for cname, (lo, hi) in classes.items():
        S, lens, R, names = [], [], [], []
        for name, n in nucs.items():
            if n["Z"] % 2 or (n["A"] - n["Z"]) % 2:       # even-even only: same spin rules as the resonance study
                continue
            r = r42(n)
            if r is None or not (lo <= r < hi):
                continue
            seqs = lowlying_sequences(n)
            if not seqs:
                continue
            names.append(name)
            for j, E in seqs.items():
                x = unfold_poly(E, 1)
                S.append(spacings(x))
                lens.append(len(E))
                R.append((r_ratio(E), len(E) - 2))
        if not S:
            continue
        S = np.concatenate(S)
        rr = float(np.sum([a * w for a, w in R]) / np.sum([w for _, w in R]))
        sims = {}
        for b in (0, 1, 2):
            vals = []
            for _ in range(reps if not quick else 30):
                ss, rs = [], []
                for L in lens:
                    lv = rmt_sequence(L - 1, b, rng, pad=6)
                    ss.append(spacings(unfold_poly(lv, 1)))
                    rs.append((r_ratio(lv), L - 2))
                ss = np.concatenate(ss)
                vals.append([fit_brody(ss), float(np.sum([a * w for a, w in rs]) / np.sum([w for _, w in rs])),
                             float(np.mean(ss < 0.25))])
            sims[b] = np.array(vals)
        stat = [fit_brody(S), rr, float(np.mean(S < 0.25))]
        out[cname] = dict(nuclei=len(names), sequences=len(lens), spacings=int(len(S)), brody=stat[0], r=stat[1],
                          small_s=stat[2], beta=fit_beta(S),
                          sim={str(b): {k: [float(sims[b][:, i].mean()), float(sims[b][:, i].std())]
                                        for i, k in enumerate(("brody", "r", "small_s"))} for b in sims},
                          hist=np.histogram(S, bins=np.linspace(0, 3.5, 36))[0].tolist(),
                          examples=sorted(names)[:12])
    return out

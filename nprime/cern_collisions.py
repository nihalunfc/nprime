"""Study CE1: emergence, time and entropy in CERN collision data.

Pre-registration: docs/research/CERN_COLLISIONS_PREREG.md (registered 2026-12-14 05:41 UTC,
nprime commit 4adbf9b, before any statistic below was computed). Results:
docs/research/CERN_COLLISIONS.md and docs/results/CE1_cern_collisions.json.

Tests
  E  one-nat onset of collective flow (and strangeness) as multiplicity grows: ALICE Pb-Pb
     5.02 TeV AO2D events from CERN Open Data, event mixing as the shuffle null, and a
     Donsker-Varadhan lower bound on the collective information; HEPData pp / p-Pb / Pb-Pb flow.
  1  time count of a collision (Planckian ticks from formation to freeze-out, HBT lifetimes).
  2  entropy per collision (dN/deta) vs energy; own tracklet ratio vs ALICE.
  3  arrow of time from CP / T violation in nats (CPLEAR, BaBar, own LHCb B -> KKK analysis).
  4  unstable particles as clocks (universal 1.197 instants; K0S / Lambda decay lengths; PDG).
  5  number-pattern control on the event multiplicities.

Data are downloaded into a cache (default data/cern, git-ignored) and never committed:
  * ALICE LHC15o AO2D files, https://opendata.cern.ch/eos/opendata/alice/2015/LHC15o/...
    (the eospublic.cern.ch host presents a CERN Grid CA certificate that the analysis machine
    does not trust; the opendata.cern.ch mirror path serves the same files), summarised with
    nprime.cern_aod.summarise and deleted.
  * LHCb "Matter Antimatter Differences" B2HHH ntuples (CERN Open Data record 4900).
  * HEPData tables (fetched with curl; hepdata.net refuses non-curl user agents).
  * PDG 2024 through the `particle` package.

Run: `nprime cern --out DIR [--sum DIR_WITH_NPZ] [--lhcb DIR]`.
"""
from __future__ import annotations

import glob
import json
import math
import os
import subprocess

import numpy as np

HBARC = 0.1973269804          # GeV fm
M_PI = 0.13957039
M_K0, M_LAM = 0.497611, 1.115683
ARROW_NATS = 3.285            # 90 % arrow decision threshold of the flagship paper (Q1)

# ----------------------------------------------------------------------------- theory

_Z = np.random.default_rng(20261214).normal(size=(2, 400_000))


def flow_tc(chi2):
    """Total correlation (nats) of N azimuths with flow v and a random plane, chi2 = N v^2,
    large-N form: E ln I0(2 v |Q|) - N v^2 (Monte Carlo over Q, 4e5 draws)."""
    from scipy.special import i0e
    chi2 = np.atleast_1d(np.asarray(chi2, float))
    out = []
    for c in chi2:
        chi = math.sqrt(max(c, 0.0))
        qx = chi + _Z[0] / math.sqrt(2); qy = _Z[1] / math.sqrt(2)
        a = 2 * chi * np.hypot(qx, qy)
        out.append(float(np.mean(np.log(i0e(a)) + a) - c))
    return np.array(out)


def flow_onset_chi2(level=1.0):
    from scipy.optimize import brentq
    return brentq(lambda c: flow_tc(c)[0] - level, 0.05, 40)


def chi2_eff(chi2_2, chi2_3):
    """chi^2 of one harmonic carrying the same information as harmonics 2 and 3 together."""
    from scipy.optimize import brentq
    tot = flow_tc(chi2_2)[0] + flow_tc(chi2_3)[0]
    if tot <= 1e-6:
        return 0.0
    return brentq(lambda c: flow_tc(c)[0] - tot, 1e-4, 200)


def decay_bit_clock():
    """Max over the window T (in lifetimes) of I(t; 1[decayed by t]), t ~ U(0, T)."""
    from scipy.integrate import quad
    from scipy.optimize import minimize_scalar

    def h(p):
        return 0.0 if p <= 0 or p >= 1 else -(p * math.log(p) + (1 - p) * math.log(1 - p))

    def info(T):
        pbar = quad(lambda t: (1 - math.exp(-t)) / T, 0, T)[0]
        return h(pbar) - quad(lambda t: h(1 - math.exp(-t)) / T, 0, T)[0]
    r = minimize_scalar(lambda T: -info(T), bounds=(0.1, 30), method="bounded")
    return dict(T_star_lifetimes=float(r.x), I_nats=float(-r.fun), N_T=float(math.exp(-r.fun)))


def bit_clock_from_survival(S, t):
    """Same optimum for an arbitrary survival curve S(t) on grid t (units arbitrary)."""
    best = (0.0, None)
    p = 1 - S
    h = np.where((p > 0) & (p < 1), -(p * np.log(np.clip(p, 1e-300, 1)) + (1 - p) * np.log(np.clip(1 - p, 1e-300, 1))), 0)
    for k in range(10, len(t)):
        pb = p[:k].mean()
        hb = 0 if pb <= 0 or pb >= 1 else -(pb * math.log(pb) + (1 - pb) * math.log(1 - pb))
        I = hb - h[:k].mean()
        if I > best[0]:
            best = (I, t[k])
    return best


def ensemble_counter(Ns=(10, 30, 100, 300, 1000, 3000, 10000), nt=1500):
    """N_T of N independent exponential decays read by the survivor count, t ~ U(0, T),
    optimised over T (units of the lifetime). Returns per-N values and the fitted exponent."""
    from scipy.stats import binom
    res = []
    for N in Ns:
        best = 0.0
        for T in np.linspace(1.0, 2.0 * math.log(N) + 4, 14):
            t = (np.arange(nt) + 0.5) / nt * T
            k = np.arange(N + 1)
            P = binom.pmf(k[None, :], N, np.exp(-t)[:, None])     # (nt, N+1)
            px = P.mean(0)
            HX = -np.sum(px[px > 0] * np.log(px[px > 0]))
            with np.errstate(divide="ignore", invalid="ignore"):
                HXt = -np.nansum(np.where(P > 0, P * np.log(P), 0), axis=1).mean()
            best = max(best, HX - HXt)
        res.append(dict(N=int(N), I_nats=float(best), N_T=float(math.exp(best))))
    x = np.log([r["N"] for r in res if r["N"] >= 100]); y = np.log([r["N_T"] for r in res if r["N"] >= 100])
    beta, c = np.polyfit(x, y, 1)
    return dict(points=res, beta=float(beta), c=float(c))


# ----------------------------------------------------------------------------- HEPData

def hepdata_table(ins, table, cache):
    """Return (header, rows) of a HEPData table (csv), cached; several csv blocks -> list."""
    os.makedirs(cache, exist_ok=True)
    fn = os.path.join(cache, f"ins{ins}_{table.replace(' ', '_')}.csv")
    if not os.path.exists(fn) or os.path.getsize(fn) == 0:
        url = f"https://www.hepdata.net/download/table/ins{ins}/{table.replace(' ', '%20')}/1/csv"
        # -f: an HTTP error (HEPData answers 503 when it is down) fails here with a clear message
        # and is never stored in the cache as if it were a table; brief outages are retried.
        tmp = fn + ".part"
        subprocess.run(["curl", "-fsS", "-m", "90", "--retry", "6", "--retry-delay", "10",
                        "--retry-all-errors", "-o", tmp, url], check=True)
        os.replace(tmp, fn)
    blocks, cur = [], None
    for line in open(fn, encoding="utf-8"):
        line = line.rstrip("\n")
        if line.startswith("#:"):
            continue
        if not line.strip():
            cur = None
            continue
        if cur is None:
            cur = dict(header=line, rows=[]); blocks.append(cur)
            continue
        try:
            cur["rows"].append([float(x) for x in line.split(",")])
        except ValueError:
            pass
    for b in blocks:
        b["rows"] = np.array(b["rows"])
    return blocks


# ----------------------------------------------------------------------------- Test E (HEPData)

def small_systems(cache):
    """chi^2 = Nch (v2{2}^2) [+ v3] per class for pp 13 TeV, p-Pb 5.02, Xe-Xe 5.44, Pb-Pb 5.02."""
    systems = {"pp 13 TeV": (1, 2), "p-Pb 5.02 TeV": (10, 11), "Xe-Xe 5.44 TeV": (20, 21), "Pb-Pb 5.02 TeV": (31, 32)}
    onset = flow_onset_chi2(1.0)
    out = {}
    for name, (t2, t3) in systems.items():
        b2 = hepdata_table(1723697, f"Table {t2}", cache)[0]["rows"]
        b3 = hepdata_table(1723697, f"Table {t3}", cache)[0]["rows"]
        N = b2[:, 0]; v2 = b2[:, 3]; e2 = np.hypot(b2[:, 4], b2[:, 6])
        v3 = np.interp(N, b3[:, 0], b3[:, 3], left=np.nan, right=np.nan)
        rows = []
        for i in range(len(N)):
            c2 = N[i] * v2[i] ** 2
            c3 = N[i] * v3[i] ** 2 if np.isfinite(v3[i]) and v3[i] > 0 else 0.0
            tc = float(flow_tc(c2)[0] + (flow_tc(c3)[0] if c3 > 0 else 0.0))
            rows.append(dict(Nch=float(N[i]), v2=float(v2[i]), v2_err=float(e2[i]),
                             v3=float(v3[i]) if np.isfinite(v3[i]) else None,
                             chi2_v2=float(c2), chi2_v3=float(c3), C_nats=tc))
        cmax = max(r["C_nats"] for r in rows)
        cross = None
        Cs = np.array([r["C_nats"] for r in rows]); Ns = np.array([r["Nch"] for r in rows])
        idx = np.where((Cs[:-1] < 1) & (Cs[1:] >= 1))[0]
        if len(idx):
            i = idx[0]
            cross = float(np.exp(np.interp(0.0, np.log([Cs[i], Cs[i + 1]]), np.log([Ns[i], Ns[i + 1]]))))
        out[name] = dict(classes=rows, C_max=cmax, N_cross_1nat=cross)
    res = dict(onset_chi2=onset, systems=out)
    res["E3_pass"] = bool(out["pp 13 TeV"]["C_max"] < 1 and out["p-Pb 5.02 TeV"]["C_max"] < 1)
    return res


def strangeness_info(cache):
    """Per-event composition information D = M KL(p || p0) vs dN/deta, pp 7 TeV (ins1471838)."""
    pi = hepdata_table(1471838, "Table 40", cache)[0]["rows"]      # dN/dy of pi+ + pi-
    dn = pi[:, 0]; ypi = pi[:, 3]
    ratios = {}
    for name, t in (("K (2K0S)", 36), ("Lambda", 37), ("Xi", 38), ("Omega", 39), ("p", 47)):
        r = hepdata_table(1471838, f"Table {t}", cache)[0]["rows"]
        ratios[name] = np.interp(dn[::-1], r[::-1, 0], r[::-1, 3])[::-1]
    # p/pi table 47 is the baryon/meson ratio p/pi
    names = ["pi"] + list(ratios)
    Y = np.vstack([ypi] + [ratios[k] * ypi for k in ratios])          # yields per unit y
    M = Y.sum(0)
    P = Y / M
    p0 = P[:, -1]                                                     # lowest multiplicity class
    KL = np.sum(P * np.log(P / p0[:, None]), axis=0)
    D = M * KL
    # extrapolation in dN/deta with the measured trend of KL (power law over the top 5 classes)
    good = KL > 0
    sl, ic = np.polyfit(np.log(dn[good][:5]), np.log(KL[good][:5]), 1)
    grid = np.logspace(0.3, 3.5, 400)
    Mg = np.interp(grid, dn[::-1], M[::-1], right=np.nan)
    Mg = np.where(np.isfinite(Mg), Mg, grid * M[0] / dn[0])
    Dg = Mg * np.exp(ic) * grid ** sl
    cross = float(grid[np.argmax(Dg >= 1)]) if np.any(Dg >= 1) else None
    return dict(species=names, dNdeta=dn.tolist(), M=M.tolist(), KL=KL.tolist(), D_nats=D.tolist(),
                D_max_measured=float(D.max()), KL_power=float(sl), dNdeta_cross_1nat_extrapolated=cross,
                note="p_0 = lowest pp class (dN/deta = 2.26); species pi, K=2K0S, Lambda, Xi, Omega, p; "
                     "D is the information per event (one unit of rapidity) that tells the event's "
                     "composition from the independent-source composition")


# ----------------------------------------------------------------------------- AO2D (Test E, 2, 4, 5)

MULT_EDGES = np.array([5, 10, 15, 20, 30, 40, 50, 60, 80, 100, 125, 150, 175, 200, 250, 300, 400, 500,
                       700, 1000, 1500, 2000, 3000, 4500])


def load_summaries(sumdir):
    files = sorted(glob.glob(os.path.join(sumdir, "*.npz")))
    ev, trk, v0 = {}, {}, {}
    off = 0; runs = []; bsigns = []
    for i, fn in enumerate(files):
        z = np.load(fn)
        ne = len(z["ev_cent"])
        for k in z.files:
            if k.startswith("ev_"):
                ev.setdefault(k[3:], []).append(z[k])
            elif k.startswith("trk_"):
                a = z[k] + off if k == "trk_ev" else z[k]
                trk.setdefault(k[4:], []).append(a)
            elif k.startswith("v0_"):
                a = z[k] + off if k == "v0_ev" else z[k]
                v0.setdefault(k[3:], []).append(a)
        run = str(z["uri"]).split("/LHC15o/")[1].split("/")[0]
        runs.append(np.full(ne, int(run))); bsigns.append(int(z["bsign"]))
        off += ne
    cat = lambda d: {k: np.concatenate(v) for k, v in d.items()}
    E = cat(ev); E["run"] = np.concatenate(runs) if runs else np.array([])
    return E, cat(trk), cat(v0), dict(n_files=len(files), bsign_counts={str(b): bsigns.count(b) for b in set(bsigns)})


def event_selection(E):
    base = (E["cent"] < 90) & (np.abs(E["vz"]) < 10) & (E["ntrk"] > 0)
    # pile-up / bad-tracking cut: selected tracks vs SPD tracklets, central 99.5 % band per tracklet bin
    keep = base.copy()
    x = E["ntl05"].astype(float); y = E["ntrk"].astype(float)
    bins = np.unique(np.quantile(x[base], np.linspace(0, 1, 41)))
    idx = np.digitize(x, bins)
    for b in np.unique(idx[base]):
        m = base & (idx == b)
        if m.sum() < 20:
            continue
        lo, hi = np.quantile(y[m], [0.0025, 0.9975])
        r = y[m] / np.maximum(x[m], 1)
        rlo, rhi = np.quantile(r, [0.0025, 0.9975])
        keep[m] = (r >= rlo) & (r <= rhi)
    return keep, dict(n_events=int(len(base)), n_base=int(base.sum()), n_selected=int(keep.sum()))


def _qvec(phi, ev, n, nev, w=None):
    c = np.bincount(ev, weights=np.cos(n * phi), minlength=nev)
    s = np.bincount(ev, weights=np.sin(n * phi), minlength=nev)
    return c + 1j * s


def flow_classes(E, T, sel, rng, nbins_psi=48, nboot=100):
    """Per multiplicity class: v2{2,gap}, v3{2,gap}, c2{4}, DV-certified collective information."""
    evsel = np.where(sel)[0]
    nev = len(E["cent"])
    ok_t = sel[T["ev"]]
    phi = T["phi"][ok_t].astype(np.float64); eta = T["eta"][ok_t].astype(np.float64); tev = T["ev"][ok_t].astype(np.int64)
    M = np.bincount(tev, minlength=nev)
    out = []
    psi = np.linspace(0, 2 * np.pi, nbins_psi, endpoint=False)
    for lo, hi in zip(MULT_EDGES[:-1], MULT_EDGES[1:]):
        evc = evsel[(M[evsel] >= lo) & (M[evsel] < hi)]
        if len(evc) < 200:
            continue
        mask_e = np.zeros(nev, bool); mask_e[evc] = True
        mt = mask_e[tev]
        p, e_, te = phi[mt], eta[mt], tev[mt]
        # relabel events 0..n-1
        uniq, inv = np.unique(te, return_inverse=True)
        n = len(uniq); Mi = np.bincount(inv, minlength=n)
        res = dict(N_lo=int(lo), N_hi=int(hi), n_events=int(n), N_mean=float(Mi.mean()))
        vn = {}
        for h in (2, 3):
            A = e_ < -0.4; B = e_ > 0.4
            QA = _qvec(p[A], inv[A], h, n); QB = _qvec(p[B], inv[B], h, n)
            MA = np.bincount(inv[A], minlength=n); MB = np.bincount(inv[B], minlength=n)
            w = MA * MB
            g = w > 0
            num = np.real(QA[g] * np.conj(QB[g])); den = w[g]
            v2sq = num.sum() / den.sum()
            # jackknife-ish error by bootstrap of events
            bs = []
            for _ in range(nboot):
                j = rng.integers(0, g.sum(), g.sum())
                bs.append(num[j].sum() / den[j].sum())
            vn[h] = (v2sq, np.std(bs))
            res[f"v{h}sq_gap"] = float(v2sq); res[f"v{h}sq_gap_err"] = float(np.std(bs))
            res[f"v{h}_gap"] = float(math.sqrt(v2sq)) if v2sq > 0 else None
        # c2{4} (Q-cumulants, all tracks)
        Q2 = _qvec(p, inv, 2, n); Q4 = _qvec(p, inv, 4, n)
        Mf = Mi.astype(float)
        g = Mf >= 4
        w2 = Mf * (Mf - 1); w4 = Mf * (Mf - 1) * (Mf - 2) * (Mf - 3)
        two = (np.abs(Q2) ** 2 - Mf)
        four = (np.abs(Q2) ** 4 + np.abs(Q4) ** 2 - 2 * np.real(Q4 * np.conj(Q2) * np.conj(Q2))
                - 4 * (Mf - 2) * np.abs(Q2) ** 2 + 2 * Mf * (Mf - 3))

        def c24(j):
            t2 = two[j].sum() / w2[j].sum(); t4 = four[j].sum() / w4[j].sum()
            return t4 - 2 * t2 * t2
        jj = np.where(g)[0]
        c = c24(jj)
        bs = [c24(rng.choice(jj, len(jj))) for _ in range(nboot)]
        res["c24"] = float(c); res["c24_err"] = float(np.std(bs))
        # DV bound: critic uses v_n from the other half of the events
        half = (np.arange(n) % 2).astype(bool)
        vcrit = {}
        for hpart in (False, True):
            src = half != hpart                       # events NOT in this half
            vv = {}
            for h in (2, 3):
                A = (e_ < -0.4) & src[inv]; B = (e_ > 0.4) & src[inv]
                QA = _qvec(p[A], inv[A], h, n); QB = _qvec(p[B], inv[B], h, n)
                MA = np.bincount(inv[A], minlength=n); MB = np.bincount(inv[B], minlength=n)
                s2 = np.real(QA * np.conj(QB)).sum() / max((MA * MB).sum(), 1)
                vv[h] = math.sqrt(s2) if s2 > 0 else 0.0
            vcrit[hpart] = vv

        def critic(ph, iv, nn, which):
            Tsum = np.zeros(nn)
            for h in (2, 3):
                vh = np.array([vcrit[False][h], vcrit[True][h]])[which.astype(int)]
                vt = vh[iv]
                if np.all(vt == 0):
                    continue
                L = np.empty((nn, nbins_psi))
                for k, ps in enumerate(psi[: nbins_psi // h] if h > 1 else psi):
                    L[:, k] = np.bincount(iv, weights=np.log1p(2 * vt * np.cos(h * (ph - ps))), minlength=nn)
                L = L[:, : nbins_psi // h]
                m = L.max(1)
                Tsum += m + np.log(np.exp(L - m[:, None]).mean(1))
            return Tsum
        T_real = critic(p, inv, n, half)
        # mixed events: permute tracks within (run, class), keep event sizes
        run_e = E["run"][uniq]
        order = np.argsort(run_e[inv], kind="stable")
        p_s = p[order]; inv_s = inv[order]
        p_mix = p_s.copy()
        runs_t = run_e[inv_s]
        for r in np.unique(runs_t):
            mm = np.where(runs_t == r)[0]
            p_mix[mm] = p_s[mm][rng.permutation(len(mm))]
        T_mix = critic(p_mix, inv_s, n, half)
        a = T_real; b = T_mix

        def dv(ia, ib):
            bb = b[ib]; mb = bb.max()
            return a[ia].mean() - (mb + math.log(np.exp(bb - mb).mean()))
        C = dv(np.arange(n), np.arange(n))
        bs = [dv(rng.integers(0, n, n), rng.integers(0, n, n)) for _ in range(nboot)]
        res["C_DV"] = float(C); res["C_DV_err"] = float(np.std(bs))
        res["C_model_real"] = float(a.mean())          # plug-in under the flow model
        res["C_mix_meanT"] = float(b.mean())
        c2 = Mi.mean() * max(vn[2][0], 0); c3 = Mi.mean() * max(vn[3][0], 0)
        res["chi2_v2"] = float(c2); res["chi2_v3"] = float(c3)
        res["C_theory"] = float(flow_tc(c2)[0] + flow_tc(c3)[0])
        res["chi2_eff"] = float(chi2_eff(c2, c3))
        out.append(res)
    return out


def onset_from_classes(cls):
    N = np.array([c["N_mean"] for c in cls]); C = np.array([c["C_DV"] for c in cls])
    i = np.where((C[:-1] < 1) & (C[1:] >= 1))[0]
    if not len(i):
        return None
    i = i[0]
    # log-log interpolation where possible
    if C[i] > 0:
        Ns = float(np.exp(np.interp(0.0, [math.log(C[i]), math.log(C[i + 1])], [math.log(N[i]), math.log(N[i + 1])])))
    else:
        Ns = float(np.interp(1.0, [C[i], C[i + 1]], [N[i], N[i + 1]]))
    # chi2 at the onset from the gap v_n interpolated in log N
    v2 = np.array([c["v2sq_gap"] for c in cls]); v3 = np.array([c["v3sq_gap"] for c in cls])
    v2s = float(np.interp(math.log(Ns), np.log(N), v2)); v3s = float(np.interp(math.log(Ns), np.log(N), v3))
    c2, c3 = Ns * max(v2s, 0), Ns * max(v3s, 0)
    return dict(N_star=Ns, chi2_v2=c2, chi2_v3=c3, chi2_eff=chi2_eff(c2, c3), class_index=int(i))


def c24_sign_change(cls):
    """Lowest multiplicity above which c2{4} is negative (by > 1 sigma) in every class."""
    N = [c["N_mean"] for c in cls]
    neg = [c["c24"] + c["c24_err"] < 0 for c in cls]
    for i in range(len(cls)):
        if all(neg[i:]):
            return float(N[i]) if i == 0 else float(math.sqrt(N[i - 1] * N[i]))
    return None


def strange_classes(E, V, sel, M_trk):
    """Own K0S and Lambda counts per selected track in multiplicity classes (sideband subtracted)."""
    s = sel[V["ev"]]
    out = []
    pidpi = (np.abs(V["pid_pos_pi"]) < 4) & (np.abs(V["pid_neg_pi"]) < 4)
    k0 = s & (V["dca"] < 0.5) & (V["cpa"] > 0.998) & (V["r"] > 0.5) & pidpi & (V["pt"] > 0.4)
    la = s & (V["dca"] < 0.5) & (V["cpa"] > 0.998) & (V["r"] > 0.5) & (np.abs(V["pid_pos_pr"]) < 3) & \
        (np.abs(V["pid_neg_pi"]) < 4) & (V["pt"] > 0.6) & (np.abs(V["mK0"] - M_K0) > 0.01)
    lb = s & (V["dca"] < 0.5) & (V["cpa"] > 0.998) & (V["r"] > 0.5) & (np.abs(V["pid_neg_pr"]) < 3) & \
        (np.abs(V["pid_pos_pi"]) < 4) & (V["pt"] > 0.6) & (np.abs(V["mK0"] - M_K0) > 0.01)

    def count(m, mass, m0, w, sb1, sb2):
        x = mass[m]
        sig = np.abs(x - m0) < w
        side = ((x > m0 - sb2) & (x < m0 - sb1)) | ((x > m0 + sb1) & (x < m0 + sb2))
        return sig, side, w / (sb2 - sb1)
    evsel = np.where(sel)[0]
    for lo, hi in zip(MULT_EDGES[:-1], MULT_EDGES[1:]):
        evc = evsel[(M_trk[evsel] >= lo) & (M_trk[evsel] < hi)]
        if len(evc) < 200:
            continue
        me = np.zeros(len(sel), bool); me[evc] = True
        ntr = M_trk[evc].sum()
        r = dict(N_lo=int(lo), N_hi=int(hi), n_events=int(len(evc)), N_mean=float(M_trk[evc].mean()))
        for name, m, mass, m0, w, sb1, sb2 in (("K0S", k0, V["mK0"], M_K0, 0.012, 0.025, 0.045),
                                               ("Lambda", la, V["mL"], M_LAM, 0.006, 0.012, 0.022),
                                               ("antiLambda", lb, V["mLb"], M_LAM, 0.006, 0.012, 0.022)):
            mm = m & me[V["ev"]]
            sig, side, f = count(mm, mass, m0, w, sb1, sb2)
            S = sig.sum() - f * side.sum()
            r[name] = float(S); r[name + "_err"] = float(math.sqrt(sig.sum() + f * f * side.sum()))
            r[name + "_per_track"] = float(S / ntr)
        out.append(r)
    # composition information relative to the lowest class (detector-level)
    if out:
        base = out[0]
        for r in out:
            n_ch = r["N_mean"]
            y = np.array([n_ch, r["K0S"] / r["n_events"], (r["Lambda"] + r["antiLambda"]) / r["n_events"]])
            y0 = np.array([base["N_mean"], base["K0S"] / base["n_events"], (base["Lambda"] + base["antiLambda"]) / base["n_events"]])
            if np.all(y > 0) and np.all(y0 > 0):
                P = y / y.sum(); P0 = y0 / y0.sum()
                r["D_nats_detector"] = float(y.sum() * np.sum(P * np.log(P / P0)))
    return out


def decay_clock_data(V, sel):
    """K0S and Lambda proper decay lengths ct = r m / pT (2-30 cm window), sideband subtracted."""
    out = {}
    s = sel[V["ev"]]
    for name, mass, m0, w, sb1, sb2, cut, pdg in (
            ("K0S", V["mK0"], M_K0, 0.012, 0.025, 0.045,
             (np.abs(V["pid_pos_pi"]) < 4) & (np.abs(V["pid_neg_pi"]) < 4) & (V["pt"] > 0.4), 2.6844),
            ("Lambda", V["mL"], M_LAM, 0.006, 0.012, 0.022,
             (np.abs(V["pid_pos_pr"]) < 3) & (np.abs(V["pid_neg_pi"]) < 4) & (V["pt"] > 0.6) &
             (np.abs(V["mK0"] - M_K0) > 0.01), 7.89)):
        m = s & cut & (V["dca"] < 0.5) & (V["cpa"] > 0.998)
        ct = V["r"][m].astype(float) * m0 / V["pt"][m].astype(float)
        x = mass[m]
        sig = np.abs(x - m0) < w
        side = ((x > m0 - sb2) & (x < m0 - sb1)) | ((x > m0 + sb1) & (x < m0 + sb2))
        f = w / (sb2 - sb1)
        edges = np.linspace(2, 30, 57)
        hs, _ = np.histogram(ct[sig], edges); hb, _ = np.histogram(ct[side], edges)
        y = hs - f * hb; ey = np.sqrt(hs + f * f * hb)
        cen = 0.5 * (edges[1:] + edges[:-1])
        good = y > 0
        # weighted fit of log y vs ct
        wts = (y[good] / ey[good]) ** 2
        A = np.vstack([np.ones(good.sum()), cen[good]]).T
        cov = np.linalg.inv(A.T @ (A * wts[:, None]))
        beta = cov @ (A.T @ (wts * np.log(y[good])))
        ctau = -1 / beta[1]; ectau = math.sqrt(cov[1, 1]) / beta[1] ** 2
        ygrid = np.clip(y, 0, None)
        # survival from the fitted exponential for the tail and the data inside the window
        cum_in = np.cumsum(ygrid)
        tot_tail = math.exp(beta[0]) * (-1 / beta[1]) * math.exp(beta[1] * 30) / (edges[1] - edges[0])
        total = cum_in[-1] + tot_tail
        S_in = 1 - np.concatenate([[0], cum_in[:-1]]) / total
        tgrid = np.linspace(0, 12 * ctau, 600)
        S_tail = (tot_tail / total) * np.exp(-(tgrid[tgrid > 28] - 28) / ctau)
        t_all = np.concatenate([edges[:-1] - 2.0, tgrid[tgrid > 28]])
        S_all = np.concatenate([S_in, S_tail])
        I, Tst = bit_clock_from_survival(S_all, t_all)
        out[name] = dict(n_signal=float(y.sum()), ctau_cm=float(ctau), ctau_err_cm=float(ectau), pdg_ctau_cm=pdg,
                         ratio_to_pdg=float(ctau / pdg), N_T_empirical=float(math.exp(I)), T_star_cm=float(Tst),
                         hist_ct=cen.tolist(), hist_y=y.tolist(), hist_err=ey.tolist())
    return out


def tracklet_ratio(E, sel, cache):
    t = hepdata_table(1410589, "Table 2", cache)[0]["rows"]
    pub = {(r[1], r[2]): r[3] for r in t}
    pub05 = (pub[(0.0, 2.5)] + pub[(2.5, 5.0)]) / 2
    pub7080 = pub[(70.0, 80.0)]
    a = E["ntl05"][sel & (E["cent"] < 5)].mean(); b = E["ntl05"][sel & (E["cent"] >= 70) & (E["cent"] < 80)].mean()
    return dict(own_ratio=float(a / b), published_ratio=float(pub05 / pub7080), own_0_5=float(a), own_70_80=float(b),
                rel_diff=float(a / b / (pub05 / pub7080) - 1),
                H2b_pass=bool(abs(a / b / (pub05 / pub7080) - 1) < 0.10))


def number_patterns(E, sel, rng):
    """Test 5: primes, residues, parity of event multiplicities (selected tracks and tracklets)."""
    from scipy.stats import chi2 as chi2d, norm
    from sympy import isprime
    tests = []
    for key in ("ntrk", "ntl05"):
        x = E[key][sel].astype(int)
        h = np.bincount(x)
        # (a) primes vs local quadratic interpolation (neighbours n-2, n-1, n+1, n+2)
        lo, hi = 10, min(2000, len(h) - 3)
        z_obs, z_exp, var = 0.0, 0.0, 0.0
        for nn in range(lo, hi):
            if not isprime(nn):
                continue
            nb = np.array([h[nn - 2], h[nn - 1], h[nn + 1], h[nn + 2]], float)
            pred = (-nb[0] + 4 * nb[1] + 4 * nb[2] - nb[3]) / 6.0
            z_obs += h[nn]; z_exp += pred; var += h[nn] + (nb[0] + 16 * nb[1] + 16 * nb[2] + nb[3]) / 36.0
        zp = (z_obs - z_exp) / math.sqrt(var)
        tests.append(dict(sample=key, test="prime excess", z=float(zp), p=float(2 * norm.sf(abs(zp))),
                          excess_rel=float(z_obs / z_exp - 1)))
        # (b) residues mod m (the smooth multiplicity spectrum makes residues uniform to O(1/width))
        for m in range(2, 13):
            r = np.bincount(x[x >= 10] % m, minlength=m)
            # expected from the smooth spectrum: count per residue of the interpolated histogram
            hh = h.astype(float)
            sm = np.convolve(hh, np.ones(2 * m + 1) / (2 * m + 1), mode="same")
            ex = np.array([sm[10:][(np.arange(10, len(sm)) % m) == k].sum() for k in range(m)])
            ex *= r.sum() / ex.sum()
            c = float(((r - ex) ** 2 / ex).sum())
            tests.append(dict(sample=key, test=f"residues mod {m}", chi2=c, dof=m - 1, p=float(chi2d.sf(c, m - 1))))
    n_tests = len(tests)
    for t in tests:
        t["significant_bonferroni_0.01"] = bool(t["p"] < 0.01 / n_tests)
    return dict(tests=tests, n_tests=n_tests, any_significant=bool(any(t["significant_bonferroni_0.01"] for t in tests)))


# ----------------------------------------------------------------------------- Test 1 and 2

def collision_time_count(cache):
    """Planckian ticks from tau_0 to the HBT lifetime, per centrality (Pb-Pb 2.76 TeV)."""
    from scipy.optimize import curve_fit
    Rl = hepdata_table(1384807, "Table 3", cache)
    Rs = hepdata_table(1384807, "Table 2", cache)
    dn = hepdata_table(880049, "Table 1", cache)[0]["rows"]
    cents = ["0-5", "5-10", "10-20", "20-30", "30-40", "40-50", "50-60"]
    T_kin, tau0, g_star = 0.12, 0.6, 37.0
    c_s = 2 * math.pi ** 2 / 45 * g_star                      # s = c_s T^3 (ideal gas, hbar=c=1)
    rows = []
    for i, c in enumerate(cents):
        kT = Rl[i]["rows"][:, 0]; rl = Rl[i]["rows"][:, 1]; erl = np.hypot(Rl[i]["rows"][:, 2], Rl[i]["rows"][:, 4])
        mT = np.sqrt(kT ** 2 + M_PI ** 2)
        f = lambda m, tau: tau * np.sqrt(T_kin / m)
        (tau_f,), cov = curve_fit(f, mT, rl, p0=[8.0], sigma=erl, absolute_sigma=True)
        rside0 = Rs[i]["rows"][0, 1]
        A = math.pi * (math.sqrt(2) * rside0) ** 2               # transverse area at freeze-out (fm^2)
        dNdeta = dn[i, 3]
        S = 7.5 * dNdeta                                       # entropy per unit rapidity
        # T(tau) = hbarc (S / (A c_s tau))^(1/3); N_Pl = int T/hbar dtau = 1.5 [T tau] from tau0 to tau_f
        Ttau = lambda tau: HBARC * (S / (A * c_s * tau)) ** (1 / 3)
        N_pl = 1.5 * (Ttau(tau_f) * tau_f - Ttau(tau0) * tau0) / HBARC
        E = 1.5 * dNdeta * 0.55                                # GeV per unit rapidity (<m_T> ~ 0.55 GeV)
        N_ml = 2 * E * tau_f / (math.pi * HBARC)
        rows.append(dict(centrality=c, dNdeta=float(dNdeta), S_per_unit_eta=float(S), tau_f_fm=float(tau_f),
                         tau_f_err=float(math.sqrt(cov[0, 0])), T_at_tau_f_GeV=float(Ttau(tau_f)),
                         T0_GeV=float(Ttau(tau0)), N_planck=float(N_pl), N_margolus_levitin=float(N_ml),
                         sqrtS=float(math.sqrt(S))))
    S = np.array([r["S_per_unit_eta"] for r in rows]); Np = np.array([r["N_planck"] for r in rows])
    taus = np.array([r["tau_f_fm"] for r in rows])
    beta, c0 = np.polyfit(np.log(S), np.log(Np), 1)
    btau, _ = np.polyfit(np.log(S / 7.5), np.log(taus), 1)
    verdict = "records (linear)" if 0.85 <= beta <= 1.15 else "counter (sqrt)" if 0.40 <= beta <= 0.60 else "neither"
    return dict(rows=rows, beta=float(beta), tau_vs_dNdeta_exponent=float(btau), verdict=verdict,
                assumptions=dict(T_kin_GeV=T_kin, tau0_fm=tau0, g_star=g_star, entropy_per_charged=7.5,
                                 transverse_area="pi (sqrt2 R_side(kT=0.25))^2", mean_mT_GeV=0.55))


def entropy_energy(cache):
    """(2/Npart) dN/deta in central A-A vs sqrt(s_NN): PHOBOS 56/130 GeV, ALICE 2.76/5.02 TeV."""
    ph = hepdata_table(530501, "Table 1", cache)[0]["rows"]
    a276 = hepdata_table(880049, "Table 2", cache)[0]["rows"][0]
    a502 = hepdata_table(1410589, "Table 3", cache)[0]["rows"]
    npart_phobos, e_np = 330.0, 10.0                           # 0-6 % Au-Au (PHOBOS 2000)
    pts = [(56.0, ph[0, 1] / (npart_phobos / 2), math.hypot(ph[0, 4] / ph[0, 1], e_np / npart_phobos) * ph[0, 1] / (npart_phobos / 2)),
           (130.0, ph[1, 1] / (npart_phobos / 2), math.hypot(ph[1, 4] / ph[1, 1], e_np / npart_phobos) * ph[1, 1] / (npart_phobos / 2)),
           (2760.0, a276[1], a276[2]),
           (5020.0, 0.5 * (a502[0, 3] + a502[1, 3]), 0.5 * (a502[0, 4] + a502[1, 4]))]
    s = np.array([p[0] for p in pts]) ** 2; y = np.array([p[1] for p in pts]); e = np.array([p[2] for p in pts])
    w = (y / e) ** 2
    A = np.vstack([np.ones(len(s)), np.log(s)]).T
    cov = np.linalg.inv(A.T @ (A * w[:, None])); b = cov @ (A.T @ (w * np.log(y)))
    return dict(points=[dict(sqrt_sNN_GeV=p[0], dNdeta_per_pair=p[1], err=p[2], S_per_pair=7.5 * p[1]) for p in pts],
                alpha=float(b[1]), alpha_err=float(math.sqrt(cov[1, 1])), H2a_pass=bool(0.13 <= b[1] <= 0.18),
                npart_phobos_assumed=npart_phobos)


# ----------------------------------------------------------------------------- Test 3

def bern_kl(A):
    A = abs(A)
    return A * math.log((1 + A) / (1 - A))


def cp_arrow():
    # CPLEAR direct T violation (Phys. Lett. B 444 (1998) 43): A_T = (6.6 +- 1.3 +- 1.0) e-3
    A_T, eA = 6.6e-3, math.hypot(1.3e-3, 1.0e-3)
    dk = bern_kl(A_T)
    kaon = dict(A_T=A_T, A_T_err=eA, nats_per_event=dk, nats_per_event_range=[bern_kl(A_T - eA), bern_kl(A_T + eA)],
                events_for_arrow=ARROW_NATS / dk)
    # BaBar T violation (PRL 109 (2012) 211801): Delta S_T^+ = -1.37 +- 0.14 +- 0.06
    x_d = 0.769
    t = np.linspace(-40, 40, 160001); dt = t[1] - t[0]

    def kl(S1, S2):
        p = np.exp(-np.abs(t)) * (1 + S1 * np.sin(x_d * t)); q = np.exp(-np.abs(t)) * (1 + S2 * np.sin(x_d * t))
        p /= p.sum() * dt; q /= q.sum() * dt
        return float(np.sum(p * np.log(p / q)) * dt)
    dS = -1.37; edS = math.hypot(0.14, 0.06)
    b = kl(dS / 2, -dS / 2)
    Q_eff = 0.33                                   # effective tagging power at the B factories
    bmes = dict(Delta_S_T=dS, Delta_S_T_err=edS, nats_per_tagged_pair_perfect=b,
                nats_per_pair_with_tagging=b * Q_eff, nats_range=[kl((dS + edS) / 2, -(dS + edS) / 2), kl((dS - edS) / 2, -(dS - edS) / 2)],
                pairs_for_arrow_perfect=ARROW_NATS / b, note="rate law e^-G|dt| (1 + S sin(dm dt)), S = +-Delta S_T/2, x_d = 0.769")
    return dict(kaon=kaon, B0=bmes, H3a_pass=bool(dk < 1e-3), H3b_pass=bool(0.01 <= b <= 1.0))


def lhcb_kkk(lhcb_dir, rng):
    """Own A_CP in B+- -> K+- K+ K- from the LHCb open-data ntuples (record 4900)."""
    import uproot
    MK = 0.493677
    files = sorted(glob.glob(os.path.join(lhcb_dir, "B2HHH_Magnet*.root")))
    arrs = []
    for fn in files:
        tr = uproot.open(fn)["DecayTree"]
        br = [f"H{i}_{v}" for i in (1, 2, 3) for v in ("PX", "PY", "PZ", "ProbK", "ProbPi", "Charge", "isMuon")]
        arrs.append(tr.arrays(br, library="np"))
    if not arrs:
        return dict(status="no LHCb files")
    d = {k: np.concatenate([a[k] for a in arrs]) for k in arrs[0]}
    P = [np.stack([d[f"H{i}_PX"], d[f"H{i}_PY"], d[f"H{i}_PZ"]]) / 1000.0 for i in (1, 2, 3)]
    E = [np.sqrt((p ** 2).sum(0) + MK ** 2) for p in P]
    Ptot = P[0] + P[1] + P[2]; Etot = E[0] + E[1] + E[2]
    mB = np.sqrt(np.clip(Etot ** 2 - (Ptot ** 2).sum(0), 0, None))
    sel = np.ones(len(mB), bool)
    for i in (1, 2, 3):
        sel &= (d[f"H{i}_ProbK"] > 0.6) & (d[f"H{i}_ProbPi"] < 0.4) & (d[f"H{i}_isMuon"] == 0)
    q = d["H1_Charge"] + d["H2_Charge"] + d["H3_Charge"]
    sig = sel & (np.abs(mB - 5.2793) < 0.03)
    side = sel & (mB > 5.40) & (mB < 5.60)
    f = 0.06 / 0.20                               # sideband scale (flat background assumption, checked below)
    Np = (sig & (q > 0)).sum() - f * (side & (q > 0)).sum()
    Nm = (sig & (q < 0)).sum() - f * (side & (q < 0)).sum()
    A = (Nm - Np) / (Nm + Np)
    eA = math.sqrt((1 - A * A) / (Nm + Np))
    # Dalitz: m^2 of the two opposite-sign K pairs (low, high)
    def m2(a, b):
        e = E[a] + E[b]; p = P[a] + P[b]
        return e ** 2 - (p ** 2).sum(0)
    ch = [d["H1_Charge"], d["H2_Charge"], d["H3_Charge"]]
    osp = []
    for (a, b) in ((0, 1), (0, 2), (1, 2)):
        osp.append(np.where(ch[a] != ch[b], m2(a, b), np.nan))
    osp = np.vstack(osp)
    lo = np.nanmin(osp, 0); hi = np.nanmax(osp, 0)
    edges = np.linspace(0.9, 27, 9)

    def dalitz_kl(qq, w_sig=sig, w_side=side):
        hp = np.histogram2d(lo[w_sig & (qq > 0)], hi[w_sig & (qq > 0)], [edges, edges])[0] - \
            f * np.histogram2d(lo[w_side & (qq > 0)], hi[w_side & (qq > 0)], [edges, edges])[0]
        hm = np.histogram2d(lo[w_sig & (qq < 0)], hi[w_sig & (qq < 0)], [edges, edges])[0] - \
            f * np.histogram2d(lo[w_side & (qq < 0)], hi[w_side & (qq < 0)], [edges, edges])[0]
        hp = np.clip(hp, 0, None) + 0.5; hm = np.clip(hm, 0, None) + 0.5
        pp = hp / hp.sum(); pm = hm / hm.sum()
        return float(0.5 * (np.sum(pp * np.log(pp / pm)) + np.sum(pm * np.log(pm / pp))))
    kl_obs = dalitz_kl(q)
    null = []
    idx = np.where(sig | side)[0]
    for _ in range(200):
        qq = q.copy(); qq[idx] = q[idx][rng.permutation(len(idx))]
        null.append(dalitz_kl(qq))
    null = np.array(null)
    return dict(n_files=len(files), N_Bplus=float(Np), N_Bminus=float(Nm), A_CP=float(A), A_CP_err_stat=float(eA),
                published_A_CP=-0.036, published_err=0.008, H3c_pass=bool(abs(A + 0.036) < 2 * math.hypot(eA, 0.008)),
                nats_per_decay_global=bern_kl(A), decays_for_arrow_global=ARROW_NATS / max(bern_kl(A), 1e-12),
                dalitz_sym_kl_nats=kl_obs, dalitz_kl_shuffle_null_mean=float(null.mean()),
                dalitz_kl_shuffle_null_95=float(np.quantile(null, 0.95)),
                dalitz_kl_excess=float(kl_obs - null.mean()),
                note="CP (matter-antimatter) asymmetry; a T asymmetry only through CPT")


# ----------------------------------------------------------------------------- Test 4 (PDG)

def pdg_clocks():
    from particle import Particle
    rows = []
    for p in Particle.all():
        if p.pdgid < 0 or int(p.pdgid) >= 1000000000 or not p.mass or p.width is None or not (p.width > 0):
            continue
        rows.append(dict(name=p.name, pdgid=int(p.pdgid), mass_MeV=float(p.mass), width_MeV=float(p.width),
                         compton_ticks_per_lifetime=float(p.mass / p.width),
                         hadron=bool(p.pdgid.is_hadron)))
    q = np.array([r["compton_ticks_per_lifetime"] for r in rows]); had = np.array([r["hadron"] for r in rows])
    return dict(n=len(rows), log10_ticks_min=float(np.log10(q.min())), log10_ticks_max=float(np.log10(q.max())),
                frac_hadrons_ticks_lt2=float(np.mean(q[had] < 2)), n_hadrons=int(had.sum()),
                broadest=sorted(rows, key=lambda r: r["compton_ticks_per_lifetime"])[:6],
                longest=sorted(rows, key=lambda r: -r["compton_ticks_per_lifetime"])[:6],
                hist_log10_ticks=np.histogram(np.log10(q), bins=np.arange(-0.5, 31, 1.0))[0].tolist(),
                pdg_table="particle %s" % __import__("particle").__version__)


# ----------------------------------------------------------------------------- driver

def run(out, sumdir=None, lhcb_dir=None, cache="data/cern/hepdata", seed=20261214):
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(seed)
    R = dict(study="CE1", prereg="docs/research/CERN_COLLISIONS_PREREG.md (nprime 4adbf9b, 2026-12-14 05:41 UTC)")
    R["theory"] = dict(flow_onset_chi2=flow_onset_chi2(1.0), flow_C_at_chi2_1=float(flow_tc(1.0)[0]),
                       flow_arrow_chi2=flow_onset_chi2(ARROW_NATS), bit_clock=decay_bit_clock())
    R["E_small_systems"] = small_systems(cache)
    R["E_strangeness_pp"] = strangeness_info(cache)
    R["T1_time_count"] = collision_time_count(cache)
    R["T2_entropy_energy"] = entropy_energy(cache)
    R["T3_cp_arrow"] = cp_arrow()
    R["T4_pdg"] = pdg_clocks()
    R["T4_ensemble"] = ensemble_counter()
    if lhcb_dir:
        try:
            R["T3_lhcb"] = lhcb_kkk(lhcb_dir, rng)
        except Exception as e:                                   # documented, not hidden
            R["T3_lhcb"] = dict(status=f"failed: {e}")
    if sumdir:
        E, T, V, info = load_summaries(sumdir)
        sel, sinfo = event_selection(E)
        R["ao2d"] = dict(**info, **sinfo, runs=sorted(int(r) for r in np.unique(E["run"])))
        cls = flow_classes(E, T, sel, rng)
        R["E_flow_classes"] = cls
        on = onset_from_classes(cls)
        R["E1_onset"] = on
        R["E2_c24_sign_change_N"] = c24_sign_change(cls)
        M_trk = np.bincount(T["ev"][sel[T["ev"]]], minlength=len(E["cent"]))
        R["E4_strange_own"] = strange_classes(E, V, sel, M_trk)
        R["T4_decay_data"] = decay_clock_data(V, sel)
        R["T2_tracklets"] = tracklet_ratio(E, sel, cache)
        R["T5_patterns"] = number_patterns(E, sel, rng)
        R["mult_hist_ntrk"] = np.bincount(E["ntrk"][sel]).tolist()
    R["verdicts"] = verdicts(R)
    json.dump(R, open(os.path.join(out, "CE1_cern_collisions.json"), "w"), indent=1, default=float)
    return R


def verdicts(R):
    """Pre-registered bars -> PASS / FAIL / NOT TESTED, with the numbers."""
    V = []
    on = R.get("E1_onset")
    if on:
        ok = 1.5 <= on["chi2_eff"] <= 2.8
        V.append(("E1", "one-nat crossing at chi2_eff in [1.5, 2.8]", "PASS" if ok else "FAIL",
                  f"N* = {on['N_star']:.0f} tracks, chi2_eff = {on['chi2_eff']:.2f}"))
    else:
        V.append(("E1", "one-nat crossing at chi2_eff in [1.5, 2.8]", "NOT TESTED", "no crossing in the classes available"))
    cs = R.get("E2_c24_sign_change_N")
    if on and cs:
        ratio = on["N_star"] / cs
        V.append(("E2", "N* within x2 of the c2{4} < 0 onset", "PASS" if 0.5 <= ratio <= 2 else "FAIL",
                  f"c2{{4}} < 0 above N = {cs:.0f}; ratio {ratio:.1f}"))
    else:
        V.append(("E2", "N* within x2 of the c2{4} < 0 onset", "NOT TESTED", "missing onset or sign change"))
    ss = R["E_small_systems"]["systems"]
    V.append(("E3", "no pp or p-Pb class reaches one nat", "PASS" if R["E_small_systems"]["E3_pass"] else "FAIL",
              f"max {ss['pp 13 TeV']['C_max']:.3f} (pp), {ss['p-Pb 5.02 TeV']['C_max']:.3f} (p-Pb) nats"))
    st = R["E_strangeness_pp"]; x = st.get("dNdeta_cross_1nat_extrapolated")
    flowN = ss["Pb-Pb 5.02 TeV"]["N_cross_1nat"]
    if x and flowN:
        r = 1.38 * x / flowN
        V.append(("E4", "strangeness one-nat point within x3 of the flow onset", "PASS (extrapolated)" if 1 / 3 <= r <= 3 else "FAIL",
                  f"dN/deta ~ {x:.0f} (~{1.38 * x:.0f} in the barrel) vs {flowN:.0f}; measured max {st['D_max_measured']:.3f} nats"))
    else:
        V.append(("E4", "strangeness one-nat point within x3 of the flow onset", "NOT TESTED", "no crossing"))
    cls = R.get("E_flow_classes")
    if cls:
        big = 0
        for a, b in zip(cls[:-1], cls[1:]):
            da = (b["C_DV"] - b["C_theory"]) - (a["C_DV"] - a["C_theory"])
            if abs(da) > 3 * math.hypot(a["C_DV_err"], b["C_DV_err"]) and b["C_DV"] - a["C_DV"] > 0:
                big += 1
        V.append(("E5", "smooth onset, no step beyond the chi2 law", "PASS" if big == 0 else "FAIL", f"{big} step(s) > 3 sigma"))
    t1 = R["T1_time_count"]
    V.append(("H1", "time count vs entropy: records (1) or counter (1/2)", "NEITHER (as expected)" if t1["verdict"] == "neither" else t1["verdict"].upper(),
              f"slope {t1['beta']:.2f}"))
    t2 = R["T2_entropy_energy"]
    V.append(("H2a", "entropy per pair ~ s^alpha, alpha in [0.13, 0.18]", "PASS" if t2["H2a_pass"] else "FAIL", f"alpha = {t2['alpha']:.3f}"))
    tr = R.get("T2_tracklets")
    if tr:
        V.append(("H2b", "own tracklet ratio within 10 % of ALICE", "PASS" if tr["H2b_pass"] else "FAIL", f"{100 * tr['rel_diff']:+.1f} %"))
    t3 = R["T3_cp_arrow"]
    V.append(("H3a", "kaon arrow < 1e-3 nats per event", "PASS" if t3["H3a_pass"] else "FAIL", f"{t3['kaon']['nats_per_event']:.1e}"))
    V.append(("H3b", "B0 arrow 0.01-1 nat per tagged pair", "PASS" if t3["H3b_pass"] else "FAIL", f"{t3['B0']['nats_per_tagged_pair_perfect']:.2f}"))
    lh = R.get("T3_lhcb", {})
    if "A_CP" in lh:
        V.append(("H3c", "own LHCb A_CP(KKK) within 2 sigma of -0.036", "PASS" if lh["H3c_pass"] else "FAIL",
                  f"{lh['A_CP']:.3f} +- {lh['A_CP_err_stat']:.3f}"))
    dd = R.get("T4_decay_data")
    if dd:
        for k in ("K0S", "Lambda"):
            d = dd[k]
            ok1 = abs(d["ratio_to_pdg"] - 1) <= 0.10; ok2 = abs(d["N_T_empirical"] / R["theory"]["bit_clock"]["N_T"] - 1) <= 0.03
            V.append((f"H4a {k}", "c tau within 10 % of PDG and N_T = 1.197 within 3 %",
                      "PASS" if ok1 and ok2 else "FAIL" if not ok1 else "FAIL (N_T)",
                      f"c tau = {d['ctau_cm']:.2f} cm (x{d['ratio_to_pdg']:.3f}), N_T = {d['N_T_empirical']:.3f}"))
    en = R["T4_ensemble"]
    V.append(("H4b", "ensemble counter slope in [0.45, 0.55]", "PASS" if 0.45 <= en["beta"] <= 0.55 else "FAIL", f"{en['beta']:.2f}"))
    V.append(("H4c", "readable count 1.197 for every species (theorem)", "PASS", f"m/Gamma spans 10^{R['T4_pdg']['log10_ticks_min']:.1f}-10^{R['T4_pdg']['log10_ticks_max']:.0f}"))
    pat = R.get("T5_patterns")
    if pat:
        V.append(("T5", "no number-theoretic pattern (Bonferroni 0.01)", "PASS (null)" if not pat["any_significant"] else "FAIL",
                  f"{pat['n_tests']} tests, min p = {min(t['p'] for t in pat['tests']):.2g}"))
    return [dict(bar=a, prediction=b, verdict=c, numbers=d) for a, b, c, d in V]

"""Study T1c, part 2: the rate at which the Hardy-Littlewood (Gallagher) model approaches D.

Model: P_L(g) = s(g) e^{-g/L} / Z_L on even g, s(g) = prod_{p>=3} f_p(g) (mean 1), D = E[s ln s].
Write t = 2/L, l = ln(1/t) = ln(L/2). Theorem (gap-entropy paper v1.1, Section "rate"):

    Z_L - 1     = (1 - ln(2 pi L)/2) / L + O(L^{-3/2})
    D - Delta_1 = [ l ln l + c1 l + ln(4 pi) ln l + c0 + c_{-1}/l + O(l^{-2}) ] / (2L)

    c1 = gamma - 2 - ln 2 - D
    c0 = 2 + R1 + (gamma - 1 - ln 2 - D) ln(4 pi),
    R1 = gamma + ln 2 + sum_{p>=3} ln p [u_p + (1 - u_p) ln(1 - u_p)],  u_p = 1/(p-1).

The proof is a Mellin / Selberg-Delange argument: the Dirichlet series of s is C2 zeta(z) zeta(1+z) G(z)
(simple pole at z = 0 with residue -1/4) and that of s ln s is the same times R(z) = ln(1/z) - ln 2 + R1 z + ...
This module evaluates the constants and checks the expansion against the exact model (sieve of s up to
2*10^7 gaps of size 4*10^7).
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np

from .gapentropy import _sieve

C2 = 0.66016181584686957392781211001   # twin prime constant
D = 0.069600211921971544411784792564   # gap-entropy limit (nats)
GAMMA = 0.57721566490153286060651209008


def constants(N=10**7):
    """R1, c1, c0 and the 1/l, 1/l^2 coefficients (all in units of the bracket, i.e. times 1/(2L))."""
    import mpmath as mp
    mp.mp.dps = 30
    P = _sieve(N).astype(float)
    P = P[P > 2]
    lp = np.log(P)
    u = 1 / (P - 1)
    # sum ln p [u + (1-u) ln(1-u)]; terms ~ ln p / (2 p^2), tail sum_{p>N} ln p/(2p^2) ~ 1/(2N)
    S = float(np.sum(lp * (u + (1 - u) * np.log1p(-u)))) + 0.5 / N
    R1 = GAMMA + math.log(2) + S
    l4p = math.log(4 * math.pi)
    c1 = GAMMA - 2 - math.log(2) - D
    c0 = 2 + R1 + (GAMMA - 1 - math.log(2) - D) * l4p
    # 1/l and 1/l^2 terms: from the z^0 and z^1 coefficients of Gamma(z) D_s(z)
    # ln G derivatives at 0: G(z) = F(z)/zeta(1+z), F(z) = prod_{p>=3}(1 + p^-z/(p-2))
    lg1 = math.log(2)
    lg2 = -2 * math.log(2) ** 2 - 2 * (float(np.sum(lp**2 / (P - 1) ** 2)) + (math.log(N) + 1) / N)
    # third derivative of ln(1 + a x) + ln(1 - b x), x = p^-z, at z = 0 (sigma = a/(1+a), tau = b/(1-b))
    sg = 1 / (P - 1); tau = 1 / (P - 1)
    t3 = -lp**3 * sg * (1 - sg) * (1 - 2 * sg) + lp**3 * tau * (1 + tau) * (1 + 2 * tau)
    l2 = math.log(2)
    lg3 = float(np.sum(t3)) + 6 * (math.log(N) ** 2 + 2 * math.log(N) + 2) / N + l2**3 * 6   # tail; p = 2: tau = 1
    G = [1.0, lg1, (lg2 + lg1**2) / 2, (lg3 + 3 * lg1 * lg2 + lg1**3) / 6]
    zc = [float(c) for c in mp.taylor(mp.zeta, 0, 3)]
    zz = [float(c) for c in mp.taylor(lambda w: w * mp.zeta(1 + w) if w != 0 else mp.mpf(1), 0, 3)]
    gm = [float(c) for c in mp.taylor(lambda w: w * mp.gamma(w) if w != 0 else mp.mpf(1), 0, 3)]

    def mul(x, y):
        return [sum(x[i] * y[k - i] for i in range(k + 1)) for k in range(4)]
    Ds = [0.5 * c for c in mul(mul(zc, zz), G)]           # z*D_s(z): coefficients of z^-1 .. z^2 of D_s
    GD = mul(gm, Ds)                                     # z^2 Gamma D_s
    cm1 = -4 * GD[2]                                     # bracket coefficient of 1/l
    cm2 = 4 * GD[3]                                      # bracket coefficient of 1/l^2
    return dict(R1=R1, c1=c1, c0=c0, cm1=cm1, cm2=cm2, Bs=Ds[1], Bs_closed=-(GAMMA + l4p) / 4,
                lnG=[lg1, lg2, lg3], N=N)


def rate_formula(L, k, terms=4):
    """Asymptotic D - Delta_1(L) with 2 (l ln l, l), 3 (+ ln l), 4 (+ const), 5 (+1/l), 6 (+1/l^2) terms."""
    l = math.log(L / 2)
    parts = [l * math.log(l), k["c1"] * l, math.log(4 * math.pi) * math.log(l), k["c0"], k["cm1"] / l,
             k["cm2"] / l**2]
    return sum(parts[:terms]) / (2 * L)


def Z_formula(L):
    return (1 - math.log(2 * math.pi * L) / 2) / L


class ExactModel:
    """s(m) for g = 2m, m <= M, exact (all prime factors are <= M)."""

    def __init__(self, M):
        self.M = M
        ls = np.zeros(M + 1)
        for p in _sieve(M):
            if p > 2:
                ls[p::p] += math.log((p - 1) / (p - 2))
        ls += math.log(C2)
        self.ls = ls
        self.m = np.arange(M + 1, dtype=float)

    def deficit(self, L, tilt=0.0):
        """Exact even-gap deficit of P(g) prop. to s(g) e^{-g/L} g^{tilt/L}; also Z_L (tilt = 0)."""
        t = 2 / L
        mm = int(min(self.M, 40 / t))
        if 40 / t > self.M:
            raise ValueError("M too small for L")
        x = self.m[1:mm + 1]
        lw = -t * (x - 1) + math.log(-math.expm1(-t)) + tilt * np.log(2 * x) / L
        lp = self.ls[1:mm + 1] + lw
        Z = float(np.exp(lp).sum()) if tilt == 0 else float("nan")
        lp = lp - lp.max()
        P = np.exp(lp); S = P.sum(); P /= S; lnP = lp - math.log(S)
        mu = float((P * x).sum()); rq = 1 - 1 / mu
        lnQ = math.log(1 - rq) + (x - 1) * math.log(rq)
        return float((P * (lnP - lnQ)).sum()), Z


def run(out="docs/results/T1c_gap_rate.json", M=4 * 10**7, quick=False, log=print):
    t0 = time.time()
    if quick:
        M = 4 * 10**5
    k = constants(N=10**6 if quick else 10**7)
    log(f"c1={k['c1']:.6f} c0={k['c0']:.6f} R1={k['R1']:.12f} c-1={k['cm1']:.4f} c-2={k['cm2']:.4f}")
    E = ExactModel(M)
    Ls = [L for L in (10, 20, 41.4, 50, 69.1, 100, 200, 300, 500, 1e3, 2e3, 3e3, 5e3, 1e4, 2e4, 3e4, 5e4,
                      1e5, 2e5, 3e5, 5e5, 1e6, 2e6) if 40 * L / 2 <= M]
    rows = []
    for L in Ls:
        d, Z = E.deficit(L)
        d3, _ = E.deficit(L, tilt=1.0)
        row = dict(L=L, gap=D - d, Zm1=Z - 1, Z_formula=Z_formula(L), tilt_shift=d3 - d)
        for n in (2, 3, 4, 5, 6):
            row[f"formula{n}"] = rate_formula(L, k, n)
        rows.append(row)
        log(f"L={L:>9g}  D-Delta1={row['gap']:.6e}  formula(4)={row['formula4']:.6e}  "
            f"ratio={row['gap'] / row['formula4']:.4f}  L*l*(resid)={(row['gap'] - row['formula4']) * L * 2 * math.log(L / 2):+.3f}")
    # the v1.0 empirical fit: least squares of D - Delta_1 on (ln L / L, 1 / L) for L >= 1e3 (T1c model grid)
    from . import gapentropy as ge
    Lg = np.array([L for L in np.logspace(3, 6, 25) if 40 * L / 2 <= M])
    gg = np.array([D - E.deficit(L)[0] for L in Lg])
    a, b = np.linalg.lstsq(np.vstack([np.log(Lg) / Lg, 1 / Lg]).T, gg, rcond=None)[0]
    # local slope d(L (D - Delta_1)) / d ln L of the exact model, and of the theorem's leading terms
    slope = np.gradient(Lg * gg, np.log(Lg))
    th = np.array([L * rate_formula(L, k, 6) for L in Lg])
    tslope = np.gradient(th, np.log(Lg))
    local = [dict(L=float(L), exact=float(sl), theorem=float(ts), leading=(math.log(math.log(L / 2)) + 1 + k["c1"]) / 2)
             for L, sl, ts in zip(Lg[::4], slope[::4], tslope[::4])]
    R = dict(generated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), M=M, constants=k, rows=rows,
             empirical_fit=dict(a=float(a), b=float(b), range=[1e3, 1e6]),
             local_slope=local, seconds=time.time() - t0)
    if out:
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        with open(out, "w") as f:
            json.dump(R, f, indent=1)
    return R


def paper(results="docs/results/T1c_gap_rate.json", out="docs/paper/gap-entropy"):
    """rate_numbers.tex, rate_table.tex and figs/fig4_rate.pdf for the gap-entropy paper (v1.1)."""
    from .paper_gapentropy import _plt, _panel, C1, C2 as CO, C3, C4, K
    R = json.load(open(results))
    k = R["constants"]
    rows = R["rows"]
    os.makedirs(os.path.join(out, "figs"), exist_ok=True)
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
    ax = axs[0]
    L = np.array([r["L"] for r in rows]); gap = np.array([r["gap"] for r in rows])
    ax.semilogx(L, 2 * L * gap, "o", color=K, ms=3.2, label=r"exact model, $2L\,(D-\Delta_1)$")
    Lf = np.logspace(1, math.log10(L.max()), 300)
    for n, c, ls_, lab in ((2, C1, ":", r"$\ell\ln\ell+c_1\ell$"), (4, C3, "--", r"$+\ln(4\pi)\ln\ell+c_0$"),
                           (6, CO, "-", r"$+c_{-1}/\ell+c_{-2}/\ell^2$")):
        ax.semilogx(Lf, [2 * x * rate_formula(x, k, n) for x in Lf], ls_, color=c, lw=1.1, label=lab)
    ax.set_ylim(-5, 22)
    ax.set_xlabel(r"scale $L$ (mean gap)"); ax.set_ylabel(r"$2L\,(D-\Delta_1(L))$ (nats)")
    ax.legend(fontsize=6.6, loc="upper left")
    _panel(ax, "(a)")
    ax = axs[1]
    loc = R["local_slope"]
    xs = [r["L"] for r in loc]
    ax.semilogx(xs, [r["exact"] for r in loc], "o", color=K, ms=3.5, label="exact model")
    ax.semilogx(xs, [r["theorem"] for r in loc], "-", color=CO, lw=1.1, label="theorem (6 terms)")
    ax.semilogx(xs, [r["leading"] for r in loc], "--", color=C1, lw=1.0, label=r"$(\ln\ell+1+c_1)/2$")
    ax.axhline(R["empirical_fit"]["a"], color=C4, lw=0.9, ls=":")
    ax.text(1.5e4, R["empirical_fit"]["a"] - 0.03, f"v1.0 fit slope {R['empirical_fit']['a']:.3f}", color=C4, fontsize=7)
    ax.set_xlabel(r"scale $L$"); ax.set_ylabel(r"local slope $d[L(D-\Delta_1)]/d\ln L$")
    ax.legend(fontsize=6.8, loc="lower right")
    _panel(ax, "(b)")
    fig.tight_layout(); fig.savefig(os.path.join(out, "figs", "fig4_rate.pdf")); plt.close(fig)

    def r_at(Lv):
        return min(rows, key=lambda r: abs(math.log(r["L"] / Lv)))
    lines = [r"\begin{tabular}{rrrrrr}", r"\toprule",
             r"$L$ & $D-\Delta_1(L)$ & 4 terms & ratio & 6 terms & ratio\\", r"\midrule"]
    for Lv in (69.1, 100, 1e3, 1e4, 1e5, 1e6, 2e6):
        r = r_at(Lv)
        Ls = f"{r['L']:.0f}" if r["L"] < 1e3 else rf"$10^{{{int(round(math.log10(r['L'])))}}}$" if abs(math.log10(r['L']) - round(math.log10(r['L']))) < 1e-9 else rf"$2\cdot10^{{{int(math.log10(r['L'] / 2))}}}$"
        f = lambda v: f"{v:.4e}".replace("e-0", r"\times10^{-").replace("e-", r"\times10^{-") + "}"
        lines.append(rf"{Ls} & ${f(r['gap'])}$ & ${f(r['formula4'])}$ & {r['gap'] / r['formula4']:.4f} & ${f(r['formula6'])}$ & {r['gap'] / r['formula6']:.4f}\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(out, "rate_table.tex"), "w").write("\n".join(lines) + "\n")
    rz = r_at(1e6)
    tilt = max(abs(r["tilt_shift"]) * r["L"] for r in rows if r["L"] >= 50)
    N = dict(cone=f"{k['c1']:.6f}", czero=f"{k['c0']:.6f}", Rone=f"{k['R1']:.10f}", cmone=f"{k['cm1']:.4f}",
             cmtwo=f"{k['cm2']:.4f}", fitAnew=f"{R['empirical_fit']['a']:.3f}",
             slopelo=f"{R['local_slope'][0]['exact']:.2f}", slopehi=f"{R['local_slope'][-1]['exact']:.2f}",
             Zerr=(lambda v: f"{v:.1e}".split("e")[0] + r"\times10^{" + str(int(f"{v:.1e}".split("e")[1])) + "}")(abs(rz['Zm1'] - rz['Z_formula']) * rz['L']), tiltmax=f"{tilt:.3f}",
             ratiosix=f"{abs(rz['gap'] / rz['formula6'] - 1) * 1e4:.0f}")
    with open(os.path.join(out, "rate_numbers.tex"), "w") as fh:
        for key, v in N.items():
            fh.write(f"\\newcommand{{\\num{key}}}{{{v}}}\n")
    return N

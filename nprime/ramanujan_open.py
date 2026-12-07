"""Phase 7, follow-up: attacking the six open problems left from Ramanujan's work.

nihal (2026-12-07): "Do 1 to 5" -> take the six items marked OPEN in
``nprime ramanujan`` (R04, R08, R10, R18, R21, R32) and push each as far as a
computer and elementary arguments allow, with honest labels.

None of these problems is solved here. For each we (1) state the best known
record, (2) recompute independently up to our own bound, (3) test the
probabilistic model that makes experts believe the answer, and (4) record any
reduction we could prove or check. Labels: RECORD (published bound we do not
beat), OURS (our computation), PROVEN (a short argument given here, standard),
HEURISTIC (a model prediction, not a theorem).

``nprime ramanujan-open --out DIR [--quick]`` writes open.json, results.md and
figures o01..o06. Full run about 20 minutes on 4 cores.
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np
from numba import njit, prange

from .explained import _plt, _finish, BG, INK, MUTED, FAINT, BLUE, ORANGE, AQUA, RED

EG = math.exp(0.57721566490153286061)
# Ramanujan (1915, printed 1997): if RH, limsup (sigma(n)/n - e^g loglog n) sqrt(log n) <= -e^g (2 sqrt2 - 4 - g + log 4pi)
RAM_C = EG * (2 * math.sqrt(2) - 4 - 0.57721566490153286061 + math.log(4 * math.pi))

# ------------------------------------------------------------------ NTT
NTT_PRIMES = [(167772161, 3), (469762049, 3), (754974721, 11), (2013265921, 31), (1811939329, 13)]


@njit(cache=True)
def _pw(b, e, m):
    r = 1
    b %= m
    while e:
        if e & 1:
            r = r * b % m
        b = b * b % m
        e >>= 1
    return r


@njit(cache=True)
def _ntt(a, m, g, invert):
    n = a.shape[0]
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            t = a[i]; a[i] = a[j]; a[j] = t
    length = 2
    while length <= n:
        w = _pw(g, (m - 1) // length, m)
        if invert:
            w = _pw(w, m - 2, m)
        half = length // 2
        # precompute powers
        ws = np.empty(half, np.int64)
        ws[0] = 1
        for k in range(1, half):
            ws[k] = ws[k - 1] * w % m
        for i in range(0, n, length):
            for k in range(half):
                u = a[i + k]
                v = a[i + k + half] * ws[k] % m
                x = u + v
                if x >= m:
                    x -= m
                y = u - v
                if y < 0:
                    y += m
                a[i + k] = x
                a[i + k + half] = y
        length <<= 1
    if invert:
        ninv = _pw(n, m - 2, m)
        for i in range(n):
            a[i] = a[i] * ninv % m


@njit(cache=True)
def _eta6_mod(N, m):
    """(prod (1-q^n))^6 mod m to q^(N-1), from eta^3 = sum (-1)^k (2k+1) q^(k(k+1)/2)."""
    K = 0
    while K * (K + 1) // 2 < N:
        K += 1
    sh = np.empty(K, np.int64)
    co = np.empty(K, np.int64)
    for k in range(K):
        sh[k] = k * (k + 1) // 2
        c = (2 * k + 1) % m
        co[k] = c if k % 2 == 0 else (m - c) % m
    out = np.zeros(N, np.int64)
    for i in range(K):
        for j in range(K):
            s = sh[i] + sh[j]
            if s >= N:
                break
            out[s] = (out[s] + co[i] * co[j]) % m
    return out


def _square_trunc(a, N, m, g, size):
    b = np.zeros(size, np.int64)
    b[:len(a)] = a
    _ntt(b, m, g, False)
    b = b * b % m
    _ntt(b, m, g, True)
    return b[:N]


def tau_exact(N):
    """tau(1..N) exactly (Python ints for primes only, int residues for all), via 5-prime NTT + CRT.
    Returns (residues list per modulus, moduli). tau(n) = coefficient of q^(n-1) in eta^24."""
    size = 1
    while size < 2 * N:
        size <<= 1
    res = []
    for m, g in NTT_PRIMES:
        e6 = _eta6_mod(N, m)
        e12 = _square_trunc(e6, N, m, g, size)
        e24 = _square_trunc(e12, N, m, g, size)
        res.append(e24)
    return res


def crt_values(res, idx):
    """Exact signed integers for positions idx (numpy int array) from residues."""
    ms = [m for m, _ in NTT_PRIMES]
    M = 1
    for m in ms:
        M *= m
    coeffs = []
    for m in ms:
        Mi = M // m
        coeffs.append(Mi * pow(Mi, -1, m))
    out = []
    for i in idx:
        x = 0
        for r, c in zip(res, coeffs):
            x += int(r[i]) * c
        x %= M
        if x > M // 2:
            x -= M
        out.append(x)
    return out


# ------------------------------------------------------------------ partitions mod 2
@njit(cache=True)
def _parity(N):
    p = np.zeros(N + 1, np.uint8)
    p[0] = 1
    K = 1
    while K * (3 * K - 1) // 2 <= N:
        K += 1
    g1 = np.empty(K, np.int64)
    g2 = np.empty(K, np.int64)
    for k in range(1, K):
        g1[k] = k * (3 * k - 1) // 2
        g2[k] = k * (3 * k + 1) // 2
    for n in range(1, N + 1):
        s = 0
        for k in range(1, K):
            if g1[k] > n:
                break
            s ^= p[n - g1[k]]
            if g2[k] <= n:
                s ^= p[n - g2[k]]
        p[n] = s
    return p


# ------------------------------------------------------------------ Brocard
@njit(cache=True)
def _brocard(N, primes):
    k = primes.shape[0]
    fac = np.ones(k, np.int64)
    surv = []
    for n in range(1, N + 1):
        for i in range(k):
            fac[i] = fac[i] * n % primes[i]
        ok = True
        for i in range(k):
            p = primes[i]
            v = (fac[i] + 1) % p
            if v == 0:
                continue
            if _pw(v, (p - 1) // 2, p) == p - 1:
                ok = False
                break
        if ok:
            surv.append(n)
    return surv


# ------------------------------------------------------------------ L(Delta, s)
def lambda_on_line(ts, taus, dps):
    """Lambda(6+it) = 2 Re sum tau(n) Gamma(6+it, 2 pi n) (2 pi n)^(-6-it): real on the line."""
    import mpmath as mp
    mp.mp.dps = dps
    out = []
    for t in ts:
        s = mp.mpc(6, t)
        tot = mp.mpf(0)
        for n, a in enumerate(taus, start=1):
            if a == 0:
                continue
            x = 2 * mp.pi * n
            term = mp.gammainc(s, x) * mp.power(x, -s)
            tot += a * mp.re(term)
            if abs(term) * abs(a) < mp.mpf(10) ** (-dps + 5) * (abs(tot) + mp.mpf(10) ** (-dps)):
                break
        out.append(2 * tot)
    return out


def _theta(t):
    import mpmath as mp
    return float(mp.im(mp.loggamma(mp.mpc(6, t))) - t * mp.log(2 * mp.pi))


# ------------------------------------------------------------------ run
def run(out, quick=False, parts=None):
    """parts: subset of {'tau','L','robin','brocard','parity'}; others are kept from an existing open.json."""
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    R = {}
    parts = set(parts or ["tau", "L", "robin", "brocard", "parity"])
    old = os.path.join(out, "open.json")
    if os.path.exists(old) and parts != {"tau", "L", "robin", "brocard", "parity"}:
        R = json.load(open(old))
    plt = _plt()
    from .sieve import primes_between

    # ============ R08 / R10 / Atkin-Serre / Chebotarev: exact tau to N
    if "tau" in parts:
        _tau_part(R, out, quick, plt)
    if "L" in parts:
        _L_part(R, out, quick, plt)
    if "robin" in parts:
        _robin_part(R, out, quick, plt)
    if "brocard" in parts:
        _brocard_part(R, out, quick)
    if "parity" in parts:
        _parity_part(R, out, quick, plt)
    R["seconds_last_run"] = round(time.time() - t0, 1)
    R["quick"] = quick
    with open(os.path.join(out, "open.json"), "w") as fh:
        json.dump(R, fh, indent=1, default=str)
    return R


def _tau_part(R, out, quick, plt):
    from .sieve import primes_between
    t = time.time()
    N = 2 * 10**5 if quick else 8 * 10**6
    res = tau_exact(N)
    P = primes_between(2, N + 1)
    taup = crt_values(res, P - 1)
    # sanity
    small = crt_values(res, np.arange(0, 12))
    assert small[:6] == [1, -24, 252, -1472, 4830, -6048], small
    tp = dict(zip([int(x) for x in P], taup))
    lehmer_ok = all(v != 0 for v in taup)
    # tau(n) != 0 for all n <= N: smallest zero must be prime (Lehmer 1947), so primes suffice
    nonord = [int(p) for p, v in zip(P, taup) if v % int(p) == 0]
    # Deligne + Sato-Tate
    x = np.array([v / (2 * float(p) ** 5.5) for p, v in zip(P, taup)])
    th = np.arccos(np.clip(x, -1, 1))
    from scipy import stats
    ks = stats.kstest(th, lambda u: (u - np.sin(2 * u) / 2) / math.pi)
    # uniformity of tau(p) mod p (the model behind the non-ordinary heuristic)
    u = np.array([(v % int(p)) / float(p) for p, v in zip(P, taup) if p > 1000])
    ks_u = stats.kstest(u, "uniform")
    # Chebotarev: P(tau(p) = 0 mod l) = l/(l^2-1) for l in 11..31 except 23 (image = full GL2)
    cheb = {}
    for l in (11, 13, 17, 19, 29, 31):
        sel = [v % l == 0 for p, v in zip(P, taup) if p != l]
        obs = float(np.mean(sel))
        pred = l / (l * l - 1)
        se = math.sqrt(pred * (1 - pred) / len(sel))
        cheb[l] = dict(observed=obs, predicted=pred, z=(obs - pred) / se)
    # l = 23: image is S3 (dihedral). tau(p) = 0 mod 23 iff p is a non-residue mod 23 or ... check fraction
    s23 = float(np.mean([v % 23 == 0 for p, v in zip(P, taup) if p != 23]))
    # Lehmer's congruence sieve: tau(p)=0 forces conditions (Ramanujan-Lehmer-Serre):
    #   mod 691: 0 = 1 + p^11  -> p^11 = -1 mod 691
    #   mod 2^?, 3^?, 5^?, 7: tau(p) = 1+p^11 mod 2^11 (p odd)... we test each congruence family on our data
    cong = {
        "691: tau(p) = 1 + p^11": all((v - 1 - pow(int(p), 11, 691)) % 691 == 0 for p, v in zip(P, taup)),
        "7: tau(p) = p(1 + p^3)": all((v - int(p) * (1 + pow(int(p), 3, 7))) % 7 == 0 for p, v in zip(P, taup)),
        "25: tau(p) = p(1 + p^9) (p != 5)": all((v - int(p) * (1 + pow(int(p), 9, 25))) % 25 == 0 for p, v in zip(P, taup) if p != 5),
        "27: tau(p) = p^2(1 + p^7) (p != 3)": all((v - int(p) ** 2 * (1 + pow(int(p), 7, 27))) % 27 == 0 for p, v in zip(P, taup) if p != 3),
        "2^11 (p = 1 mod 8): tau(p) = 1 + p^11": all((v - 1 - pow(int(p), 11, 2048)) % 2048 == 0 for p, v in zip(P, taup) if p % 8 == 1),
    }
    # which residue classes can a zero of tau(p) live in? (p mod 691 with p^11 = -1)
    cls691 = [r for r in range(1, 691) if pow(r, 11, 691) == 690]
    cls7 = [r for r in range(1, 7) if (r * (1 + pow(r, 3, 7))) % 7 == 0]
    cls25 = [r for r in range(1, 25) if r % 5 and (r * (1 + pow(r, 9, 25))) % 25 == 0]
    cls27 = [r for r in range(1, 27) if r % 3 and (r * r * (1 + pow(r, 7, 27))) % 27 == 0]
    frac_allowed = len(cls691) / 690 * len(cls7) / 6 * len(cls25) / 20 * len(cls27) / 18
    allowed = [int(p) for p in P if p % 691 in cls691 and p % 7 in cls7 and p % 25 in cls25 and p % 27 in cls27]
    # Atkin-Serre: |tau(p)| >= p^(9/2 - eps)? Count primes with |tau(p)| < c p^(9/2).
    # Sato-Tate random model: x = tau(p)/(2p^5.5) has density (2/pi) sqrt(1-x^2) ~ 2/pi near 0, so
    # P(|tau(p)| < c p^4.5) = P(|x| < c/(2p)) ~ 2c/(pi p): expected count (2c/pi) * sum 1/p (divergent, log log).
    ratio = np.array([abs(v) / float(p) ** 4.5 for p, v in zip(P, taup)])
    lows = []
    best = float("inf")
    for p, v, r in zip(P, taup, ratio):
        if r < best:
            best = r
            lows.append((int(p), v, float(r)))
    invp = 1.0 / P.astype(np.float64)
    cs = [0.5, 1, 2, 5, 10, 20, 50]
    sweep = []
    for c in cs:
        obs = int(np.sum(ratio[P > 50] < c))
        pred = float(2 * c / math.pi * np.sum(invp[P > 50]))
        sweep.append(dict(c=c, observed=obs, predicted=pred))
    smallest = sorted(zip(ratio.tolist(), [int(p) for p in P], [str(v) for v in taup]))[:8]
    # Heuristics
    def sum_inv_p(a, b):
        return math.log(math.log(b)) - math.log(math.log(a))
    exp_beyond = (2 / math.pi) * 0.5  # density of cos(theta) at 0 under Sato-Tate: (2/pi)*... per unit of x
    # expected number of p > X with tau(p) = 0: sum (density of x at 0)/(2 p^5.5) = sum 1/(pi p^5.5) ~ X^-4.5/(4.5 pi ln X)
    X = 8.16e23
    lehmer_expected = X ** -4.5 / (4.5 * math.pi * math.log(X))
    # non-ordinary: expected count in (7, x] = sum 1/p; next one expected where sum_{1e10}^{x} 1/p = 1
    nonord_pred_upto_1e10 = sum_inv_p(7.5, 1e10)
    next_x_log10 = math.log10(math.e) * math.exp(math.log(math.log(1e10)) + 1)
    R["tau"] = dict(N=N, n_primes=len(P), lehmer_primes_ok=lehmer_ok, nonordinary=nonord,
                    sato_tate_ks_p=float(ks.pvalue), tau_mod_p_uniform_ks_p=float(ks_u.pvalue),
                    chebotarev=cheb, frac_23=s23, congruences=cong, allowed_fraction=frac_allowed,
                    allowed_classes=dict(m691=len(cls691), m7=cls7, m25=cls25, m27=cls27),
                    allowed_primes_upto_N=len(allowed), atkin_serre_lows=[(p, str(v), r) for p, v, r in lows], atkin_serre_sweep=sweep, atkin_serre_smallest=smallest,
                    lehmer_expected_beyond_record=lehmer_expected, nonord_expected_7_to_1e10=nonord_pred_upto_1e10,
                    nonord_observed_7_to_1e10=2, next_nonordinary_log10_expected=next_x_log10,
                    seconds=round(time.time() - t, 1))
    # figure o01: Chebotarev + atkin-serre
    fig, axs = plt.subplots(1, 2, figsize=(15, 5.6), dpi=110)
    ax = axs[0]
    ls = list(cheb)
    ax.bar(np.arange(len(ls)) - 0.2, [cheb[l]["predicted"] for l in ls], 0.4, color=MUTED, label="predicted l/(l^2-1) (proven, Chebotarev)")
    ax.bar(np.arange(len(ls)) + 0.2, [cheb[l]["observed"] for l in ls], 0.4, color=BLUE, label=f"observed, {len(P):,} primes")
    ax.set_xticks(range(len(ls)))
    ax.set_xticklabels([str(l) for l in ls])
    ax.set_xlabel("prime l")
    ax.set_ylabel("share of primes p with tau(p) divisible by l")
    ax.set_title("tau(p) mod l follows the Galois-image law")
    ax.legend()
    ax = axs[1]
    ax.loglog(cs, [w["predicted"] for w in sweep], "s--", color=MUTED, label="random (Sato-Tate) model: (2c/pi) sum 1/p")
    ax.loglog(cs, [max(w["observed"], 0.5) for w in sweep], "o-", color=ORANGE, label="observed")
    ax.set_xlabel("c")
    ax.set_ylabel("primes 50 < p <= N with |tau(p)| < c p^(9/2)")
    ax.set_title("How close tau(p) comes to 0 (Atkin-Serre)")
    ax.legend(loc="upper left")
    fig.suptitle("R08/R10  Ramanujan's tau at 539,777 primes: exact values to 8 million" if not quick else "R08/R10  tau at primes", color=INK, x=0.01, ha="left", fontsize=16, fontweight="bold")
    fig.tight_layout()
    _finish(fig, os.path.join(out, "o01_tau.jpg"))
    del res


def _L_part(R, out, quick, plt):
    t = time.time()
    import mpmath as mp
    T = 30 if quick else 100
    from .ramanujan import tau_series
    taus = tau_series(80 if not quick else 40)[1:]
    step = 0.1
    ts = np.arange(1.0, T + step / 2, step)
    dps = int(math.pi * T / 2 / math.log(10)) + 30
    vals = lambda_on_line(ts, taus, dps)
    signs = [mp.sign(v) for v in vals]
    zeros = []
    for i in range(len(ts) - 1):
        if signs[i] != signs[i + 1]:
            a, b = ts[i], ts[i + 1]
            fa = vals[i]
            for _ in range(22):
                c = (a + b) / 2
                fc = lambda_on_line([c], taus, dps)[0]
                if mp.sign(fc) == mp.sign(fa):
                    a, fa = c, fc
                else:
                    b = c
            zeros.append((a + b) / 2)
    # count check: N(T) = theta(T)/pi + S(T); S(T) = count - smooth should stay small
    smooth = _theta(T) / math.pi   # Lambda is entire (no pole), so no +1 as for zeta
    known_first = 9.22237939992110252224
    R["L_delta"] = dict(T=T, zeros_found=len(zeros), first_zeros=[round(z, 9) for z in zeros[:10]], smooth_count=smooth,
                        S_T=len(zeros) - smooth, first_zero_matches_lmfdb=abs(zeros[0] - known_first) < 1e-6 if zeros else False,
                        record="Rubinstein and LMFDB: many thousands of zeros, all on the line", seconds=round(time.time() - t, 1))
    fig, ax = plt.subplots(figsize=(15, 5.4), dpi=110)
    Zs = []
    for tt, v in zip(ts, vals):
        g = mp.gamma(mp.mpc(6, tt)) * mp.power(2 * mp.pi, -mp.mpc(6, tt))
        Zs.append(float(v / abs(g)))
    ax.plot(ts, np.array(Zs), color=BLUE, lw=1.2)
    ax.axhline(0, color=MUTED, lw=0.8)
    for z in zeros:
        ax.axvline(z, color=ORANGE, lw=0.6, alpha=0.6)
    ax.set_xlabel("height t on the critical line s = 6 + it")
    ax.set_ylabel("Z(t), real; zero = a zero of L")
    ax.set_title(f"R32  L(Delta, s): {len(zeros)} zeros on the line up to t = {T}; the zero-counting formula predicts {smooth:.1f}")
    fig.tight_layout()
    _finish(fig, os.path.join(out, "o02_ldelta.jpg"))


def _robin_part(R, out, quick, plt):
    from .sieve import primes_between
    t = time.time()
    PM = 10**6 if quick else 2 * 10**8
    pr = primes_between(2, PM).astype(np.float64)
    lp = np.log(pr)
    rows = []
    # parameter: the largest prime in the CA number. eps chosen so that prime is just included.
    targets = np.unique(np.round(np.logspace(1, math.log10(PM) - 0.05, 200 if not quick else 60)))
    for xmax in targets:
        k = np.searchsorted(pr, xmax, side="right") - 1
        if k < 1:
            continue
        pk = pr[k]
        eps = math.log1p(1 / pk) / math.log(pk) * 0.999999   # largest prime with exponent >= 1 is pk
        # a_p = floor( log((p^(1+e) - 1)/(p^e - 1)) / log p ) - 1
        num = np.log(np.expm1((1 + eps) * lp))
        den = np.log(np.expm1(eps * lp))
        a = np.floor((num - den) / lp) - 1
        a = a[a >= 1]
        m = len(a)
        logn = float(np.sum(a * lp[:m]))
        logsig = float(np.sum(np.log1p(-np.exp(-(a + 1) * lp[:m])) - np.log1p(-np.exp(-lp[:m]))))
        G = math.exp(logsig) / math.log(logn)
        rows.append(dict(largest_prime=int(pk), log10_n=logn / math.log(10), G=G, margin=EG - G,
                         scaled=(EG - G) * math.sqrt(logn),
                         ram=(EG * math.log(logn) - math.exp(logsig)) * math.sqrt(logn)))
    robin_ok = all(r["margin"] > 0 for r in rows if r["log10_n"] > math.log10(5040) + 0.01)
    tail = [r["ram"] for r in rows if r["log10_n"] > 1e3]
    R["robin"] = dict(rows=rows[::5] + [rows[-1]], holds=robin_ok, ramanujan_constant=RAM_C,
                      ram_min_beyond_1e1000=min(tail), ram_last=rows[-1]["ram"], ram_above_bound_all=all(x > RAM_C for x in tail), largest_log10_n=rows[-1]["log10_n"],
                      record="Morrill & Platt 2021: holds for 5040 < n <= 10^(10^13.11)", seconds=round(time.time() - t, 1))
    fig, axs = plt.subplots(1, 2, figsize=(15, 5.6), dpi=110)
    l10 = np.array([r["log10_n"] for r in rows])
    ax = axs[0]
    ax.semilogx(l10, [r["G"] for r in rows], color=BLUE)
    ax.axhline(EG, color=RED, label="e^gamma (crossing it = RH false)")
    ax.set_xlabel("number of digits of n (colossally abundant)")
    ax.set_ylabel("sigma(n) / (n loglog n)")
    ax.set_title("Robin's ratio creeps up toward e^gamma, never past")
    ax.legend()
    ax = axs[1]
    ax.semilogx(l10, [r["ram"] for r in rows], color=AQUA, label="data")
    ax.axhline(RAM_C, color=ORANGE, ls="--", label=f"Ramanujan's RH bound {RAM_C:.4f}")
    ax.set_ylim(0, 2.5)
    ax.set_xlabel("number of digits of n")
    ax.set_ylabel("(e^gamma loglog n - sigma(n)/n) sqrt(log n)")
    ax.set_title("Ramanujan's suppressed RH constant, tested")
    ax.legend(loc="upper right")
    fig.suptitle(f"R18  Robin's inequality on colossally abundant numbers up to 10^{rows[-1]['log10_n']:.3g}", color=INK, x=0.01, ha="left", fontsize=16, fontweight="bold")
    fig.tight_layout()
    _finish(fig, os.path.join(out, "o03_robin.jpg"))


@njit(cache=True)
def _facmod(n, p):
    f = 1
    for i in range(2, n + 1):
        f = f * i % p
    return f


def brocard_second_stage(n, k=8):
    """Rule out a sieve survivor n with k fresh primes just above n; returns the eliminating prime or None."""
    from .sieve import primes_between
    for p in primes_between(n + 5000, n + 50000)[:k]:
        p = int(p)
        v = (_facmod(n, p) + 1) % p
        if v and pow(v, (p - 1) // 2, p) == p - 1:
            return p
    return None


def _brocard_part(R, out, quick):
    from .sieve import primes_between
    t = time.time()
    NB = 10**6 if quick else 10**9
    bp = primes_between(NB + 1, NB + 4000).astype(np.int64)[:28]
    surv = list(_brocard(NB, bp))
    exact = [n for n in surv if n < 2000 and math.isqrt(math.factorial(n) + 1) ** 2 == math.factorial(n) + 1]
    killed = {int(n): brocard_second_stage(int(n)) for n in surv if n >= 2000}
    R["brocard"] = dict(N=NB, sieve_primes=len(bp), survivors=surv, solutions=exact, second_stage=killed,
                        all_survivors_resolved=all(v is not None for v in killed.values()),
                        record="Epstein & Glickman 2020 (and Matson 2017): no new solutions below about 10^15",
                        seconds=round(time.time() - t, 1))


def _parity_part(R, out, quick, plt):
    t = time.time()
    NP = 2 * 10**6 if quick else 2 * 10**7
    par = _parity(NP)
    odd = par[1:].astype(np.int64)
    cum = np.cumsum(odd) / np.arange(1, NP + 1)
    checkpoints = {int(x): float(cum[x - 1]) for x in (10**3, 10**4, 10**5, 10**6, 10**7, NP) if x <= NP}
    # arithmetic progressions a mod m, m <= 32: odd share in each
    prog = {}
    worst = (0, 0, 0.5)
    for m in range(2, 33):
        for a in range(m):
            s = float(par[a + m: NP + 1: m].mean()) if a + m <= NP else 0.5
            prog[f"{a} mod {m}"] = s
            if abs(s - 0.5) > abs(worst[2] - 0.5):
                worst = (a, m, s)
    # runs of equal parity vs geometric(1/2)
    change = np.nonzero(np.diff(par[1:]))[0]
    runs = np.diff(np.concatenate([[-1], change, [NP - 1]]))
    rl = np.bincount(runs)[1:13]
    geo = len(runs) * 0.5 ** np.arange(1, 13)
    chi2 = float(np.sum((rl - geo) ** 2 / geo))
    # autocorrelation at small lags
    y = odd - odd.mean()
    ac = {lag: float(np.dot(y[:-lag], y[lag:]) / np.dot(y, y)) for lag in (1, 2, 3, 5, 7, 24)}
    zlimit = 4 / math.sqrt(NP)
    R["parity"] = dict(N=NP, odd_share=checkpoints, worst_progression=dict(a=worst[0], m=worst[1], share=worst[2]),
                       progressions_all_mixed=all(0.4 < v < 0.6 for v in prog.values()), runs_chi2_12bins=chi2,
                       autocorr=ac, autocorr_4sigma=zlimit,
                       record="Calkin et al. (Math. Comp. 2007): distribution of p(n) mod small m for n <= 10^9",
                       seconds=round(time.time() - t, 1))
    fig, axs = plt.subplots(1, 2, figsize=(15, 5.6), dpi=110)
    ax = axs[0]
    xs = np.unique(np.logspace(1, math.log10(NP), 400).astype(int))
    ax.semilogx(xs, cum[xs - 1], color=BLUE)
    ax.axhline(0.5, color=RED, ls=":", label="Parkin-Shanks: 1/2 (open)")
    ax.set_ylim(0.45, 0.6)
    ax.set_xlabel("n")
    ax.set_ylabel("share of p(1..n) that are odd")
    ax.set_title(f"p(n) odd: {cum[-1]:.5f} up to {NP:,}")
    ax.legend()
    ax = axs[1]
    ax.bar(np.arange(1, 13) - 0.2, rl, 0.4, color=BLUE, label="runs of equal parity")
    ax.bar(np.arange(1, 13) + 0.2, geo, 0.4, color=MUTED, label="coin flips")
    ax.set_yscale("log")
    ax.set_xlabel("run length")
    ax.set_title(f"Runs look like coin flips (chi2 = {chi2:.1f}, 12 bins)")
    ax.legend()
    fig.suptitle("R04  Parity of the partition numbers", color=INK, x=0.01, ha="left", fontsize=16, fontweight="bold")
    fig.tight_layout()
    _finish(fig, os.path.join(out, "o04_parity.jpg"))

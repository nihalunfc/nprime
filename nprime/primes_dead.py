"""Study PD: the primes as a DEAD system (decentralised, evolving, adaptive, self-determining).

The sieve of Eratosthenes as a society of local agents: each prime p holds one fixed phase
(the class 0 mod p) and strikes its own multiples; no agent sees another. We follow the state
of a window near x through sieve depth z (after every p <= z has struck) and ask

  Part S  what global order the local rules make, and where in depth it appears
          (density vs Mertens/Buchstab, the e^{gamma-1} clock, Hardy-Littlewood pair order,
          gap-law entropy deficit, one-nat collective information against the shuffle null);
  Part R  how much of the sieve's history (which agent struck each composite) an observer
          who sees only k consecutive gaps can read back (retrodiction);
  Part M  which models make the order: fixed-phase agents (primes, Granville) vs coins
          (Cramer) vs random local agents (Hawkins' random sieve).

Pre-registration: docs/research/PRIMES_DEAD_PREREG.md (committed before this file was run).

    python -m nprime.primes_dead --out DIR [--quick]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np

from .sieve import simple_sieve

GAMMA = 0.5772156649015329
C2 = 0.6601618158468696  # twin prime constant
HS = (2, 4, 6, 12, 30, 210)
QMAX = 97


# ----------------------------------------------------------------------------- helpers
def entropy_counts(cnt):
    cnt = np.asarray(cnt, float)
    cnt = cnt[cnt > 0]
    P = cnt / cnt.sum()
    return float(-(P * np.log(P)).sum())


def block_entropy(sym, k, base):
    """Plug-in entropy (nats) of overlapping k-blocks of a symbol sequence over `base` symbols."""
    n = len(sym) - k + 1
    code = np.zeros(n, np.int64)
    for j in range(k):
        code = code * base + sym[j:j + n]
    return entropy_counts(np.bincount(code, minlength=base ** k))


def collective(sym, base, kmax=8, seed=0):
    """C_k = k H_1 - H_k (multi-information of k consecutive symbols), real minus shuffle null."""
    rng = np.random.default_rng(seed)
    sh = rng.permutation(sym)
    H1 = block_entropy(sym, 1, base)
    out = []
    for k in range(1, kmax + 1):
        cr = k * H1 - block_entropy(sym, k, base)
        cs = k * H1 - block_entropy(sh, k, base)
        out.append(dict(k=k, C_raw=cr, C_shuffle=cs, C=cr - cs))
    return out


def one_nat_k(rows):
    """First k with C_k >= 1 nat, else an extrapolation k + (1 - C_k)/rate from the last step."""
    for r in rows:
        if r["C"] >= 1.0:
            return dict(k_star=r["k"], measured=True, rate=None)
    a, b = rows[-2], rows[-1]
    rate = b["C"] - a["C"]
    ks = b["k"] + (1.0 - b["C"]) / rate if rate > 0 else float("inf")
    return dict(k_star=ks, measured=False, rate=rate)


def clock_ratio_hist(gaps):
    vals, cnt = np.unique(gaps, return_counts=True)
    P = cnt / cnt.sum()
    mu = float((vals * P).sum())
    S = vals / mu
    e = float((P * S * np.log(S)).sum())
    return mu, math.exp(-e), entropy_counts(cnt)


def geometric_even_entropy(mu):
    """Entropy (nats) of a geometric law on even gaps 2,4,6,... with mean mu."""
    if mu <= 2.0:
        return 0.0
    q = 1.0 - 2.0 / mu
    return float((-(1 - q) * math.log(1 - q) - q * math.log(q)) / (1 - q))


def buchstab(umax=40.0, du=1e-4):
    """omega(u) on a grid: omega = 1/u on [1,2], (u omega)' = omega(u-1) after (trapezoid)."""
    n = int(round((umax - 1.0) / du)) + 1
    u = 1.0 + du * np.arange(n)
    w = np.empty(n)
    m = int(round(1.0 / du))
    w[: m + 1] = 1.0 / u[: m + 1]
    uw = u[m] * w[m]
    for i in range(m + 1, n):
        uw += 0.5 * du * (w[i - m - 1] + w[i - m])
        w[i] = uw / u[i]
    return u, w


def buchstab_at(u, grid=None):
    gu, gw = grid if grid is not None else buchstab()
    if u >= gu[-1]:
        return math.exp(-GAMMA), 0.0
    w = float(np.interp(u, gu, gw))
    dw = float(np.interp(u, gu[1:], np.diff(gw) / np.diff(gu)))
    return w, dw


def singular_series(h, primes, zmax=None):
    """prod_{p<=zmax} (1 - nu_h(p)/p)/(1 - 1/p)^2, nu_h(p) = 1 if p | h else 2."""
    ps = primes if zmax is None else primes[primes <= zmax]
    ps = ps.astype(float)
    nu = np.where(h % ps.astype(np.int64) == 0, 1.0, 2.0)
    return float(np.exp(np.sum(np.log1p(-nu / ps) - 2.0 * np.log1p(-1.0 / ps))))


def full_singular_series(h):
    if h % 2:
        return 0.0
    s = 2 * C2
    m = h
    p = 3
    while m > 1 and p <= h:
        if m % p == 0:
            s *= (p - 1) / (p - 2)
            while m % p == 0:
                m //= p
        p += 2
    return s


# ----------------------------------------------------------------------------- Part S
def snapshots_for(zfinal):
    zs = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 47, 61, 79, 97]
    v = 100
    while v * 3 < zfinal:
        zs += [v * 1 + 0, v * 3]
        v *= 10
    zs = sorted(set(z for z in zs if z < zfinal)) + [zfinal]
    return zs


def part_S(x0, W, max_surv=20_000_000, log=print):
    zfinal = math.isqrt(x0 + W)
    base = simple_sieve(zfinal)
    arr = np.ones(W, bool)
    zs = snapshots_for(zfinal)
    grid = buchstab()
    lnx = math.log(x0 + W / 2)
    rows = []
    mertens_log = 0.0
    bi = 0
    t0 = time.time()
    for z in zs:
        while bi < len(base) and base[bi] <= z:
            p = int(base[bi])
            arr[(-x0) % p:: p] = False
            mertens_log += math.log1p(-1.0 / p)
            bi += 1
        zeff = int(base[bi - 1])
        if rows and rows[-1]["z"] == zeff:
            continue
        # sub-window holding at most max_surv survivors
        dens0 = math.exp(mertens_log)
        L = int(min(W, max_surv / dens0))
        sub = arr[:L]
        pos = np.flatnonzero(sub).astype(np.int64)
        gaps = np.diff(pos)
        rho = len(pos) / L
        mu, r, H = clock_ratio_hist(gaps)
        u = lnx / math.log(zeff)
        w, dw = buchstab_at(u, grid)
        pred_reg = math.exp(GAMMA) * (w + dw / math.log(zeff))
        pred_plain = math.exp(GAMMA) * w
        pairs = {}
        for h in HS:
            cnt = int(np.count_nonzero(sub[:-h] & sub[h:]))
            R = cnt / ((L - h) * rho * rho)
            Sz = singular_series(h, base, zeff)
            pairs[str(h)] = dict(R=R, S_z=Sz, S_full=full_singular_series(h), R_over_Sz=R / Sz)
        Hgeo = geometric_even_entropy(mu) if zeff >= 3 else 0.0
        g6 = ((gaps % 6) // 2).astype(np.int64) if zeff >= 3 else (gaps % 6).astype(np.int64)
        base6 = 3 if zeff >= 3 else 6
        t1, t2 = np.quantile(gaps, [1 / 3, 2 / 3])
        gt = np.digitize(gaps, [t1 + 0.5, t2 + 0.5]).astype(np.int64)
        c6 = collective(g6, base6)
        ct = collective(gt, 3)
        # exploratory (not registered): agent-state coding and the agent-shuffle null
        xs = {}
        if zeff >= 3:
            r3 = ((x0 + pos) % 3).astype(np.int64)
            d = (r3[1:] - r3[:-1]) % 3
            r3s = np.random.default_rng(5).permutation(r3)
            ds = (r3s[1:] - r3s[:-1]) % 3
            cd = collective(d, 3)
            cds = collective(ds, 3)
            xs["gap_mod3_real"] = [c["C"] for c in cd]
            xs["gap_mod3_agent_shuffled"] = [c["C"] for c in cds]
            xs["genuine"] = [a["C"] - b["C"] for a, b in zip(cd, cds)]
            xs["iid_agent_theory"] = [(0.5 * k - 1 + 2.0 ** -k) * math.log(2) for k in range(1, 9)]
            xs["residue_mod6"] = [c["C"] for c in collective((r3 == 1).astype(np.int64), 2)]
        if zeff >= 5:
            r30 = ((x0 + pos) % 30).astype(np.int64)
            lab = np.full(30, -1, np.int64)
            lab[[1, 7, 11, 13, 17, 19, 23, 29]] = np.arange(8)
            xs["residue_mod30"] = [c["C"] for c in collective(lab[r30], 8, kmax=4)]
        row = dict(z=zeff, explore=xs, u=u, L=L, n_surv=len(pos), rho=rho, mertens=dens0,
                   density_ratio=rho / dens0, pred_registered=pred_reg, pred_plain=pred_plain,
                   omega=w, mean_gap=mu, clock_r=r, H_gaps=H, H_geo=Hgeo, deficit=Hgeo - H,
                   pairs=pairs, C_mod6=c6, C_tercile=ct, kstar_mod6=one_nat_k(c6),
                   kstar_tercile=one_nat_k(ct))
        rows.append(row)
        log(f"  S z={zeff:>8} u={u:6.2f} n={len(pos):>9} ratio={rho/dens0:.4f} "
            f"(pred {pred_plain:.4f}) r={r:.4f} def={Hgeo-H:.4f} C8(mod6)={c6[-1]['C']:.3f} "
            f"C8(ter)={ct[-1]['C']:.3f}  [{time.time()-t0:.0f}s]")
    xs = rows[-1]["explore"]
    log("  X final: gap mod3 real " + " ".join(f"{v:.3f}" for v in xs["gap_mod3_real"]))
    log("  X final: agent-shuffled " + " ".join(f"{v:.3f}" for v in xs["gap_mod3_agent_shuffled"]))
    log("  X final: iid theory     " + " ".join(f"{v:.3f}" for v in xs["iid_agent_theory"]))
    log("  X final: residue mod6   " + " ".join(f"{v:.4f}" for v in xs["residue_mod6"]))
    log("  X final: residue mod30  " + " ".join(f"{v:.4f}" for v in xs["residue_mod30"]))
    primes = x0 + np.flatnonzero(arr).astype(np.int64)
    return rows, primes


def part_S_theory(primes_small):
    """S3b: S_z(h)/S(h) across z (pure theory, products to 10^7)."""
    out = {}
    for h in HS:
        full = singular_series(h, primes_small)
        out[str(h)] = {str(z): singular_series(h, primes_small, z) / full
                       for z in (2, 3, 5, 7, 13, 31, 100, 1000, 10 ** 4, 10 ** 5, 10 ** 6)}
    return out


# ----------------------------------------------------------------------------- Part R
QS = [int(q) for q in simple_sieve(QMAX)]


def _offsets(primes, n, K, rng, shuffle=False):
    gaps = np.diff(primes)
    starts = rng.integers(0, len(gaps) - K - 1, n)
    G = gaps[starts[:, None] + np.arange(K)[None, :]]
    if shuffle:
        G = np.random.default_rng(rng.integers(1 << 31)).permutation(gaps)[starts[:, None] + np.arange(K)[None, :]]
    S = np.concatenate([np.zeros((n, 1), np.int64), np.cumsum(G, axis=1)], axis=1)
    return S, primes[starts]


def consistent_sets(S, q):
    """Boolean (n, q): residues r of p0 mod q not ruled out by the prime offsets S (n, k+1)."""
    n = S.shape[0]
    M = np.ones((n, q), bool)
    M[np.arange(n)[:, None], (-S) % q] = False
    return M


def pin_times(S, q):
    """Window length (gaps) at which the phase mod q is pinned; K+1 if never within S."""
    R = (-S) % q
    n, K1 = R.shape
    t = np.zeros(n, np.int64)
    never = np.zeros(n, bool)
    present = 0
    for c in range(q):
        hit = R == c
        anyh = hit.any(1)
        first = np.where(anyh, hit.argmax(1), -1)
        present += anyh
        t = np.maximum(t, first)
    pinned = present == q - 1
    return np.where(pinned, t, K1)


def coupon_pin_times(q, n, K, rng):
    """Null: offsets' classes iid uniform over the q-1 classes other than the true one."""
    R = rng.integers(0, q - 1, size=(n, K + 1))
    R[:, 0] = 0  # the first offset (p0 itself) always removes class -0 = 0
    t = np.zeros(n, np.int64)
    present = 0
    for c in range(q - 1):
        hit = R == c
        anyh = hit.any(1)
        present += anyh
        t = np.maximum(t, np.where(anyh, hit.argmax(1), -1))
    return np.where(present == q - 1, t, K + 1)


def lpf_recovery(S, p0, qs=QS, check=True):
    """Share of composites in each window whose least prime factor is implied by the offsets."""
    n = S.shape[0]
    det_tot = comp_tot = 0
    wrong = 0
    sets = {q: consistent_sets(S, q) for q in qs}
    for i in range(n):
        span = int(S[i, -1])
        t = np.arange(1, span)
        isp = np.zeros(span + 1, bool)
        isp[S[i]] = True
        t = t[~isp[1:span]]
        open_ = np.ones(len(t), bool)
        lpf = np.zeros(len(t), np.int64)
        for q in qs:
            C = sets[q][i]
            m = int(C.sum())
            divpos = C[(-t) % q]
            cert_div = divpos & (m == 1) & open_
            lpf[cert_div] = q
            open_ &= ~divpos  # stays open only if q certainly does not divide
        det = lpf > 0
        det_tot += int(det.sum())
        comp_tot += len(t)
        if check and det.any():
            nn = int(p0[i]) + t[det]
            wrong += int(np.count_nonzero(nn % lpf[det] != 0))
    return det_tot / comp_tot, wrong


def part_R(primes, x, quick=False, log=print, seed=11):
    rng = np.random.default_rng(seed)
    n = 2000 if quick else 4000
    K = 1024 if quick else 2048
    S, p0 = _offsets(primes, n, K, rng)
    # R1 legality, real and shuffled
    legal = {}
    for k in (4, 8, 16, 32):
        Ss, _ = _offsets(primes, n, k, rng, shuffle=True)
        Sr = S[:, : k + 1]
        ill_s = np.zeros(n, bool)
        ill_r = np.zeros(n, bool)
        for q in QS:
            ill_s |= consistent_sets(Ss, q).sum(1) == 0
            ill_r |= consistent_sets(Sr, q).sum(1) == 0
        legal[str(k)] = dict(real_illegal=float(ill_r.mean()), shuffled_illegal=float(ill_s.mean()))
    log(f"  R1 legality {legal}")
    # R2 pin times vs coupon collector
    pin = {}
    for q in QS[1:]:
        pt = pin_times(S, q)
        ct = coupon_pin_times(q, 5000, min(K, 1024), rng)
        med = float(np.median(pt))
        cmed = float(np.median(ct))
        pin[str(q)] = dict(median=med, coupon_median=cmed, ratio=med / cmed,
                           frac_unpinned=float((pt > K).mean()), times=pt)
    log("  R2 " + " ".join(f"{q}:{pin[str(q)]['ratio']:.2f}" for q in QS[1:]))
    # R3 horizon
    ks = [8, 16, 32, 64, 128, 256, 512] + ([1024] if not quick else [])
    hor = []
    for k in ks:
        qstar = 2
        for q in QS[1:]:
            if (pin[str(q)]["times"] <= k).mean() >= 0.5:
                qstar = q
            else:
                break
        hor.append(dict(k=k, q_star=qstar, k_over_lnk=k / math.log(k), ratio=qstar / (k / math.log(k))))
    log("  R3 " + " ".join(f"k={h['k']}:q*={h['q_star']}" for h in hor))
    # R4 history recovery
    hist = []
    lnx = math.log(x)
    for h in hor:
        k = h["k"]
        m = 300 if k >= 256 else 1000
        if quick:
            m //= 3
        frac, wrong = lpf_recovery(S[:m, : k + 1], p0[:m])
        qs = h["q_star"]
        theory = (1 - math.exp(-GAMMA) / math.log(qs) - 1 / lnx) / (1 - 1 / lnx) if qs > 2 else float("nan")
        hist.append(dict(k=k, F=frac, wrong=wrong, q_star=qs, theory=theory))
        log(f"  R4 k={k}: F={frac:.3f} theory={theory:.3f} wrong={wrong}")
    pins = {q: {kk: v for kk, v in d.items() if kk != "times"} for q, d in pin.items()}
    curves = {q: [float((d["times"] <= k).mean()) for k in ks] for q, d in pin.items()}
    return dict(n_windows=n, K=K, legality=legal, pin=pins, pinned_curves=dict(ks=ks, frac=curves),
                horizon=hor, history=hist)


# ----------------------------------------------------------------------------- Part M
def part_M(N, seeds=(1, 2, 3), log=print):
    from .optclock import cramer, granville, hawkins
    allp = simple_sieve(N)
    models = {"primes": lambda s: allp, "granville13": lambda s: granville(N, s, 13),
              "cramer": lambda s: cramer(N, s), "cramer_parity": lambda s: cramer(N, s, parity=True),
              "hawkins": lambda s: hawkins(N, s)}
    out = {}
    for name, f in models.items():
        res = []
        for s in (seeds if name != "primes" else seeds[:1]):
            seq = np.asarray(f(s), np.int64)
            seq = seq[seq > N // 2]
            gaps = np.diff(seq)
            sym = (gaps % 6).astype(np.int64)
            rng = np.random.default_rng(s)
            I = 2 * block_entropy(sym, 1, 6) - block_entropy(sym, 2, 6)
            nulls = [2 * block_entropy(p, 1, 6) - block_entropy(p, 2, 6)
                     for p in (rng.permutation(sym) for _ in range(20))]
            mu, r, H = clock_ratio_hist(gaps)
            S, _ = _offsets(seq, 4000, 16, rng)
            ill = np.zeros(len(S), bool)
            for q in (2, 3, 5, 7, 11, 13):
                ill |= consistent_sets(S, q).sum(1) == 0
            res.append(dict(seed=s, n=len(seq), I_mod6=I, null_mean=float(np.mean(nulls)),
                            null_sd=float(np.std(nulls)), I_excess=I - float(np.mean(nulls)),
                            z=(I - float(np.mean(nulls))) / max(float(np.std(nulls)), 1e-12),
                            clock_r=r, illegal_k16=float(ill.mean())))
        out[name] = res
        log(f"  M {name}: I={np.mean([r['I_excess'] for r in res]):.5f} "
            f"z={np.mean([r['z'] for r in res]):.1f} illegal={np.mean([r['illegal_k16'] for r in res]):.3f} "
            f"r={np.mean([r['clock_r'] for r in res]):.4f}")
    return out


# ----------------------------------------------------------------------------- scoring
def score(S_rows, Sth, R, M, x0):
    pr = {}
    e_g = math.exp(GAMMA)
    # S1
    dev_reg = max(abs(r["density_ratio"] / r["pred_registered"] - 1) for r in S_rows)
    dev_plain = max(abs(r["density_ratio"] / r["pred_plain"] - 1) for r in S_rows)
    first = next((r for r in S_rows if abs(r["density_ratio"] - 1) > 0.01), None)
    last = S_rows[-1]
    pr["S1"] = dict(
        passed=bool(dev_reg < 0.01 and first is not None and 2 <= first["u"] <= 4
                    and abs(last["density_ratio"] / (e_g / 2) - 1) < 0.01),
        max_dev_registered_formula=dev_reg, max_dev_plain_e_gamma_omega=dev_plain,
        first_u_over_1pct=None if first is None else first["u"], final_ratio=last["density_ratio"],
        e_gamma_over_2=e_g / 2)
    # S2
    rs = [r["clock_r"] for r in S_rows]
    mono = all(rs[i + 1] <= rs[i] + 0.002 for i in range(len(rs) - 1))
    pr["S2"] = dict(passed=bool(abs(rs[0] - 1) < 1e-9 and mono and min(rs) >= math.exp(GAMMA - 1)
                                and 0.69 <= rs[-1] <= 0.73),
                    r_first=rs[0], r_final=rs[-1], monotone=mono, r_min=min(rs))
    # S3
    devs_z = [abs(r["pairs"][h]["R_over_Sz"] - 1) for r in S_rows if r["z"] <= 10 ** 4 for h in r["pairs"]]
    devs_p = [abs(last["pairs"][h]["R"] / last["pairs"][h]["S_full"] - 1) for h in last["pairs"]]
    s3b = all(v > 0.99 for h in Sth for z, v in Sth[h].items() if int(z) >= 100)
    pr["S3"] = dict(passed=bool(max(devs_z) < 0.02 and max(devs_p) < 0.03),
                    max_dev_truncated=max(devs_z), max_dev_primes_vs_HL=max(devs_p))
    pr["S3b"] = dict(passed=bool(s3b), min_ratio_z_ge_100=min(v for h in Sth for z, v in Sth[h].items() if int(z) >= 100))
    # S4
    defs = [r["deficit"] for r in S_rows]
    imax = int(np.argmax(defs))
    pr["S4"] = dict(passed=bool(S_rows[imax]["z"] <= 13 and 0.050 <= defs[-1] <= 0.065),
                    z_at_max=S_rows[imax]["z"], max_deficit=defs[imax], final_deficit=defs[-1])
    # S5
    k6 = [r["kstar_mod6"]["k_star"] for r in S_rows]
    z5 = next(r for r in S_rows if r["z"] == 5)
    a = z5["kstar_mod6"]["k_star"] <= 3 and all(k6[i + 1] >= k6[i] - 1e-9 for i in range(len(k6) - 1))
    b = last["C_mod6"][-1]["C"] < 1 and last["C_tercile"][-1]["C"] < 1
    c8 = [r["C_mod6"][-1]["C"] for r in S_rows if r["z"] >= 7]
    c = all(c8[i + 1] <= c8[i] + 1e-3 for i in range(len(c8) - 1))
    d = last["kstar_mod6"]["k_star"] > 50
    pr["S5a"] = dict(passed=bool(a), kstar_mod6=[(r["z"], r["kstar_mod6"]["k_star"]) for r in S_rows])
    pr["S5b"] = dict(passed=bool(b), C8_mod6=last["C_mod6"][-1]["C"], C8_tercile=last["C_tercile"][-1]["C"])
    pr["S5c"] = dict(passed=bool(c), C8_mod6_from_z7=c8)
    pr["S5d"] = dict(passed=bool(d), kstar_primes=last["kstar_mod6"]["k_star"], rate=last["kstar_mod6"]["rate"])
    # R
    lg = R["legality"]
    pr["R1"] = dict(passed=bool(all(v["real_illegal"] == 0 for v in lg.values()) and lg["16"]["shuffled_illegal"] >= 0.99),
                    shuffled_illegal_k16=lg["16"]["shuffled_illegal"])
    rat = [v["ratio"] for q, v in R["pin"].items() if int(q) >= 5]
    pr["R2"] = dict(passed=bool(all(0.8 <= x <= 1.2 for x in rat)), min_ratio=min(rat), max_ratio=max(rat))
    hr = [h["ratio"] for h in R["horizon"] if 32 <= h["k"] <= 512]
    pr["R3"] = dict(passed=bool(all(1 / 1.5 <= x <= 1.5 for x in hr)), ratios=hr)
    F = {h["k"]: h for h in R["history"]}
    Fs = [h["F"] for h in R["history"]]
    pr["R4"] = dict(passed=bool(all(Fs[i + 1] >= Fs[i] for i in range(len(Fs) - 1)) and 0.80 <= F[512]["F"] <= 0.91
                                and all(abs(h["F"] - h["theory"]) <= 0.05 for h in R["history"] if h["q_star"] > 2)),
                    F512=F[512]["F"], max_theory_gap=max(abs(h["F"] - h["theory"]) for h in R["history"] if h["q_star"] > 2))
    # M
    mean = lambda name, key: float(np.mean([r[key] for r in M[name]]))
    m1 = (mean("primes", "illegal_k16") == 0 and mean("granville13", "illegal_k16") == 0
          and all(mean(n, "illegal_k16") >= 0.99 for n in ("cramer", "cramer_parity", "hawkins")))
    pr["M1"] = dict(passed=bool(m1), illegal={n: mean(n, "illegal_k16") for n in M})
    ip, ig = mean("primes", "I_excess"), mean("granville13", "I_excess")
    m2 = (0.5 <= ig / ip <= 2.0) and all(abs(mean(n, "z")) < 3 for n in ("cramer", "cramer_parity", "hawkins"))
    pr["M2"] = dict(passed=bool(m2), I_primes=ip, I_granville=ig,
                    z={n: mean(n, "z") for n in M})
    pr["_summary"] = dict(passed=sum(v["passed"] for k, v in pr.items() if not k.startswith("_")),
                          total=sum(1 for k in pr if not k.startswith("_")))
    return pr


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, float) and (math.isinf(o) or math.isnan(o)):
        return None
    return o


def run(out="primes_dead", quick=False, log=print):
    os.makedirs(out, exist_ok=True)
    x0, W = (10 ** 9, 10 ** 7) if quick else (10 ** 12, 2 * 10 ** 8)
    t0 = time.time()
    log(f"Part S: sieve depth, window [{x0}, {x0 + W})")
    S_rows, primes = part_S(x0, W, max_surv=3_000_000 if quick else 20_000_000, log=log)
    Sth = part_S_theory(simple_sieve(10 ** 7))
    log("Part R: retrodiction")
    R = part_R(primes, x0, quick=quick, log=log)
    log("Part M: models")
    M = part_M(10 ** 6 if quick else 10 ** 7, log=log)
    pr = score(S_rows, Sth, R, M, x0)
    res = dict(study="PD", x0=x0, W=W, quick=quick, seconds=time.time() - t0,
               S=S_rows, S_theory=Sth, R=R, M=M, predictions=pr)
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(_clean(res), f, indent=1)
    log(f"predictions passed {pr['_summary']['passed']}/{pr['_summary']['total']}")
    for k, v in pr.items():
        if not k.startswith("_"):
            log(f"  {k}: {'PASS' if v['passed'] else 'MISS'}  " + json.dumps(_clean({a: b for a, b in v.items() if a != 'passed'}))[:200])
    log(f"done in {time.time()-t0:.0f}s")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="primes_dead")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    run(a.out, quick=a.quick)


if __name__ == "__main__":
    main()

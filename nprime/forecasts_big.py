"""Study F1: the project's open forecasts, tested at heights not reached before.

Three registered forecasts are checked here (registration: docs/research/FORECASTS_BIG_PREREG.md):

  * F1a  prime clock N_T/pi(N) at N = 10^14 (registered 8 Dec 2026 in PRIMECLOCK_1E13_PREREG.md, part 2),
         computed exactly by ``primeclock_big`` (C wheel sieve, chunks of 10^11);
  * F1b  gap-entropy deficit (study T1c) in windows [10^k, 10^k + 10^9), k = 35 .. 100, against the
         parameter-free three-point model, and the deficit in Kerr's normalisation against kappa;
  * F1c  maximal-gap models of study M1 (HL3x, EVT, HL2; frozen) on block maxima of 10^8-blocks in fresh
         windows [H, H + 5 x 10^9) for H = 10^20 .. 10^25, all above the exhaustive search limit.

Windows above 2^64 use a small-prime sieve to 2^20 and the strong BPSW test (gmpy2), as in T1c:
no BPSW pseudoprime is known, and none exists below 2^64.

    python -m nprime.forecasts_big predict --out DIR       # model numbers for the registration
    python -m nprime.forecasts_big windows --out DIR       # counting (resumable, one file per window)
    python -m nprime.forecasts_big analyse --out DIR --clock WORK --tab TAB --json docs/results/F1_forecasts_big.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np

LN2 = math.log(2)
D_NATS = 0.069600211921971544411784792564
KAPPA = D_NATS + LN2
D_KS = (35, 40, 50, 62, 75, 100)          # F1b windows, W = 10^9
MG_HS = (10 ** 20, 10 ** 21, 10 ** 22, 10 ** 23, 10 ** 24, 10 ** 25)   # F1c windows, W = 10^10
BLOCK = 10 ** 8
MG_W = 5 * 10 ** 9                        # Amendment 1: 5 x 10^9 per height (50 blocks), was 10^10
MG_PART = 10 ** 9


# ------------------------------------------------------------------ counting
def _small_primes(B):
    s = np.ones(B + 1, bool); s[:2] = False
    for i in range(2, int(B ** 0.5) + 1):
        if s[i]:
            s[i * i::i] = False
    return np.nonzero(s)[0]


def window_scan(H: int, W: int, blk: int = BLOCK, B: int = 1 << 20, chunk: int = 1 << 26, pad: int = 10 ** 6, log=None) -> dict:
    """Every prime gap starting in [H, H+W): histogram, and per block of length blk the number of primes,
    the largest gap starting there and its start. The gap after the last prime of the window is included
    (the scan runs past H+W until the next prime). Sieve to B, then strong BPSW on survivors."""
    import gmpy2
    H, W = int(H), int(W)
    assert H % 2 == 0 and W % blk == 0
    nblk = W // blk
    odd = [int(p) for p in _small_primes(B) if p > 2]
    test = gmpy2.is_strong_bpsw_prp
    hist = np.zeros(8192, np.int64)
    cnt = np.zeros(nblk, np.int64); gmx = np.zeros(nblk, np.int64); st = np.zeros(nblk, object)
    prev = None; first = None; count = 0
    pos = 0
    t0 = time.time()
    end = H + W
    done = False
    while not done:
        n = chunk if pos < W else min(chunk, pad)
        base = H + pos + 1                      # odd; index i <-> base + 2 i
        n2 = n // 2
        alive = np.ones(n2, bool)
        for p in odd:
            i0 = ((-base) * pow(2, -1, p)) % p
            alive[i0::p] = False
        idx = np.nonzero(alive)[0]
        bz = gmpy2.mpz(base)
        for i in idx.tolist():
            q = bz + 2 * i
            if not test(q):
                continue
            q = int(q)
            if prev is not None:
                g = q - prev
                b = (prev - H) // blk
                hist[min(g, hist.size - 1)] += 1
                if g > gmx[b]:
                    gmx[b] = g; st[b] = prev
            if q >= end:
                done = True
                break
            if first is None:
                first = q
            cnt[(q - H) // blk] += 1
            count += 1
            prev = q
        pos += n
        if log and pos <= W:
            log(f"    {H:.0e}: {pos / W:5.1%}  primes {count:,}  {time.time() - t0:.0f} s")
        if not done and pos > W + chunk + 50 * pad:
            raise RuntimeError("no prime found after the window")
    return dict(H=H, W=W, blk=blk, count=cnt, gmax=gmx, start=np.array([str(s) for s in st]), hist=hist,
                primes=count, first=str(first), last=str(prev), seconds=round(time.time() - t0, 1),
                method="sieve 2^20 + strong BPSW (gmpy2)")


def _save_window(r, f):
    """npz with big integers (H, W, blk) stored as decimal strings."""
    np.savez(f, **{k: (np.array(str(v)) if isinstance(v, int) else np.asarray(v)) for k, v in r.items()})


def _one(args):
    H, W, out = args
    f = os.path.join(out, f"w_{H}_{W}.npz")
    if os.path.exists(f):
        return f
    r = window_scan(H, W)
    _save_window(r, f + ".tmp.npz")
    os.replace(f + ".tmp.npz", f)
    return f


def windows(out: str, procs: int = 4, which: str = "all", log=print):
    from multiprocessing import Pool
    os.makedirs(out, exist_ok=True)
    jobs = []
    if which in ("all", "d"):
        jobs += [(10 ** k, 10 ** 9, out) for k in D_KS]
    if which in ("all", "mg"):
        # each max-gap window in parts of 10^9 (one file each, resumable); the gap after a part's last
        # prime is counted in that part, so the parts join exactly
        jobs += [(H + j * MG_PART, MG_PART, out) for H in MG_HS for j in range(MG_W // MG_PART)]
    t0 = time.time()
    with Pool(procs) as pool:
        for f in pool.imap_unordered(_one, jobs):
            log(f"  {os.path.basename(f)}  ({time.time() - t0:.0f} s)")


def load_window(f):
    z = np.load(f, allow_pickle=True)          # own files; older ones hold H as an object scalar
    w = {k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files}
    for k in ("H", "W", "blk", "primes"):
        w[k] = int(w[k])
    return w


# ------------------------------------------------------------------ F1b: gap-entropy models
def deficit_and_se(hist):
    """Deficit (nats) of the even-gap law against the geometric law with the same mean, and its delta-method s.e."""
    from .gapentropy import deficit
    h = np.asarray(hist, float); g = np.arange(h.size, dtype=float)
    m = (h > 0) & (g % 2 == 0) & (g > 0)
    n = h[m].sum(); P = h[m] / n; gg = g[m]
    d = deficit(P, gg)
    mu = float((gg * P).sum()); r = 1 - 2 / mu
    logQ = math.log(1 - r) + (gg / 2 - 1) * math.log(r)
    inf = np.log(P) - logQ
    se = math.sqrt(float((P * (inf - (P * inf).sum()) ** 2).sum()) / n)
    return d, se, mu, int(n)


def hgeo(m):
    return m * math.log(m) - (m - 1) * math.log(m - 1)


def d_predictions(gmax=6000, W=10 ** 9, ks=D_KS, log=print):
    from . import gapentropy as ge
    G, A, s2 = ge.three_point_A(gmax)
    plist = ge._sieve(10 ** 7)
    rows = []
    for k in ks:
        x = 10 ** k
        d, mu = ge.model_refined(x, W, G, A, s2)
        P = np.zeros(G.size)
        for j in range(16):
            L = math.log(x + (j + 0.5) * W / 16)
            P += s2 * np.exp(-A / L) / L ** 2
        P /= P.sum(); Gf = G.astype(float); r = 1 - 2 / mu
        logQ = math.log(1 - r) + (Gf / 2 - 1) * math.log(r)
        m = P > 1e-300; inf = np.log(P[m]) - logQ[m]
        se = math.sqrt(float((P[m] * (inf - (P[m] * inf).sum()) ** 2).sum()) / (W / mu))
        f1 = ge.model_first(mu, plist, mean=mu)
        kerr = d + hgeo(mu) - hgeo(mu / 2)
        rows.append(dict(k=k, mean_gap_model=mu, three_point_bits=d / LN2, first_order_bits=f1 / LN2,
                         expected_se_bits=se / LN2, kerr_three_point_nats=kerr, kerr_minus_kappa_nats=kerr - KAPPA))
        log(f"  1e{k}: three-point {d / LN2:.5f} bits  first-order {f1 / LN2:.5f}  se {se / LN2:.5f}  Kerr {kerr:.5f}")
    return rows


# ------------------------------------------------------------------ F1c: max-gap models (frozen M1)
def mg_grids(tab_file, m1="docs/results/M1_maxgaps.json"):
    from . import maxgaps as M
    tab = dict(np.load(tab_file))
    R = json.load(open(m1))
    gr = M.make_grids(tab)
    Ls = gr["C"].Ls
    t3x = M.hl3_tables(tab, R["k3_fit"])
    gr["HL3x"] = M.Grid(M.tails(M.gap_law3(Ls, t3x)), Ls, tab["g"])
    gr["EVT"] = M.evt_grid(R["evt_fit"], tab["g"].astype(float))
    return {k: gr[k] for k in ("C", "HL2", "HL3x", "EVT")}


def block_quantiles(gr, L, n, qs=(0.05, 0.5, 0.95)):
    """Quantiles of the largest gap among n gaps at height e^L: P(M < G) = exp(-n T(G; L))."""
    G = gr.G
    T = np.array([np.interp(L, gr.Ls, gr.T[:, j]) for j in range(G.size)])
    cdf = np.exp(-n * np.concatenate([T[1:], [0.0]]))      # P(M <= G) = P(M < G + 2)
    return {f"q{int(q * 100)}": int(G[min(np.searchsorted(cdf, q), G.size - 1)]) for q in qs}


def mg_predictions(gr, hs=MG_HS, W=10 ** 10, blk=BLOCK):
    """Registered with W = 10^10 (window-max column); Amendment 1 uses W = 5 x 10^9 (block columns unchanged)."""
    rows = []
    for H in hs:
        L = math.log(H + W / 2)
        n = blk / L
        row = dict(H=f"{H:.0e}", L=L, primes_per_block=n)
        for name, g in gr.items():
            row[name] = block_quantiles(g, L, n)
            # largest of the window's 100 block maxima
            row[name]["window_max_median"] = block_quantiles(g, L, n * W / blk, qs=(0.5,))["q50"]
        rows.append(row)
    return rows


def block_pit(gr, wins, seed=1):
    """Randomised PIT of each block maximum (as M1 H3b), pooled KS and per-window mean PIT."""
    from scipy.stats import kstest
    res = {}
    for m, g in gr.items():
        rng = np.random.default_rng(seed)
        us, per = [], []
        for w in wins:
            uw = []
            for b in range(w["gmax"].size):
                L = math.log(w["H"] + (b + 0.5) * w["blk"])
                n = int(w["count"][b]); G = int(w["gmax"][b])
                lo = math.exp(-n * g.T_at(G, L)); hi = math.exp(-n * g.T_at(G + 2, L))
                uw.append(lo + rng.random() * (hi - lo))
            uw = np.array(uw); us.extend(uw.tolist())
            per.append(dict(H=f"{w['H']:.0e}".replace("e+", "e"), mean_u=float(uw.mean()),
                            z=float((uw.mean() - 0.5) / math.sqrt(1 / 12 / uw.size))))
        us = np.array(us)
        ks = kstest(us, "uniform")
        res[m] = dict(mean_u=float(us.mean()), z=float((us.mean() - 0.5) / math.sqrt(1 / 12 / us.size)), ks_D=float(ks.statistic),
                      ks_p=float(ks.pvalue), passes=bool(ks.pvalue > 0.01), windows=per)
    return res


def analyse(out: str, clock_work: str | None, tab: str, pred="docs/results/F1_predictions.json", log=print) -> dict:
    import glob
    P = json.load(open(pred))
    R = dict(study="F1 open forecasts at larger heights", author="Nihal Vellaramkallingal Sulaiman",
             generated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), predictions_made_utc=P["made_utc"])
    # ---- F1a
    if clock_work:
        from .primeclock_big import combine
        rows = combine(clock_work, 1e11, 1e12, log=lambda *a: None)
        keep = [r for r in rows if r["N"] % 10 ** 12 == 0]
        top = keep[-1]
        pc = P["prime_clock"]
        fa = dict(N=top["N"], pi=top["pi"], NT_over_pi=top["NT_over_pi"], maxgap=top["maxgap"], last=top["last"])
        for key in ("A_frozen_P9", "B_HL3_offset"):
            f = pc[key]
            fa[key] = dict(forecast=f["mean"], half_range=f["half_range"], diff=top["NT_over_pi"] - f["mean"],
                           hit=bool(abs(top["NT_over_pi"] - f["mean"]) <= f["half_range"]))
        r13 = [r for r in keep if r["N"] == 10 ** 13]
        fa["check_1e13"] = dict(pi=r13[0]["pi"], NT_over_pi=r13[0]["NT_over_pi"]) if r13 else None
        fa["rows"] = [{k: r[k] for k in ("N", "pi", "NT_over_pi", "ln_ratio", "ESlnS", "mean_gap", "maxgap", "last")} for r in keep]
        fa["hist_top"] = top["hist"]
        R["prime_clock"] = fa
        log(f"F1a: N={top['N']:.0e} pi={top['pi']:,} N_T/pi={top['NT_over_pi']:.6f}")
    # ---- windows
    wins = {}
    for f in sorted(glob.glob(os.path.join(out, "w_*.npz"))):
        w = load_window(f)
        wins[(int(w["H"]), int(w["W"]))] = w
    # ---- F1b
    pd = {r["k"]: r for r in P["gap_entropy"]}
    rows = []
    for k in D_KS:
        w = wins.get((10 ** k, 10 ** 9))
        if w is None:
            continue
        d, se, mu, n = deficit_and_se(w["hist"])
        p = pd[k]
        kerr = d + hgeo(mu) - hgeo(mu / 2)
        rows.append(dict(k=k, primes=int(w["primes"]), gaps=n, mean_gap=mu, deficit_bits=d / LN2, se_bits=se / LN2,
                         three_point_bits=p["three_point_bits"], first_order_bits=p["first_order_bits"],
                         z_three_point=(d / LN2 - p["three_point_bits"]) / (se / LN2),
                         z_first_order=(d / LN2 - p["first_order_bits"]) / (se / LN2),
                         kerr_nats=kerr, kerr_minus_kappa=kerr - KAPPA, below_kappa=bool(kerr < KAPPA),
                         first_prime=w["first"], last_prime=w["last"], seconds=float(w["seconds"]),
                         hist={int(g): int(c) for g, c in enumerate(w["hist"]) if c}))
        log(f"F1b 1e{k}: {d / LN2:.5f} +- {se / LN2:.5f} bits, model {p['three_point_bits']:.5f}, z {rows[-1]['z_three_point']:+.2f}")
    if rows:
        chi3 = sum(r["z_three_point"] ** 2 for r in rows); chi1 = sum(r["z_first_order"] ** 2 for r in rows)
        dd = [r["deficit_bits"] for r in rows]
        R["gap_entropy"] = dict(windows=rows, chi2_three_point=chi3, chi2_first_order=chi1, n=len(rows),
                                D1_pass=bool(all(abs(r["z_three_point"]) < 3 for r in rows) and chi3 < 16.81),
                                D2_pass=bool(all(b > a for a, b in zip(dd, dd[1:])) and max(dd) < D_NATS / LN2),
                                D3_pass=bool(all(r["below_kappa"] for r in rows)))
    # ---- F1c
    mw = []
    for H in MG_HS:
        parts = [wins.get((H + j * MG_PART, MG_PART)) for j in range(MG_W // MG_PART)]
        if all(p is not None for p in parts):
            mw.append(dict(H=H, W=MG_W, blk=BLOCK, count=np.concatenate([p["count"] for p in parts]),
                           gmax=np.concatenate([p["gmax"] for p in parts]), start=np.concatenate([p["start"] for p in parts]),
                           hist=sum(p["hist"] for p in parts), primes=sum(p["primes"] for p in parts),
                           seconds=sum(float(p["seconds"]) for p in parts)))
    if mw:
        gr = mg_grids(tab)
        pit = block_pit(gr, mw)
        per = []
        from . import gapentropy as ge
        for w in mw:
            d, se, mu, n = deficit_and_se(w["hist"])
            per.append(dict(H=f"{w['H']:.0e}".replace("e+", "e"), primes=int(w["primes"]), median_block_max=float(np.median(w["gmax"])),
                            mean_block_max=float(np.mean(w["gmax"])), window_max=int(w["gmax"].max()),
                            window_max_start=str(w["start"][int(np.argmax(w["gmax"]))]), deficit_bits=d / LN2, se_bits=se / LN2,
                            gmax=[int(x) for x in w["gmax"]], count=[int(x) for x in w["count"]], seconds=float(w["seconds"])))
        R["maxgaps"] = dict(windows=per, pit={m: {k: v for k, v in r.items()} for m, r in pit.items()},
                            predictions=P["maxgaps"])
        for m, r in pit.items():
            log(f"F1c {m}: mean PIT {r['mean_u']:.3f} (z {r['z']:+.2f})  KS p {r['ks_p']:.3g}  {'pass' if r['passes'] else 'FAIL'}")
    return R


def figures(R: dict, out: str, q1e="docs/results/Q1e_primeclock_check.json", t1c="docs/results/T1c_gap_entropy.json"):
    """Three figures (PNG + PDF) for the write-up and the site page."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, BLUE, ORANGE, GREEN, RED, GREY = "#222222", "#338ced", "#e76624", "#00a888", "#eb6263", "#8a8a8a"
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
    os.makedirs(out, exist_ok=True)

    def save(fig, name):
        fig.savefig(os.path.join(out, name + ".png"), dpi=200, bbox_inches="tight")
        fig.savefig(os.path.join(out, name + ".pdf"), bbox_inches="tight")
        plt.close(fig)

    # 1: prime clock
    if "prime_clock" in R:
        fa = R["prime_clock"]
        old = json.load(open(q1e))["rows"]
        x0 = [r["N"] for r in old if r["N"] >= 10 ** 8]; y0 = [r["NT_over_pi"] for r in old if r["N"] >= 10 ** 8]
        x1 = [r["N"] for r in fa["rows"] if r["N"] > 10 ** 13]; y1 = [r["NT_over_pi"] for r in fa["rows"] if r["N"] > 10 ** 13]
        fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw=dict(wspace=0.45))
        ax = axs[0]
        ax.semilogx(x0, y0, "-", color=INK, lw=1.3, label="exact, earlier runs (to $10^{13}$)")
        ax.semilogx(x1, y1, "-", color=BLUE, lw=1.8, label="exact, this run ($10^{13}$ to $10^{14}$)")
        ax.axhline(math.exp(0.5772156649015329 - 1), color=ORANGE, ls=":", lw=1)
        ax.text(1.5e8, 0.6575, r"limit $e^{\gamma-1}=0.6552$", color=ORANGE, fontsize=8)
        ax.set_xlabel("N"); ax.set_ylabel(r"$N_T/\pi(N)$"); ax.legend(fontsize=7.5, loc="center right")
        ax.set_title("The prime clock, whole history", fontsize=9)
        ax = axs[1]
        A, B = fa["A_frozen_P9"], fa["B_HL3_offset"]
        ax.errorbar([0], [A["forecast"]], yerr=[A["half_range"]], fmt="s", color=GREY, capsize=4, label="A: frozen P9 code")
        ax.errorbar([1], [B["forecast"]], yerr=[B["half_range"]], fmt="s", color=GREEN, capsize=4, label="B: Hardy-Littlewood order 3")
        ax.axhline(fa["NT_over_pi"], color=BLUE, lw=1.5, label=f"exact {fa['NT_over_pi']:.6f}")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["forecast A", "forecast B"]); ax.set_xlim(-0.6, 1.6)
        ax.set_ylabel(r"$N_T/\pi(10^{14})$"); ax.legend(fontsize=7.5, loc="lower left")
        ax.set_title(r"Registered forecasts at $10^{14}$", fontsize=9)
        save(fig, "f1_primeclock")
    # 2: gap entropy
    if "gap_entropy" in R:
        T = json.load(open(t1c))
        old = [w for w in T["windows"]]
        new = R["gap_entropy"]["windows"]
        fig, ax = plt.subplots(figsize=(5.6, 3.0))
        ax.errorbar([w["k"] for w in old], [w["deficit_bits"] for w in old], yerr=[2 * w["se_bits"] for w in old],
                    fmt="o", color=INK, ms=3, capsize=1.5, label="earlier windows (T1c, model checked)")
        ax.errorbar([w["k"] for w in new], [w["deficit_bits"] for w in new], yerr=[2 * w["se_bits"] for w in new],
                    fmt="s", color=BLUE, ms=4, capsize=2, label="new windows (forecast registered first)")
        P = json.load(open("docs/results/F1_predictions.json"))["gap_entropy"]
        ks = [w["k"] for w in old] + [p["k"] for p in P]
        ax.plot(ks, [w["refined_model_bits"] for w in old] + [p["three_point_bits"] for p in P], "-", color=GREEN, label="three-point model (no fit)")
        ax.plot(ks, [w["first_order_model_bits"] for w in old] + [p["first_order_bits"] for p in P], "--", color=GREY, label="first-order model")
        ax.axhline(D_NATS / LN2, color=ORANGE, ls=":", lw=1); ax.text(60, D_NATS / LN2 - 0.0012, "limit D = 0.10041 bits", color=ORANGE, fontsize=8)
        ax.set_xlabel(r"window $[10^k, 10^k+10^9)$, k"); ax.set_ylabel("entropy deficit (bits per gap)")
        ax.legend(fontsize=7.5, loc="lower right")
        save(fig, "f1_gapentropy")
    # 3: max gaps
    if "maxgaps" in R:
        mg = R["maxgaps"]; pr = {p["H"].replace("e+", "e"): p for p in mg["predictions"]}
        fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw=dict(wspace=0.45))
        ax = axs[0]
        Ls = [math.log(float(w["H"])) for w in mg["windows"]]
        for name, col in (("C", RED), ("HL2", GREY), ("HL3x", GREEN), ("EVT", ORANGE)):
            ax.plot(Ls, [pr[w["H"]][name]["q50"] for w in mg["windows"]], "-", color=col, label=name)
        ax.plot(Ls, [w["median_block_max"] for w in mg["windows"]], "s", color=BLUE, ms=4, label="observed median")
        ax.set_xlabel(r"$\ln H$"); ax.set_ylabel(r"median largest gap per $10^8$ block"); ax.legend(fontsize=7.5)
        ax = axs[1]
        for name, col in (("C", RED), ("HL2", GREY), ("HL3x", GREEN), ("EVT", ORANGE)):
            r = mg["pit"][name]
            ax.bar(name, r["mean_u"] - 0.5, color=col)
            ax.text(name, (r["mean_u"] - 0.5) + (0.004 if r["mean_u"] >= 0.5 else -0.012), f"p={r['ks_p']:.2g}", ha="center", fontsize=7.5)
        ax.axhline(0, color=INK, lw=0.8)
        n = sum(len(w["gmax"]) for w in mg["windows"])
        ax.axhspan(-2 * math.sqrt(1 / 12 / n), 2 * math.sqrt(1 / 12 / n), color=GREY, alpha=0.2)
        ax.set_ylabel("mean PIT - 1/2 (shaded: 2 s.e.)"); ax.set_title("Calibration of each model (KS p above bars)", fontsize=9)
        save(fig, "f1_maxgaps")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m nprime.forecasts_big")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict"); p.add_argument("--out", required=True); p.add_argument("--tab", required=True)
    w = sub.add_parser("windows"); w.add_argument("--out", required=True); w.add_argument("--procs", type=int, default=4)
    w.add_argument("--which", default="all")
    n = sub.add_parser("analyse"); n.add_argument("--out", required=True); n.add_argument("--clock", default=None)
    n.add_argument("--tab", required=True); n.add_argument("--json", required=True)
    n.add_argument("--figs", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "predict":
        os.makedirs(a.out, exist_ok=True)
        res = dict(made_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), gap_entropy=d_predictions(),
                   maxgaps=mg_predictions(mg_grids(a.tab)))
        json.dump(res, open(os.path.join(a.out, "F1_predictions.json"), "w"), indent=1)
    elif a.cmd == "windows":
        windows(a.out, a.procs, a.which)
    elif a.cmd == "analyse":
        R = analyse(a.out, a.clock, a.tab)
        json.dump(R, open(a.json, "w"), indent=1)
        if a.figs:
            figures(R, a.figs)


if __name__ == "__main__":
    main()

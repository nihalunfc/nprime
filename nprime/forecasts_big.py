"""Study F1: the project's open forecasts, tested at heights not reached before.

Three registered forecasts are checked here (registration: docs/research/FORECASTS_BIG_PREREG.md):

  * F1a  prime clock N_T/pi(N) at N = 10^14 (registered 8 Dec 2026 in PRIMECLOCK_1E13_PREREG.md, part 2),
         computed exactly by ``primeclock_big`` (C wheel sieve, chunks of 10^11);
  * F1b  gap-entropy deficit (study T1c) in windows [10^k, 10^k + 10^9), k = 35 .. 100, against the
         parameter-free three-point model, and the deficit in Kerr's normalisation against kappa;
  * F1c  maximal-gap models of study M1 (HL3x, EVT, HL2; frozen) on block maxima of 10^8-blocks in fresh
         windows [H, H + 10^10) for H = 10^20 .. 10^25, all above the exhaustive search limit.

Windows above 2^64 use a small-prime sieve to 2^20 and the strong BPSW test (gmpy2), as in T1c:
no BPSW pseudoprime is known, and none exists below 2^64.

    python -m nprime.forecasts_big predict --out DIR       # model numbers for the registration
    python -m nprime.forecasts_big windows --out DIR       # counting (resumable, one file per window)
    python -m nprime.forecasts_big analyse --out DIR --clock FILE --json docs/results/F1_forecasts_big.json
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
        if pos > W + 50 * pad:
            raise RuntimeError("no prime found after the window")
    return dict(H=H, W=W, blk=blk, count=cnt, gmax=gmx, start=np.array([str(s) for s in st]), hist=hist,
                primes=count, first=str(first), last=str(prev), seconds=round(time.time() - t0, 1),
                method="sieve 2^20 + strong BPSW (gmpy2)")


def _save_window(r, f):
    np.savez(f, **{k: (np.asarray(v) if not isinstance(v, (str, int, float)) else np.array(v)) for k, v in r.items()})


def _one(args):
    H, W, out = args
    f = os.path.join(out, f"w_{H:.0e}_{W:.0e}.npz".replace("+", ""))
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
    if which in ("all", "mg"):
        jobs += [(H, 10 ** 10, out) for H in MG_HS]
    if which in ("all", "d"):
        jobs += [(10 ** k, 10 ** 9, out) for k in D_KS]
    t0 = time.time()
    with Pool(procs) as pool:
        for f in pool.imap_unordered(_one, jobs):
            log(f"  {os.path.basename(f)}  ({time.time() - t0:.0f} s)")


def load_window(f):
    z = np.load(f, allow_pickle=False)
    return {k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files}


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


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m nprime.forecasts_big")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("predict"); p.add_argument("--out", required=True); p.add_argument("--tab", required=True)
    w = sub.add_parser("windows"); w.add_argument("--out", required=True); w.add_argument("--procs", type=int, default=4)
    w.add_argument("--which", default="all")
    a = ap.parse_args(argv)
    if a.cmd == "predict":
        os.makedirs(a.out, exist_ok=True)
        res = dict(made_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), gap_entropy=d_predictions(),
                   maxgaps=mg_predictions(mg_grids(a.tab)))
        json.dump(res, open(os.path.join(a.out, "F1_predictions.json"), "w"), indent=1)
    elif a.cmd == "windows":
        windows(a.out, a.procs, a.which)


if __name__ == "__main__":
    main()

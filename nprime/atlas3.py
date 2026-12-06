"""Phase 2b: prime statistics past 10^12.

    nprime atlas3 --out atlas/ [--upto 1e13] [--work DIR]

Three independent exact methods, each checked against published values:

1. a full segmented-sieve pass to --upto (counts, twins, record gaps, races);
2. exact pi(x) by the Lucy/Meissel-Lehmer recursion to 10^16 (no sieve);
3. exact window sieves [H, H + W) at H = 10^9 ... 10^18.

Expensive pieces are cached as JSON/NPY in --work so a figure tweak does not
re-run a two-hour pass. Nothing large is written to --out.
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np

from .atlas import _plt, _save, _dump, INK, INK2, GRID, S1, S2, S3, S4, S5, S6, S7, S8

HEIGHTS = [9, 10, 11, 12, 13, 14, 15, 16, 17, 18]
LUCY_KS = [13, 14, 15, 16]
LUCY_WINDOWS = [13, 14, 15]
GAMMA = 0.5772156649015329


def _wwidth(k):
    return 10 ** min(k - 1, 10)


def _cached(path, fn, log):
    if os.path.exists(path):
        return json.load(open(path))
    t = time.time()
    v = fn()
    json.dump(v, open(path, "w"))
    log(f"    {os.path.basename(path)} in {time.time() - t:.0f}s")
    return v


def compute(upto=10**13, work="work3", log=print):
    from . import stats_pass as SP, lucy, windows as WN
    from .race import mod4_race
    os.makedirs(work, exist_ok=True)
    tag = f"{upto:.0e}".replace("+", "")
    sj, sn = os.path.join(work, f"stats_{tag}.json"), os.path.join(work, f"seg_{tag}.npy")
    if not os.path.exists(sj):
        log(f"[A] full pass to {upto:.0e}")
        st = SP.run(upto, log=log)
        np.save(sn, st.pop("per_segment"))
        json.dump(st, open(sj, "w"))
    st = json.load(open(sj))
    seg = np.load(sn)
    log("[B] mod-4 race rescan")
    race = _cached(os.path.join(work, f"race_{tag}.json"), lambda: mod4_race(seg, st["segment"]), log)
    log("[C] Lucy pi(10^k)")
    lu = {}
    for k in LUCY_KS:
        lu[k] = _cached(os.path.join(work, f"lucy_{k}.json"), lambda k=k: lucy.timed(10**k), log)
    log("[D] windows")
    from .sieve import simple_sieve
    base = None
    wins = {}
    for k in HEIGHTS:
        H, W = 10**k, _wwidth(k)
        p = os.path.join(work, f"window_{k}.json")
        if not os.path.exists(p) and (base is None or base[-1] ** 2 < H + W):
            base = simple_sieve(math.isqrt(10**HEIGHTS[-1] + _wwidth(HEIGHTS[-1])) + 1)
        wins[k] = _cached(p, lambda H=H, W=W: WN.window(H, W, base=base), log)
    # exact window counts by Lucy at both ends where affordable
    for k in [k for k in LUCY_WINDOWS if k in HEIGHTS]:
        H, W = 10**k, _wwidth(k)
        wins[k]["lucy_count"] = _cached(os.path.join(work, f"lucy_win_{k}.json"),
                                        lambda H=H, W=W: lucy.prime_pi(H + W - 1) - lucy.prime_pi(H - 1), log)
    return st, seg, race, lu, wins


def build(out="atlas", upto=10**13, work="work3", log=print):
    from .atlas2 import checkpoints_from_segments
    from .known import (PI_POW10, TWINS_POW10, MAXIMAL_GAPS_ALL, RACE_A007350_TERMS_FIRST8_ZONES,
                        RACE_A051025_TERMS_FIRST8_ZONES, RACE_A007350_FIRST, RACE_A051025_LAST_FIRST8,
                        RACE_ZONE8_START)
    from .formulas.counting import twin_hl
    from . import windows as WN
    import mpmath as mp
    R = os.path.join(out, "results"); F = os.path.join(out, "figures")
    for d in (R, F):
        os.makedirs(d, exist_ok=True)
    T0 = time.time()
    st, seg, race, lu, wins = compute(upto, work, log)
    K = round(math.log10(upto))

    # ---- checks ---------------------------------------------------------------
    cps = checkpoints_from_segments(seg, st["segment"])
    counts = []
    for c in cps:
        k = c["k"]
        counts.append(dict(k=k, method="sieve", pi=c["pi"], pi_published=PI_POW10.get(k), pi_ok=c["pi"] == PI_POW10.get(k),
                           twins=c["twins"], twins_published=TWINS_POW10.get(k), twins_ok=c["twins"] == TWINS_POW10.get(k)))
    for k, v in sorted(lu.items(), key=lambda kv: int(kv[0])):
        k = int(k)
        counts.append(dict(k=k, method="lucy", pi=v["pi"], pi_published=PI_POW10.get(k),
                           pi_ok=v["pi"] == PI_POW10.get(k), seconds=v["seconds"]))
    known = dict((p, g) for g, p in MAXIMAL_GAPS_ALL)
    recs = st["maximal_gaps"]
    pub_below = [(g, p) for g, p in MAXIMAL_GAPS_ALL if p < upto]
    gaps_ok = [tuple(r) for r in recs] == pub_below
    race_check = dict(
        first33_match=race["leader_change_first_terms"][:33] == RACE_A007350_FIRST,
        leader_change_terms=race["leader_change_terms"], published_A007350=RACE_A007350_TERMS_FIRST8_ZONES,
        minus1_terms=race["primes_with_race_minus1"], published_A051025=RACE_A051025_TERMS_FIRST8_ZONES,
        last_zone=race["zones"][-1] if race["zones"] else None,
        zone8_start_published=RACE_ZONE8_START, zone8_last_minus1_published=RACE_A051025_LAST_FIRST8)
    race_check["ok"] = bool(race_check["first33_match"] and race["leader_change_terms"] == RACE_A007350_TERMS_FIRST8_ZONES
                            and race["primes_with_race_minus1"] == RACE_A051025_TERMS_FIRST8_ZONES)
    wrows = []
    for k in HEIGHTS:
        w = wins[k]; H, W = w["H"], w["W"]
        L = math.log(H + W / 2)
        tr = np.array(w["last_digit_transitions"], float)
        gh = {int(g): c for g, c in w["gap_hist"].items()}
        ng = sum(gh.values())
        mean_gap = sum(g * c for g, c in gh.items()) / ng
        wrows.append(dict(
            k=k, H=H, W=W, count=w["count"], li=WN.li_diff(H, H + W),
            lucy_count=w.get("lucy_count"), lucy_ok=(w.get("lucy_count") == w["count"]) if w.get("lucy_count") else None,
            twins=w["twin_pairs"], twins_hl=WN.twin_hl_diff(H, H + W),
            mean_gap=mean_gap, log_H=L, max_gap=w["max_gap"], max_gap_after=w["max_gap_after"],
            max_gap_over_log2=w["max_gap"] / L ** 2,
            share_gap_mult6=sum(c for g, c in gh.items() if g % 6 == 0) / ng,
            share_gap_2=gh.get(2, 0) / ng, share_gap_6=gh.get(6, 0) / ng,
            diag_share=float(np.trace(tr) / tr.sum()), los_first_order=WN.los_diagonal(H),
            race_in_window=w["race_mod4"], seconds=w["seconds"]))
    # fit the second-order LO-S term:  diag = 1/4 (1 - 1.5 ll/L + c2 / L)
    Ls = np.array([r["log_H"] for r in wrows]); ds = np.array([r["diag_share"] for r in wrows])
    c2 = float(np.mean((4 * ds - 1 + 1.5 * np.log(Ls) / Ls) * Ls))
    for r in wrows:
        r["los_fit"] = 0.25 * (1 - 1.5 * math.log(r["log_H"]) / r["log_H"] + c2 / r["log_H"])
    res = dict(upto=upto, counts=counts, maximal_gaps=recs, maximal_gaps_match_published=gaps_ok,
               n_record_gaps=len(recs), race=race, race_check=race_check, windows=wrows, los_c2_fit=c2,
               pass_seconds=st["seconds_total"], twin_pairs=st["twin_pairs"], pi=st["pi"],
               residues_mod4=st["residues_mod4"], residues_mod3=st["residues_mod3"], last_digits=st["last_digits"])
    _dump(res, os.path.join(R, "P2b_past_1e12.json"))
    plt = _plt()

    # ---- fig19: pi(10^k) ---------------------------------------------------------
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.9))
    ks = np.arange(2, 23)
    pis = np.array([PI_POW10[k] for k in ks], float)
    xs = 10.0 ** ks
    norm = np.sqrt(xs) / np.log(xs)
    mp.mp.dps = 40
    li = np.array([float(mp.li(10**int(k)) - PI_POW10[int(k)]) for k in ks])
    Rx = np.array([float(mp.riemannr(10**int(k)) - PI_POW10[int(k)]) for k in ks])
    for y, lab, col, ls in ((li / norm, "li(x) − π(x)", S1, "-"), (Rx / norm, "R(x) − π(x)", S2, "--")):
        axs[0].plot(ks, y, "o" + ls, color=col, ms=3.5, lw=1.2, label=lab)
    axs[0].axhline(0, color=INK2, lw=0.8)
    mine = sorted({c["k"] for c in counts if c["pi_ok"]})
    axs[0].axvspan(1.5, max(mine) + 0.5, color=S1, alpha=0.07)
    axs[0].text(2, 1.6, f"computed here to 10^{max(mine)}", fontsize=8, color=INK2)
    axs[0].set_xlabel("log10 x"); axs[0].set_ylabel("error ÷ (√x / ln x)")
    axs[0].set_title("Fig. 19a  Counting formulas to 10^22"); axs[0].legend(fontsize=8)
    lk = sorted(int(k) for k in lu)
    axs[1].semilogy(lk, [lu[k if k in lu else str(k)]["seconds"] for k in lk], "o-", color=S1, label="Lucy / Meissel–Lehmer (1 core)")
    axs[1].semilogy([K], [st["seconds_total"]], "s", color=S2, ms=7, label=f"full sieve to 10^{K} (4 cores)")
    axs[1].set_xlabel("log10 x"); axs[1].set_ylabel("seconds"); axs[1].set_title("19b  Two exact methods, two costs")
    axs[1].legend(fontsize=8)
    _save(fig, os.path.join(F, "fig19_counts_past_1e12.png"),
          "π(10^k) computed by sieve to 10^%d and by Lucy's recursion to 10^%d; all match OEIS A006880: %s. Beyond: published values." % (
              K, max(lk), "yes" if all(c["pi_ok"] for c in counts) else "NO"))

    # ---- fig20: twins --------------------------------------------------------------
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.9))
    tk = np.arange(3, 19)
    tw = np.array([TWINS_POW10[k] for k in tk], float)
    hl = np.array([twin_hl(10.0**k) for k in tk])
    mine_t = [c["k"] for c in counts if c.get("twins_ok")]
    axs[0].semilogy(tk, np.abs(hl - tw) / tw * 100, "o-", color=S2, ms=4, label="|Hardy–Littlewood − actual| (published counts)")
    axs[0].semilogy(mine_t, [abs(twin_hl(10.0**k) - TWINS_POW10[k]) / TWINS_POW10[k] * 100 for k in mine_t], "o", color=S1, ms=8,
                    mfc="none", label="counted here, exact match")
    axs[0].set_xlabel("log10 x"); axs[0].set_ylabel("relative error, % (log scale)")
    axs[0].set_title("Fig. 20a  Twin primes below 10^k"); axs[0].legend(fontsize=8)
    wk = [r["k"] for r in wrows]
    axs[1].plot(wk, [r["twins"] / r["twins_hl"] for r in wrows], "o-", color=S1, label="twins in window ÷ Hardy–Littlewood")
    axs[1].plot(wk, [r["count"] / r["li"] for r in wrows], "s--", color=S3, label="primes in window ÷ li")
    axs[1].axhline(1, color=INK2, lw=0.8); axs[1].set_ylim(0.998, 1.002)
    axs[1].set_xlabel("window start 10^k (width 10^10)"); axs[1].set_title("20b  Local densities up to 10^18")
    axs[1].legend(fontsize=8)
    _save(fig, os.path.join(F, "fig20_twins_past_1e12.png"),
          "Window counts at 10^13–10^15 equal Lucy's exact π differences: %s." % (
              "yes" if all(r["lucy_ok"] for r in wrows if r["lucy_ok"] is not None) else "NO"))

    # ---- fig21: maximal gaps -------------------------------------------------------
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.9))
    pg = np.array([[g, p] for g, p in MAXIMAL_GAPS_ALL], float)
    mg = np.array(recs, float)
    sel = pg[:, 1] > 100
    axs[0].semilogx(pg[sel, 1], pg[sel, 0] / np.log(pg[sel, 1]) ** 2, "o-", color=INK2, ms=3, lw=0.8, label="published records to 2^64")
    s2 = mg[:, 1] > 100
    axs[0].semilogx(mg[s2, 1], mg[s2, 0] / np.log(mg[s2, 1]) ** 2, "o", color=S1, ms=6, mfc="none", label=f"found here (to 10^{K})")
    axs[0].semilogx([r["max_gap_after"] for r in wrows], [r["max_gap_over_log2"] for r in wrows], "D", color=S2, ms=5,
                    label="largest gap in each window")
    axs[0].axhline(1, color=S3, lw=1, label="Cramér 1"); axs[0].axhline(2 * math.exp(-GAMMA), color=S7, ls="--", lw=1, label="Granville 1.1229")
    axs[0].set_xlabel("p"); axs[0].set_ylabel("g / ln² p"); axs[0].set_title("Fig. 21a  Record gaps vs Cramér and Granville")
    axs[0].legend(fontsize=7, loc="lower right")
    axs[1].plot(wk, [r["mean_gap"] / r["log_H"] for r in wrows], "o-", color=S1, label="mean gap ÷ ln x")
    axs[1].plot(wk, [r["share_gap_mult6"] for r in wrows], "s-", color=S2, label="share of gaps divisible by 6")
    axs[1].plot(wk, [r["share_gap_2"] * 10 for r in wrows], "^-", color=S7, label="share of gap 2 (× 10)")
    axs[1].set_xlabel("window start 10^k"); axs[1].set_title("21b  Gap statistics by height"); axs[1].legend(fontsize=8)
    _save(fig, os.path.join(F, "fig21_gaps_past_1e12.png"),
          "%d record gaps below 10^%d, all equal to the published list: %s." % (len(recs), K, gaps_ok))

    # ---- fig22: race to 10^K -------------------------------------------------------
    segsz = st["segment"]
    xg = (np.arange(seg.shape[0]) + 1) * float(segsz)
    r4 = np.cumsum(seg[:, 7] - seg[:, 6]); r3 = np.cumsum(seg[:, 9] - seg[:, 8])
    nrm = np.sqrt(xg) / np.log(xg)
    idx = np.unique(np.logspace(0, math.log10(len(xg) - 1), 4000).astype(int))
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.semilogx(xg[idx], (r4 / nrm)[idx], color=S1, lw=1.1, label="π(x;4,3) − π(x;4,1)")
    ax.semilogx(xg[idx], (r3 / nrm)[idx], color=S2, lw=1.1, label="π(x;3,2) − π(x;3,1)")
    for z in race["zones"]:
        ax.axvline(z["first"], color=S7, alpha=0.5, lw=1.5)
    ax.axhline(0, color=INK2, lw=0.8); ax.axhline(1, color=INK2, lw=0.6, ls=":")
    ax.set_xlabel("x"); ax.set_ylabel("lead ÷ (√x / ln x)")
    ax.set_title(f"Fig. 22  Chebyshev's bias to 10^{K}: purple = zones where 1 mod 4 takes the lead")
    ax.legend(fontsize=8)
    _save(fig, os.path.join(F, "fig22_race_past_1e12.png"),
          "{:,} leader changes (OEIS A007350: {:,}) and {:,} primes at −1 (A051025: {:,}) below 10^{}. Match: {}.".format(
              race["leader_change_terms"], RACE_A007350_TERMS_FIRST8_ZONES, race["primes_with_race_minus1"],
              RACE_A051025_TERMS_FIRST8_ZONES, K, race_check["ok"]))

    # ---- fig23: gap distribution in windows -----------------------------------------
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.9))
    cmap = plt.get_cmap("viridis")
    for i, k in enumerate(HEIGHTS):
        gh = {int(g): c for g, c in wins[k]["gap_hist"].items()}
        L = math.log(10.0**k); n = sum(gh.values())
        g = np.array(sorted(gh)); c = np.array([gh[v] for v in g], float)
        # survival function P(G > t ln x)
        surv = 1 - np.cumsum(c) / n
        axs[0].semilogy(g / L, np.maximum(surv, 1e-12), color=cmap(i / (len(HEIGHTS) - 1)), lw=1, label=f"10^{k}")
    t = np.linspace(0, 12, 100)
    axs[0].semilogy(t, np.exp(-t), color=S2, ls="--", lw=1.5, label="Cramér: e^−t")
    axs[0].set_ylim(1e-9, 1); axs[0].set_xlim(0, 12)
    axs[0].set_xlabel("t = gap / ln x"); axs[0].set_ylabel("share of gaps > t ln x"); axs[0].legend(fontsize=6, ncol=2)
    axs[0].set_title("Fig. 23a  Gap tails at every height")
    for i, k in enumerate((HEIGHTS[0], HEIGHTS[len(HEIGHTS) // 2], HEIGHTS[-1])):
        gh = {int(g): c for g, c in wins[k]["gap_hist"].items()}
        n = sum(gh.values()); g = np.arange(2, 121, 2)
        axs[1].plot(g, [gh.get(int(v), 0) / n for v in g], "-", color=[S1, S3, S2][i], lw=1, label=f"10^{k}")
    axs[1].set_xlabel("gap"); axs[1].set_ylabel("share"); axs[1].set_title("23b  Multiples of 6 stay favoured")
    axs[1].legend(fontsize=8)
    _save(fig, os.path.join(F, "fig23_gap_distribution_heights.png"),
          "Exact gap histograms in windows of width ≤ 10^10 at 10^9…10^18. Mean gap / ln x: %s." % (
              ", ".join(f"{r['mean_gap'] / r['log_H']:.4f}" for r in wrows)))

    # ---- fig24: last-digit bias --------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.plot(wk, [r["diag_share"] * 100 for r in wrows], "o-", color=S1, label="consecutive primes with same last digit")
    ax.plot(wk, [r["los_first_order"] * 100 for r in wrows], "s--", color=S2, label="Lemke Oliver–Soundararajan, first order")
    ax.plot(wk, [r["los_fit"] * 100 for r in wrows], ":", color=S7, label=f"with fitted 2nd-order term c₂ = {c2:.2f}")
    ax.axhline(25, color=INK2, lw=0.8, ls=":"); ax.text(9, 25.2, "25% if digits were independent", fontsize=8, color=INK2)
    ax.set_xlabel("window start 10^k"); ax.set_ylabel("%"); ax.legend(fontsize=8, loc="lower right")
    ax.set_title("Fig. 24  The last-digit bias fades only like 1/ln x")
    _save(fig, os.path.join(F, "fig24_last_digit_bias.png"),
          "Same last digit at 10^9: %.2f%%, at 10^18: %.2f%% (25%% if independent)." % (wrows[0]["diag_share"] * 100, wrows[-1]["diag_share"] * 100))
    log(f"phase 2b done in {time.time() - T0:.0f}s")
    _summary(res, os.path.join(R, "P2b_SUMMARY.md"))
    return res


def _summary(res, path):
    L = ["# N Prime: phase 2b, statistics past 10^12", "",
         f"Generated by `nprime atlas3 --upto 1e{round(math.log10(res['upto']))}`. Full sieve pass: {res['pass_seconds'] / 60:.0f} min on 4 cores.", "",
         "## Exact prime counts", "", "| x | method | π(x) | published | |", "|---|---|---:|---:|---|"]
    for c in res["counts"]:
        if c["k"] >= 10:
            L.append(f"| 10^{c['k']} | {c['method']} | {c['pi']:,} | {c['pi_published']:,} | {'✓' if c['pi_ok'] else '✗'} |")
    L += ["", "## Twin primes", "", "| x | counted | published | |", "|---|---:|---:|---|"]
    for c in res["counts"]:
        if c["method"] == "sieve" and c["k"] >= 10:
            L.append(f"| 10^{c['k']} | {c['twins']:,} | {c['twins_published']:,} | {'✓' if c['twins_ok'] else '✗'} |")
    rc = res["race_check"]
    L += ["", f"## Record gaps: {res['n_record_gaps']} below 10^{round(math.log10(res['upto']))}, match published list: {res['maximal_gaps_match_published']}",
          f"Largest: {res['maximal_gaps'][-1][0]} after {res['maximal_gaps'][-1][1]:,}.", "",
          "## Mod-4 race", "",
          f"* leader changes {rc['leader_change_terms']:,} (OEIS A007350 to the 8th zone: {rc['published_A007350']:,})",
          f"* primes where the race is −1: {rc['minus1_terms']:,} (A051025: {rc['published_A051025']:,})",
          f"* first 33 leader changes equal A007350: {rc['first33_match']}",
          f"* zones where 1 mod 4 leads: " + "; ".join(f"{z['first']:,}–{z['last']:,}" for z in res['race']['zones']) + " (zones are found per 2-million segment, so the first two zones, at 26,861 and 616,841, appear as one)", "",
          "## Windows [H, H + W)", "",
          "| H | W | primes | ÷ li | twins ÷ HL | mean gap ÷ ln x | max gap | g/ln²p | same last digit | LO-S 1st order |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in res["windows"]:
        L.append(f"| 10^{r['k']} | {r['W']:.0e} | {r['count']:,}{' ✓' if r['lucy_ok'] else ''} | {r['count'] / r['li']:.6f} | "
                 f"{r['twins'] / r['twins_hl']:.5f} | {r['mean_gap'] / r['log_H']:.5f} | {r['max_gap']} | {r['max_gap_over_log2']:.3f} | "
                 f"{r['diag_share'] * 100:.2f}% | {r['los_first_order'] * 100:.2f}% |")
    L += ["", "✓ = window count equals π(H+W−1) − π(H−1) from Lucy's recursion."]
    open(path, "w").write("\n".join(L) + "\n")

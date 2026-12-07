"""Analysis, results JSON and figures for the odd perfect number study (OP1-OP7)."""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np

from . import opn

BLUE, ORANGE, GREEN, RED, GREY = "#338ced", "#e76624", "#00a888", "#eb6263", "#8a8a8a"
TOTH = {10 ** 3: 7, 10 ** 6: 48, 10 ** 9: 227, 10 ** 12: 692}
A088012 = [1155, 8925, 32445, 442365, 159030135, 815634435, 2586415095,
           1956860570050575, 221753180448460815, 747406020889133775]
DESCARTES_N = 3003 ** 2


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.bbox": "tight"})
    return plt


def _wm(fig):
    if os.environ.get("NPRIME_ACADEMIC"):
        return
    fig.text(0.995, 0.005, "N Prime · nihalsulaiman.com", ha="right", va="bottom",
             fontsize=6, color="#777", alpha=0.35)


def analyse(odd, sq, out, log=print):
    os.makedirs(out, exist_ok=True)
    N = odd["N"]
    R = {"N_odd": N, "S_squares": sq["S"], "max_square": sq["S"] ** 2,
         "secs_odd": odd.get("secs"), "secs_sq": sq.get("secs")}

    # ---------------- OP1 / OP2: Toth's set S
    toth = odd["toth"]
    counts = {}
    for X in sorted(set([10 ** k for k in range(1, len(str(N)))] + [N])):
        counts[str(X)] = sum(1 for n, _ in toth if n <= X)
    R["OP1_toth_counts"] = counts
    R["OP1_pass"] = all(counts.get(str(X)) == v for X, v in TOTH.items() if X <= N)
    oddx = [(n, x) for n, x in toth if x % 2 == 1]
    R["OP2_oddx_members"] = oddx
    R["OP2_pass"] = all(math.isqrt(n) ** 2 == n for n, _ in oddx)
    R["S_size"] = len(toth)
    # fit count ~ a log X + b over decades 1e3..N
    xs = np.array([math.log(float(k)) for k in counts if int(k) >= 1000])
    ys = np.array([v for k, v in counts.items() if int(k) >= 1000], float)
    a, b = np.polyfit(xs, ys, 1)
    R["S_fit_a_log_plus_b"] = [float(a), float(b)]
    # x even: powers of two?  divisibility of members
    ev = [(n, x) for n, x in toth if x % 2 == 0]
    R["S_even_x_share"] = len(ev) / max(1, len(toth))
    R["S_div5_share"] = sum(1 for n, _ in toth if n % 5 == 0) / len(toth)
    R["S_div3_share"] = sum(1 for n, _ in toth if n % 3 == 0) / len(toth)
    R["S_div15_share"] = sum(1 for n, _ in toth if n % 15 == 0) / len(toth)
    xs_ = sorted(x for _, x in toth if x > 1)
    lo_I = 2 * xs_[0] / (xs_[0] + 1) if xs_ else 1.0
    Nc = min(N, 10 ** 8)
    c_all = opn.divisibility_control(Nc, 1.0, 2.0)
    c_hi = opn.divisibility_control(Nc, 1.9, 2.0)
    R["S_control_divisibility"] = {"N": Nc, "deficient_all": c_all, "I_1.9_to_2": c_hi,
                                   "note": "counts of odd n: all, 3|n, 5|n, 15|n"}
    R["S_x_power_of_two_share"] = sum(1 for _, x in ev if x & (x - 1) == 0) / max(1, len(ev))

    # ---------------- OP3: odd squares
    recs = sq["recs"]
    hits, neg_hits = [], []
    for s, S in recs:
        n = s * s
        d = 2 * n - S
        if d > 0 and S % d == 0:
            hits.append({"s": s, "n": n, "x": S // d, "d": d, "x_factored": opn.factor_str(S // d) if S // d > 1 else "1",
                         "s_factored": opn.factor_str(s) if s > 1 else "1"})
        if d < 0 and S % (-d) == 0:
            neg_hits.append({"s": s, "n": n, "x": -(S // (-d)), "s_factored": opn.factor_str(s) if s > 1 else "1"})
    R["OP3_square_hits"] = hits
    R["OP3_pass"] = [h["s"] for h in hits] == [1, 3003]
    R["square_negative_hits"] = neg_hits
    mins = sq["mins"]
    R["square_min_abs_excess_by_decade"] = {str(k): int(v) for k, v in enumerate(mins) if v < 2 ** 62}
    R["square_count"] = int(sq["cnt"].sum())
    near_sq = sorted(((abs(S - 2 * s * s), s, S - 2 * s * s) for s, S in recs), key=lambda t: (t[0], t[1]))
    R["square_closest"] = [{"s": s, "excess": e, "s_factored": opn.factor_str(s) if s > 1 else "1"}
                           for _, s, e in near_sq[:12]]
    # records: smallest |excess| so far as s grows
    best, rec = None, []
    for s, S in sorted(recs):
        e = abs(S - 2 * s * s)
        if s > 1 and (best is None or e < best):
            best = e
            rec.append((s, S - 2 * s * s))
    R["square_closest_by_decade"] = []
    for dd, (rv, sv) in enumerate(zip(sq["rmin"], sq["rarg"])):
        if np.isfinite(rv) and sv > 1:
            n = int(sv) ** 2
            e = opn.sigma_exact(n) - 2 * n
            R["square_closest_by_decade"].append({"decade": dd, "s": int(sv), "s_factored": opn.factor_str(int(sv)),
                                                  "excess": e, "rel": abs(e) / n})

    # ---------------- OP4: smooth-density heuristic
    fine = odd["fine"]
    cnt = odd["cnt"]
    hist = odd["hist"]
    width = 2 * opn.FW / opn.FNB
    centre = opn.FNB // 2
    eps_list = [10.0 ** (-k) for k in range(2, 8)] + [3 * 10.0 ** (-k) for k in range(3, 8)]
    eps_list = sorted(eps_list)
    dens = {}
    for D in range(3, len(cnt)):
        # decade index k holds 10^k <= n < 10^(k+1); "n <= 10^D" = indices < D
        if 10 ** D > N:
            continue
        f = fine[:D].sum(0)
        tot = cnt[:D].sum()
        row = []
        for e in eps_list:
            k = int(round(e / width))
            c = int(f[centre - k:centre + k].sum())
            row.append({"eps": e, "count": c, "density": c / (2 * e * tot)})
        dens[str(10 ** D)] = row
    R["OP4_local_density"] = dens
    # coarse density at 2 (per unit I, odd n)
    fcoarse = float(fine.sum(0)[centre - 50000:centre + 50000].sum() / (2 * 0.005 * cnt.sum()))
    R["f2_coarse_eps_5e-3"] = fcoarse
    near = odd["near"]
    obs = {}
    for K in [0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000]:
        row = {}
        for D in range(3, len(str(N))):
            X = 10 ** D
            c = sum(1 for n, s in near if n <= X and abs(s - 2 * n) <= K)
            pred = fcoarse * (K + 0.5) * math.log(X)
            row[str(X)] = {"obs": c, "pred": pred}
        obs[str(K)] = row
    R["OP4_near_counts"] = obs
    ratios = [obs["1000"][str(10 ** D)]["obs"] / obs["1000"][str(10 ** D)]["pred"] for D in range(6, len(str(N)))]
    R["OP4_ratio_K1000"] = ratios
    R["OP4_fails"] = max(ratios) / min(ratios) > 2
    # post-hoc (not pre-registered): new near-misses per decade vs f (K + 1/2) ln 10
    per = {}
    for K in ["10", "100", "1000"]:
        row = obs[K]
        per[K] = []
        for D in range(5, len(str(N))):
            new = row[str(10 ** D)]["obs"] - row[str(10 ** (D - 1))]["obs"]
            per[K].append({"decade": f"1e{D - 1}-1e{D}", "obs": new, "pred": fcoarse * (int(K) + 0.5) * math.log(10)})
    R["OP4_per_decade"] = per
    # fine-scale density (eps <= 1e-4) for the same per-decade prediction
    ffine = R["OP4_local_density"][str(10 ** (len(str(N)) - 1))]
    R["f2_fine_eps_1e-4"] = [r["density"] for r in ffine if abs(r["eps"] - 1e-4) < 1e-12][0]

    # ---------------- mechanism: n = m p, excess = sigma(m) - p d(m)
    import sympy
    mech, cons = [], []
    for n, s in near:
        if n < 10 ** 6:        # |sigma/n - 2| <= 2e-3; drops trivial small n (n prime, 3p, ...)
            continue
        f_ = sympy.factorint(n)
        p = max(f_)
        oddexp = [(q, e) for q, e in f_.items() if e % 2]
        euler = len(oddexp) == 1 and oddexp[0][0] % 4 == 1 and oddexp[0][1] % 4 == 1
        cons.append({"n": n, "omega": len(f_), "Omega": sum(f_.values()), "P": p, "euler": euler})
        if f_[p] != 1:
            mech.append({"n": n, "excess": s - 2 * n, "p": p, "single": False})
            continue
        m = n // p
        sm = opn.sigma_exact(m)
        dm = 2 * m - sm
        assert sm - p * dm == s - 2 * n
        mech.append({"n": n, "excess": s - 2 * n, "p": p, "single": True, "m": m, "d_m": dm,
                     "x_m": sm / dm if dm else None, "omega": len(f_)})
    sing = [r for r in mech if r["single"]]
    R["mech_share_largest_prime_simple"] = len(sing) / max(1, len(mech))
    R["mech_dm_values"] = {}
    for r in sing:
        R["mech_dm_values"][str(r["d_m"])] = R["mech_dm_values"].get(str(r["d_m"]), 0) + 1
    R["mech_dm_top"] = sorted(R["mech_dm_values"].items(), key=lambda kv: -kv[1])[:15]
    R["mech_examples"] = [r for r in sing if abs(r["excess"]) <= 30][:25]
    R["mech_omega"] = {}
    for r in mech:
        if r["single"]:
            R["mech_omega"][str(r["omega"])] = R["mech_omega"].get(str(r["omega"]), 0) + 1
    R["_mech"] = mech
    R["cons_n"] = len(cons)
    R["cons_euler_share"] = sum(c_["euler"] for c_ in cons) / max(1, len(cons))
    R["cons_omega_max"] = max((c_["omega"] for c_ in cons), default=0)
    R["cons_P_max"] = max((c_["P"] for c_ in cons), default=0)
    R["cons_meet_omega9"] = sum(1 for c_ in cons if c_["omega"] >= 9)
    R["_cons"] = cons
    # excess values: which residues occur
    ex = [s - 2 * n for n, s in near if n > 1]
    R["near_excess_mod12"] = {str(r): sum(1 for e in ex if e % 12 == r) for r in range(12)}
    R["near_excess_small"] = sorted({e for e in ex if abs(e) <= 30})
    R["near_list_small"] = [{"n": n, "excess": s - 2 * n, "factored": opn.factor_str(n)}
                            for n, s in near if abs(s - 2 * n) <= max(30, math.log(n)) and n > 1][:60]
    sq_near = [n for n, s in near if math.isqrt(n) ** 2 == n]
    R["near_squares"] = sq_near[:20]
    R["near_div3"] = sum(1 for n, s in near if n % 3 == 0) / max(1, len(near))
    R["near_div15"] = sum(1 for n, s in near if n % 15 == 0) / max(1, len(near))
    R["near_div105"] = sum(1 for n, s in near if n % 105 == 0) / max(1, len(near))

    # ---------------- OP5: odd abundant density
    ab = odd["abund"]
    R["OP5_odd_abundant_share_cumulative"] = {str(10 ** D): float(ab[:D].sum() / cnt[:D].sum())
                                             for D in range(2, len(cnt)) if 10 ** D <= N}
    R["OP5_odd_abundant_share_by_decade"] = {f"1e{D - 1}-1e{D}": float(ab[D - 1] / cnt[D - 1])
                                            for D in range(2, len(cnt)) if 10 ** D <= N and cnt[D - 1]}
    R["OP5_odd_abundant_share_all"] = float(ab.sum() / cnt.sum())

    # ---------------- OP6
    got = [n for n, s in near if n > 1 and abs(s - 2 * n) <= math.log(n)]
    want = [v for v in A088012 if v <= N]
    R["OP6_A088012"] = got
    R["OP6_pass"] = got == want
    R["OP6_div105"] = [v for v in got if v % 105]
    R["OP6_div15"] = all(v % 15 == 0 for v in got)

    # ---------------- OP7: pseudo-prime used alpha times, and negative bases
    R["OP7_alpha_hits"] = [{"n": n, "alpha": a_, "x": x, "n_factored": opn.factor_str(n)} for n, a_, x in odd["q2"]]
    R["OP7_alpha_hits_odd_x"] = [h for h in R["OP7_alpha_hits"] if h["x"] % 2 == 1]
    R["OP7_pass_no_odd"] = len(R["OP7_alpha_hits_odd_x"]) == 0
    negs = odd["neg"]
    R["neg_count"] = len(negs)
    R["neg_odd_x"] = [{"n": n, "x": x, "n_factored": opn.factor_str(n)} for n, x in negs if x % 2]
    # exact re-check of every reported spoof with big integers
    for h in hits:
        assert opn.sigma_exact(h["n"]) * (h["x"] + 1) == 2 * h["n"] * h["x"]
    for h in R["OP7_alpha_hits"]:
        n, al, x = h["n"], h["alpha"], h["x"]
        assert opn.sigma_exact(n) * sum(x ** i for i in range(al + 1)) == 2 * n * x ** al
    for h in neg_hits:
        assert opn.sigma_exact(h["n"]) * (h["x"] + 1) == 2 * h["n"] * h["x"]

    mech = R.pop("_mech")
    cons = R.pop("_cons")
    with open(os.path.join(out, "results.json"), "w") as fh:
        json.dump(R, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    figures(R, odd, sq, out, mech)
    fig_constraints(R, cons, out)
    return R


def figures(R, odd, sq, out, mech=()):
    plt = _plt()
    N = odd["N"]
    # o01 abundancy distribution of odd n + zoom near 2
    h = odd["hist"].sum(0)
    xs = opn.LO + (np.arange(opn.NB) + 0.5) * (opn.HI - opn.LO) / opn.NB
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    m = xs < 3.0
    ax[0].semilogy(xs[m], np.maximum(h[m], 0.5), color=BLUE, lw=0.6)
    ax[0].axvline(2, color=RED, lw=1)
    ax[0].set_xlabel("abundancy index  σ(n)/n")
    ax[0].set_ylabel("odd n per bin (width 1e-4)")
    ax[0].set_title(f"All odd n ≤ {N:.0e}: where σ(n)/n falls")
    ax[0].text(2.02, h[m].max() / 3, "perfect = 2", color=RED)
    f = odd["fine"].sum(0)
    w = 2 * opn.FW / opn.FNB
    fx = 2 - opn.FW + (np.arange(opn.FNB) + 0.5) * w
    agg = 400
    fy = f.reshape(-1, agg).sum(1)
    fxx = fx.reshape(-1, agg).mean(1)
    ax[1].bar(fxx, fy, width=w * agg, color=BLUE)
    ax[1].axvline(2, color=RED, lw=1)
    ax[1].set_xlabel("σ(n)/n  (zoom 1.99 to 2.01, bins 4e-5)")
    ax[1].set_title("Zoom on 2: spiky, not smooth")
    ax[1].set_xticks([1.99, 1.995, 2.0, 2.005, 2.01])
    _wm(fig)
    fig.savefig(os.path.join(out, "o01_abundancy.png"))
    plt.close(fig)

    if mech:
        fig_mech(R, mech, out)

    # o02 local density vs window
    fig, ax = plt.subplots(figsize=(6.5, 4))
    cols = [GREY, GREEN, ORANGE, BLUE, RED, "#6b4fbb"]
    for i, (X, row) in enumerate(sorted(R["OP4_local_density"].items(), key=lambda t: int(t[0]))[-6:]):
        e = np.array([r["eps"] for r in row])
        dd = np.array([r["density"] for r in row])
        c = np.array([r["count"] for r in row])
        err = dd / np.sqrt(np.maximum(c, 1))
        ax.errorbar(e, dd, yerr=err, marker="o", ms=3, lw=1, color=cols[i % 6], label=f"n ≤ {int(X):.0e}", capsize=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("window half-width ε around σ(n)/n = 2")
    ax.set_ylabel("share of odd n in window / (2ε)")
    ax.set_title("OP4: a smooth density would give flat lines")
    ax.legend(fontsize=7)
    _wm(fig)
    fig.savefig(os.path.join(out, "o02_local_density.png"))
    plt.close(fig)

    # o03 near-miss counts observed vs heuristic
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for K, col in [("10", GREEN), ("100", ORANGE), ("1000", BLUE)]:
        row = R["OP4_near_counts"][K]
        X = sorted(int(k) for k in row)
        ax.plot(X, [row[str(x)]["obs"] for x in X], "o-", color=col, label=f"observed, |σ(n)−2n| ≤ {K}")
        ax.plot(X, [row[str(x)]["pred"] for x in X], "--", color=col, alpha=0.7, label=f"smooth heuristic, K={K}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(0.5, None)
    ax.set_xlabel("search limit X (odd n ≤ X)")
    ax.set_ylabel("how many odd near-misses")
    ax.set_title("OP4: near-misses vs the 'smooth density' heuristic")
    ax.legend(fontsize=7)
    _wm(fig)
    fig.savefig(os.path.join(out, "o03_near_vs_heuristic.png"))
    plt.close(fig)

    # o04 Toth set S growth
    fig, ax = plt.subplots(figsize=(6.5, 4))
    toth = odd["toth"]
    ns = np.array([n for n, _ in toth], float)
    ax.step(ns, np.arange(1, len(ns) + 1), where="post", color=BLUE, label="members of S (Tóth), all")
    ev = np.array([n for n, x in toth if x % 2 == 0], float)
    ax.step(ev, np.arange(1, len(ev) + 1), where="post", color=ORANGE, lw=0.8, label="members with x even (spoof D even)")
    for n, x in R["OP2_oddx_members"]:
        ax.scatter([max(n, 1)], [1], color=RED, zorder=5)
    a, b = R["S_fit_a_log_plus_b"]
    xx = np.logspace(3, math.log10(N), 50)
    ax.plot(xx, a * np.log(xx) + b, "--", color=GREY, label=f"fit {a:.1f}·ln X {b:+.0f}")
    for X, v in TOTH.items():
        if X <= N:
            ax.scatter([X], [v], marker="x", color="k", zorder=6)
    ax.set_xscale("log")
    ax.set_xlabel("n")
    ax.set_ylabel("count of S up to n")
    ax.set_title("OP1: Tóth's set S (x marks = Tóth's published counts)")
    ax.legend(fontsize=7)
    _wm(fig)
    fig.savefig(os.path.join(out, "o04_toth_S.png"))
    plt.close(fig)

    # o05 odd squares: relative closeness records
    fig, ax = plt.subplots(figsize=(6.5, 4))
    rr = R["square_closest_by_decade"]
    ax.loglog([r["s"] ** 2 for r in rr], [r["rel"] for r in rr], "o-", color=BLUE, ms=3,
              label="closest odd square to σ(n)/n = 2, per decade")
    for hh in R["OP3_square_hits"]:
        if hh["s"] > 1:
            ax.scatter([hh["n"]], [hh["d"] / hh["n"]], color=RED, zorder=5,
                       label=f"Descartes: n = 3003², x = {hh['x']}")
    xx = np.logspace(2, math.log10(R["max_square"]), 50)
    ax.loglog(xx, 1 / np.sqrt(xx), ":", color=GREY, label="n^(−1/2)")
    ax.set_xlabel(f"odd square n = s² (all up to {R['max_square']:.2e})")
    ax.set_ylabel("|σ(n)/n − 2|")
    ax.set_title("OP3: odd squares, the only place an odd spoof x can live")
    ax.legend(fontsize=7)
    _wm(fig)
    fig.savefig(os.path.join(out, "o05_squares.png"))
    plt.close(fig)

    # o06 excess residues mod 12
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    m12 = R["near_excess_mod12"]
    ax.bar(range(12), [m12[str(r)] for r in range(12)], color=[BLUE if m12[str(r)] else RED for r in range(12)])
    ax.set_xticks(range(12))
    ax.set_xlabel("(σ(n) − 2n) mod 12, odd n with |σ(n) − 2n| ≤ 2000")
    ax.set_ylabel("count")
    ax.set_title("Which excesses odd numbers can have near 2")
    _wm(fig)
    fig.savefig(os.path.join(out, "o06_excess_mod12.png"))
    plt.close(fig)


def fig_mech(R, mech, out):
    plt = _plt()
    sing = [r for r in mech if r["single"] and r["d_m"] > 0]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    xs = np.array([r["x_m"] for r in sing])
    ps = np.array([r["p"] for r in sing])
    dm = np.array([r["d_m"] for r in sing])
    sc = ax.scatter(xs, np.abs(ps - xs) + 1e-3, c=np.log10(dm), s=6, cmap="viridis")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("x(m) = σ(m)/d(m): where the 'missing prime' would have to be")
    ax.set_ylabel("|p − x(m)|, p = the real largest prime")
    ax.set_title("Near-misses n = m·p are Descartes spoofs with the wrong prime")
    cb = fig.colorbar(sc)
    cb.set_label("log10 d(m) (deficiency of the skeleton m)")
    _wm(fig)
    fig.savefig(os.path.join(out, "o07_mechanism.png"))
    plt.close(fig)


def fig_constraints(R, cons, out):
    """Where the near-misses sit relative to proven necessary conditions on an OPN."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.5, 4))
    om = np.array([c["omega"] for c in cons]) + np.random.default_rng(0).uniform(-0.15, 0.15, len(cons))
    P = np.array([c["P"] for c in cons], float)
    eu = np.array([c["euler"] for c in cons])
    ax.scatter(om[~eu], P[~eu], s=6, color=BLUE, label="near-miss, not of Euler's form")
    ax.scatter(om[eu], P[eu], s=10, color=ORANGE, label="near-miss of Euler's form p^a m^2")
    ax.axvspan(9, 13, color=GREEN, alpha=0.12)
    ax.axhline(1e8, color=RED, lw=1)
    ax.text(9.1, 3e8, "an odd perfect number must lie up here:\n>= 9 distinct primes (Nielsen 2007)\nlargest prime > 10^8 (Goto-Ohno 2008)",
            fontsize=7, color="#333", va="bottom")
    ax.set_yscale("log")
    ax.set_xlim(0.5, 13)
    ax.set_ylim(1, 1e11)
    ax.set_xlabel("number of distinct prime factors ω(n)")
    ax.set_ylabel("largest prime factor")
    ax.set_title("Near-misses vs the proven shape of an odd perfect number")
    ax.legend(fontsize=7, loc="upper left")
    _wm(fig)
    fig.savefig(os.path.join(out, "o08_constraints.png"))
    plt.close(fig)


def run(out, quick=False, log=print):
    t = time.time()
    N = 10 ** 7 if quick else 10 ** 10
    S = 10 ** 5 if quick else 15 * 10 ** 8
    log(f"odd squares s <= {S:.1e} (n <= {S * S:.2e})")
    sq = opn.square_pass(S, log=log)
    log(f"odd n <= {N:.1e}")
    odd = opn.odd_pass(N, log=log)
    R = analyse(odd, sq, out, log=log)
    log(f"done in {time.time() - t:.0f} s; OP1 {R['OP1_pass']} OP2 {R['OP2_pass']} OP3 {R['OP3_pass']} "
        f"OP6 {R['OP6_pass']} OP7 {R['OP7_pass_no_odd']}")
    return R

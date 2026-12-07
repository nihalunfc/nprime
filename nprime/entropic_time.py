"""Study T1b: emergence of entropy-based time (Nihal Sulaiman; model first formulated about 2021).

The cavity model: one particle in a closed, static cavity with x + 1 allowed
places. Each unit of time it jumps to one of the other x places with
probability 1/x. After n jumps there are W = x^n equally likely histories, so
Boltzmann's formula gives S = k ln W = k n ln x = C n with C = k ln x: entropy
grows in proportion to the number of time units.

``nprime etime --out DIR`` runs four experiments (about 40 s):

* ET1 path entropy vs state entropy: the cavity model (complete graph) and a
       3D cavity with nearest-neighbour moves. Path (history) entropy grows
       linearly forever (the Kolmogorov-Sinai / entropy rate); the entropy of
       where the particle *is* saturates after a few steps.
* ET2 an entropy clock: reading elapsed time from (a) the spread of 10,000
       particles, (b) a record of one particle's path. (a) stops working at
       saturation; (b) works forever but its memory grows by log2 x bits per tick.
* ET3 when time gets a direction: a walk with forward bias p. Path entropy
       grows either way, but forward and backward films are distinguishable
       only if entropy is produced, sigma = (2p - 1) ln(p / (1 - p)) per step.
* ET4 the entropy cost of a tick: a stochastic clock (biased ring of d
       states). Its accuracy obeys the thermodynamic uncertainty relation,
       accuracy <= (entropy produced per tick) / 2k (Barato-Seifert 2015,
       first-passage form Gingrich-Horowitz 2017), as measured by Pearson et al. 2021.
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np

from .explained import _plt, _finish, _note, INK, MUTED, FAINT, BLUE, ORANGE, AQUA, RED
from .arrow import _tag, _H


# --------------------------------------------------------------- models
def complete_graph(x):
    n = x + 1
    P = np.full((n, n), 1.0 / x)
    np.fill_diagonal(P, 0.0)
    return P


def cavity(L):
    idx = np.arange(L ** 3).reshape(L, L, L)
    P = np.zeros((L ** 3, L ** 3))
    for (i, j, k), s in np.ndenumerate(idx):
        nb = [idx[a, b, c] for a, b, c in ((i + 1, j, k), (i - 1, j, k), (i, j + 1, k), (i, j - 1, k), (i, j, k + 1), (i, j, k - 1))
              if 0 <= a < L and 0 <= b < L and 0 <= c < L]
        P[s, nb] = 1.0 / len(nb)
    return P


def entropies(P, start, n):
    """Exact state entropy H(X_t) and path entropy H(X_0..X_t) (nats) for t = 0..n."""
    lnp = np.where(P > 0, np.log(np.where(P > 0, P, 1)), 0.0)
    rate = -(P * lnp).sum(1)                      # entropy of the next step from each site
    p = np.zeros(P.shape[0]); p[start] = 1.0
    Ss, Sp = [0.0], [0.0]
    for _ in range(n):
        Sp.append(Sp[-1] + float(p @ rate))
        p = p @ P
        Ss.append(_H(p))
    return np.array(Ss), np.array(Sp)


def mc_path_entropy(P, start, n, runs=4000, seed=0):
    """-mean log-probability of sampled histories (the definition, by sampling)."""
    rng = np.random.default_rng(seed)
    cum = np.cumsum(P, 1)
    s = np.full(runs, start)
    lp = np.zeros(runs)
    out = [0.0]
    for _ in range(n):
        r = rng.random(runs)
        nxt = (cum[s] < r[:, None]).sum(1)
        lp += np.log(P[s, nxt])
        s = nxt
        out.append(float(-lp.mean()))
    return np.array(out)


def et1(x=26, L=8, n=200):
    Pg = complete_graph(x)
    Sg, Pgp = entropies(Pg, 0, n)
    Pc = cavity(L)
    Sc, Pcp = entropies(Pc, 0, n)
    mc = mc_path_entropy(Pc, 0, n)
    tail = np.arange(n // 2, n + 1)
    rate_c = float(np.polyfit(tail, Pcp[tail], 1)[0])
    w = np.count_nonzero(Pc, 1).astype(float)
    s_eq = _H(w / w.sum())
    return dict(x=x, cavity_L=L, steps=n, cavity_state_entropy_equilibrium=round(s_eq, 4),
                model_path_rate_nats=round(float(Pgp[-1] / n), 6), ln_x=round(math.log(x), 6),
                model_state_entropy_after_1=round(float(Sg[1]), 6), model_state_entropy_max=round(math.log(x + 1), 6),
                cavity_path_rate_nats=round(rate_c, 4), cavity_state_entropy_final=round(float(Sc[-1]), 4),
                cavity_state_entropy_max=round(3 * math.log(L), 4),
                mc_vs_exact_path_entropy_max_rel=round(float(np.max(np.abs(mc[1:] - Pcp[1:]) / Pcp[1:])), 4)), \
        dict(Sg=Sg, Pgp=Pgp, Sc=Sc, Pcp=Pcp, mc=mc, n=n, x=x, L=L)


def fig_et1(path, D, R):
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(16, 7.2), dpi=100)
    t = np.arange(D["n"] + 1)
    for ax, (S, Pp, name) in zip(axs, ((D["Sg"], D["Pgp"], f"The cavity model: x = {D['x']} other places"),
                                      (D["Sc"], D["Pcp"], f"3D cavity {D['L']}×{D['L']}×{D['L']}, moves to neighbours only"))):
        ax.plot(t, Pp, color=ORANGE, lw=2.6, label="entropy of the history (path)  S = k ln W")
        ax.plot(t, S, color=BLUE, lw=2.6, label="entropy of where the particle is now (state)")
        if ax is axs[1]:
            ax.plot(t[::10], D["mc"][::10], "o", color=INK, ms=4, label="path entropy from 4,000 sampled histories")
        ax.set_xlabel("time (number of jumps n)"); ax.set_ylabel("entropy (units of k)")
        ax.set_title(name, fontsize=14.5)
        ax.legend(fontsize=10.5, loc="upper left")
    top = D["Pgp"][-1]
    _note(axs[0], f"slope = ln x = {R['ln_x']:.3f}:  S = C n", (150, D["Pgp"][150]), (95, 0.42 * top), color=ORANGE)
    _note(axs[0], f"stuck near ln(x+1) = {R['model_state_entropy_max']:.2f} after 1 jump", (190, D["Sg"][190]), (70, 0.14 * top), color=BLUE)
    tp = D["Pcp"][-1]
    _note(axs[1], f"levels off at {R['cavity_state_entropy_final']:.2f} (equilibrium {R['cavity_state_entropy_equilibrium']:.2f} − ln 2:\n"
          "each step reaches only half the sites)", (185, D["Sc"][185]), (62, 0.13 * tp), color=BLUE, fontsize=11)
    _tag(axs[0], "Proven"); _tag(axs[1], "Proven")
    fig.suptitle("ET1 · S = C n: the entropy of the history grows forever; the entropy of the state levels off",
                 x=0.02, ha="left", fontsize=17, fontweight="bold", color=INK)
    fig.subplots_adjust(top=0.8, wspace=0.22)
    return _finish(fig, path)


# --------------------------------------------------------------- ET2 clock
def et2(L=8, walkers=10_000, n=300, repeats=12, seed=1):
    Pc = cavity(L)
    S_exact, _ = entropies(Pc, 0, n)
    rng = np.random.default_rng(seed)
    cum = np.cumsum(Pc, 1)
    check = [5, 10, 20, 40, 80, 150, 300]
    est = {c: [] for c in check}
    for r in range(repeats):
        s = np.zeros(walkers, int)
        for t in range(1, n + 1):
            u = rng.random(walkers)
            s = (cum[s] < u[:, None]).sum(1)
            if t in est:
                Sm = _H(np.bincount(s, minlength=L ** 3) / walkers)
                # invert the exact (monotone, until saturation) curve: first t whose entropy reaches Sm
                k = int(np.searchsorted(np.maximum.accumulate(S_exact), Sm))
                est[t].append(min(k, n))
    rows = [dict(true=c, spread_clock_mean=round(float(np.mean(v)), 1), spread_clock_sd=round(float(np.std(v)), 1))
            for c, v in est.items()]
    return dict(walkers=walkers, repeats=repeats, rows=rows,
                record_bits_per_tick_x26=round(math.log2(26), 4),
                landauer_J_per_tick_300K=float(f"{1.380649e-23 * 300 * math.log(26):.3e}")), dict(est=est, n=n)


def fig_et2(path, D, R):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(14, 7.6), dpi=100)
    ts = np.array(list(D["est"]))
    m = np.array([np.mean(D["est"][t]) for t in ts]); sd = np.array([np.std(D["est"][t]) for t in ts])
    ax.plot([0, D["n"]], [0, D["n"]], color=AQUA, lw=2.4, label="clock B: count the recorded jumps of one particle (exact, any time)")
    ax.errorbar(ts, m, yerr=sd, fmt="o", color=BLUE, ms=8, capsize=5, lw=2,
                label="clock A: read time from how spread out 10,000 particles are")
    ax.set_xlabel("true time (jumps)"); ax.set_ylabel("time read by the clock")
    ax.set_title("A spread-based clock stops when entropy saturates; a record-based clock never stops")
    ax.legend(fontsize=11.5, loc="upper left")
    ax.text(0.98, 0.05, f"clock B's price: log₂ x bits of memory per tick ({R['record_bits_per_tick_x26']} bits for x = 26),\n"
            "and erasing them later costs at least kT ln 2 per bit (Landauer)", transform=ax.transAxes, ha="right",
            color=MUTED, fontsize=11)
    _tag(ax, "Established physics")
    fig.suptitle("ET2 · Two entropy clocks for a cavity universe", x=0.02, ha="left", fontsize=18, fontweight="bold", color=INK)
    fig.subplots_adjust(top=0.8)
    return _finish(fig, path)


# --------------------------------------------------------------- ET3 arrow
def et3():
    from math import comb
    ps = [0.5, 0.51, 0.55, 0.7]
    ns = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]
    acc = {}
    for p in ps:
        row = []
        for n in ns:
            # decide "forward" if more forward than backward steps; ties are a coin toss
            k = np.arange(n + 1)
            lg = np.array([math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) for i in k])
            pk = np.exp(lg + k * math.log(p) + (n - k) * math.log(1 - p))
            a = pk[2 * k > n].sum() + 0.5 * pk[2 * k == n].sum()
            row.append(float(a))
        acc[p] = row
    sigma = {p: (2 * p - 1) * math.log(p / (1 - p)) for p in ps}
    return dict(bias=ps, steps=ns, accuracy={str(p): [round(a, 4) for a in acc[p]] for p in ps},
                entropy_production_per_step={str(p): round(s, 6) for p, s in sigma.items()},
                path_entropy_per_step={str(p): round(-(p * math.log(p) + (1 - p) * math.log(1 - p)), 6) for p in ps}), \
        dict(acc=acc, ns=ns, sigma=sigma)


def fig_et3(path, D, R):
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(16, 7.2), dpi=100)
    cols = {0.5: MUTED, 0.51: BLUE, 0.55: ORANGE, 0.7: AQUA}
    for p, a in D["acc"].items():
        lab = f"p = {p}: σ = {D['sigma'][p]:.4f} k per step" if p != 0.5 else "p = 0.5 (uniform jumps): σ = 0"
        axs[0].semilogx(D["ns"], a, "o-", color=cols[p], lw=2, ms=5, label=lab)
        if p != 0.5:
            axs[1].semilogx(np.array(D["ns"]) * D["sigma"][p], a, "o-", color=cols[p], lw=2, ms=5, label=f"p = {p}")
    axs[0].axhline(0.5, color=FAINT, lw=1)
    axs[0].set_xlabel("length of the film (steps)"); axs[0].set_ylabel("chance of telling forward from backward")
    axs[0].set_title("Path entropy alone gives no direction", fontsize=15)
    axs[0].legend(fontsize=10.5, loc="upper left")
    axs[1].set_xlabel("total entropy produced  n·σ  (units of k)"); axs[1].set_ylabel("chance of telling forward from backward")
    axs[1].set_title("Direction appears as entropy is produced", fontsize=15)
    axs[1].legend(fontsize=11, loc="upper left")
    _tag(axs[0], "Proven"); _tag(axs[1], "Proven")
    fig.suptitle("ET3 · Counting time is not the same as giving it a direction", x=0.02, ha="left", fontsize=18,
                 fontweight="bold", color=INK)
    fig.subplots_adjust(top=0.8, wspace=0.25)
    return _finish(fig, path)


# --------------------------------------------------------------- ET4 clock cost
def et4(runs=20_000, seed=2):
    rng = np.random.default_rng(seed)
    rows = []
    for d in (1, 3, 10):
        for ratio in (1.5, 3, 10, 30, 100):
            a, b = ratio, 1.0
            pos = np.zeros(runs, int); tt = np.zeros(runs); done = np.zeros(runs, bool)
            while not done.all():
                m = ~done
                k = m.sum()
                tt[m] += rng.exponential(1 / (a + b), k)
                pos[m] += np.where(rng.random(k) < a / (a + b), 1, -1)
                done |= pos >= d
            acc = tt.mean() ** 2 / tt.var()
            rows.append(dict(states=d, rate_ratio=ratio, accuracy_sim=round(float(acc), 4),
                             accuracy_exact=round(d * (a - b) / (a + b), 4),
                             entropy_per_tick=round(d * math.log(a / b), 4),
                             bound=round(d * math.log(a / b) / 2, 4)))
    return dict(runs=runs, rows=rows, all_below_bound=all(r["accuracy_sim"] <= r["bound"] * 1.03 for r in rows)), rows


def fig_et4(path, rows):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(14, 7.6), dpi=100)
    x = np.linspace(0.1, 60, 200)
    ax.plot(x, x / 2, color=RED, lw=2, ls="--", label="limit: accuracy ≤ entropy per tick ÷ 2")
    cols = {1: BLUE, 3: ORANGE, 10: AQUA}
    for d in (1, 3, 10):
        r = [q for q in rows if q["states"] == d]
        ax.plot([q["entropy_per_tick"] for q in r], [q["accuracy_sim"] for q in r], "o", color=cols[d], ms=9,
                label=f"simulated clock with {d} internal state{'s' if d > 1 else ''}")
        ax.plot([q["entropy_per_tick"] for q in r], [q["accuracy_exact"] for q in r], "-", color=cols[d], lw=1.2)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("entropy produced per tick (units of k)"); ax.set_ylabel("accuracy = (mean tick time / spread)²")
    ax.set_title("Every tick costs entropy; better clocks cost more (and need more parts)")
    ax.legend(fontsize=11.5, loc="upper left")
    _tag(ax, "Established physics")
    fig.suptitle("ET4 · Time-keeping has an entropy price (thermodynamic uncertainty relation)", x=0.02, ha="left",
                 fontsize=18, fontweight="bold", color=INK)
    fig.subplots_adjust(top=0.8)
    return _finish(fig, path)


def run(out="etime", log=print):
    t0 = time.perf_counter()
    os.makedirs(out, exist_ok=True)
    J = lambda n: os.path.join(out, n)
    R = {}
    log("ET1"); R["ET1_path_vs_state"], D1 = et1(); fig_et1(J("et01_path_vs_state.jpg"), D1, R["ET1_path_vs_state"])
    log("ET2"); R["ET2_clocks"], D2 = et2(); fig_et2(J("et02_entropy_clocks.jpg"), D2, R["ET2_clocks"])
    log("ET3"); R["ET3_arrow"], D3 = et3(); fig_et3(J("et03_arrow.jpg"), D3, R["ET3_arrow"])
    log("ET4"); R["ET4_clock_cost"], rows = et4(); fig_et4(J("et04_clock_cost.jpg"), rows)
    R["development"] = run_dev(out, log=log)
    from .entropic_next import run_next
    R["next_steps"] = run_next(out, log=log)
    R["generated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    R["seconds"] = round(time.perf_counter() - t0, 1)
    with open(J("results.json"), "w", encoding="utf-8") as f:
        json.dump(R, f, ensure_ascii=False, indent=1, default=float)
    return R


# =============================================================== development (D1-D6)
def _stationary(P):
    w, v = np.linalg.eig(P.T)
    pi = np.real(v[:, np.argmin(np.abs(w - 1))])
    return pi / pi.sum()


def _rate(P):
    pi = _stationary(P)
    lnp = np.where(P > 0, np.log(np.where(P > 0, P, 1)), 0.0)
    return float(-(pi[:, None] * P * lnp).sum()), pi


def d1_no_clock(L=6, lam=1.0, histories=400, nmax=20_000, seed=3):
    """Jumps at random moments (Poisson, rate lam). Inhabitants see only the sequence of places.
    Entropic time tau = -ln P(sequence) / h, where h is the entropy rate of the cavity."""
    rng = np.random.default_rng(seed)
    P = cavity(L)
    h, pi = _rate(P)
    cum = np.cumsum(P, 1)
    lnP = np.where(P > 0, np.log(np.where(P > 0, P, 1)), -np.inf)
    start = rng.choice(len(pi), histories, p=pi)
    s = start.copy()
    ll = np.zeros(histories)
    checkpoints = np.unique(np.round(np.logspace(1, math.log10(nmax), 25)).astype(int))
    tau_true, tcoord = {}, {}
    T = np.zeros(histories)
    for n in range(1, nmax + 1):
        u = rng.random(histories)
        nxt = (cum[s] < u[:, None]).sum(1)
        ll += lnP[s, nxt]
        T += rng.exponential(1 / lam, histories)
        s = nxt
        if n in checkpoints:
            tau_true[n] = -ll / h
            tcoord[n] = T.copy()
    rows = []
    for n in checkpoints:
        rows.append(dict(n=int(n), rel_sd_tau=float(np.std(tau_true[n] / n)),
                         mean_tau_over_n=float(np.mean(tau_true[n] / n)),
                         rel_sd_coord=float(np.std(tcoord[n] * lam / n))))
    # CLT prediction for the spread of -ln P / n: sqrt(var_rate / n), var_rate estimated from the last checkpoint
    nl = checkpoints[-1]
    var_rate = float(np.var(tau_true[nl] * h) / nl)
    return dict(cavity_L=L, entropy_rate=round(h, 6), histories=histories,
                rows=[{k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()} for r in rows],
                clt_variance_per_jump=round(var_rate, 5)), dict(rows=rows, var_rate=var_rate, h=h,
                                                               sample=(tau_true[nl][:300], tcoord[nl][:300] * lam, nl))


def fig_d1(path, D, R):
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(16, 7.2), dpi=100)
    n = np.array([r["n"] for r in D["rows"]])
    ax = axs[0]
    ax.loglog(n, [r["rel_sd_tau"] for r in D["rows"]], "o", color=ORANGE, ms=7, label="entropic time from the history alone")
    ax.loglog(n, [r["rel_sd_coord"] for r in D["rows"]], "^", color=BLUE, ms=6, label="an outside clock (if one existed)")
    ax.loglog(n, np.sqrt(D["var_rate"] / n) / D["h"], color=INK, lw=1.4, ls="--", label="theory: spread ∝ 1/√n")
    ax.set_xlabel("number of events n"); ax.set_ylabel("relative spread between histories")
    ax.set_title("Entropic time becomes sharp as events accumulate", fontsize=14.5)
    ax.legend(fontsize=10.3, loc="lower left")
    _tag(ax, "Proven")
    ax = axs[1]
    tau, t, nl = D["sample"]
    bins = np.linspace(0.97, 1.03, 61)
    ax.hist(tau / nl, bins=bins, color=ORANGE, alpha=0.85, label=f"entropic time ÷ events (spread {np.std(tau / nl):.2%})")
    ax.hist(t / nl, bins=bins, histtype="step", lw=2, color=BLUE, label=f"outside clock ÷ events (spread {np.std(t / nl):.2%})")
    ax.set_xlabel(f"clock reading ÷ number of events, after {nl:,} events"); ax.set_ylabel("histories")
    ax.set_title("The entropy clock is the tighter clock", fontsize=14.5)
    ax.legend(fontsize=10.5, loc="upper left")
    _tag(ax, "Proven")
    fig.suptitle("D1 · Time without a background clock: events at random moments, time read from entropy alone",
                 x=0.02, ha="left", fontsize=17, fontweight="bold", color=INK)
    fig.subplots_adjust(top=0.8, wspace=0.25)
    return _finish(fig, path)


def d2_direction(x=8, drives=(0.0, 0.05, 0.1, 0.2), n=400, histories=100_000, seed=4):
    """A cavity of x+1 places on a ring with a circulating drive: jump to the next place with extra
    weight (1+e), to the previous with (1-e), others weight 1. History entropy rate h and entropy
    production sigma are computed exactly; the log-ratio of forward to time-reversed probability of
    single histories is simulated, and the fluctuation theorem P(-a)/P(a) = e^-a checked."""
    rng = np.random.default_rng(seed)
    out, sims = [], {}
    m = x + 1
    for e in drives:
        P = np.ones((m, m))
        np.fill_diagonal(P, 0)
        for i in range(m):
            P[i, (i + 1) % m] = 1 + e
            P[i, (i - 1) % m] = 1 - e
        P /= P.sum(1, keepdims=True)
        h, pi = _rate(P)
        with np.errstate(divide="ignore", invalid="ignore"):
            R_ = np.where(P > 0, np.log(np.where(P > 0, P, 1) / np.where(P.T > 0, P.T, 1)), 0.0)
        sigma = float((pi[:, None] * P * R_).sum())
        cum = np.cumsum(P, 1)
        s = rng.choice(m, histories, p=pi)
        A = np.zeros(histories)
        for _ in range(n):
            u = rng.random(histories)
            nx = (cum[s] < u[:, None]).sum(1)
            A += R_[s, nx]
            s = nx
        sims[e] = A
        ft = None
        if e > 0:
            a0 = math.log((1 + e) / (1 - e))       # the log-ratio moves in steps of a0
            k = np.round(A / a0).astype(int)
            ks = np.arange(1, k.max() + 1)
            cp = np.array([(k == q).sum() for q in ks]); cm = np.array([(k == -q).sum() for q in ks])
            ok = (cp > 30) & (cm > 30)
            wts = 1 / np.sqrt(1 / np.maximum(cp, 1) + 1 / np.maximum(cm, 1))   # inverse standard error of each log-ratio
            ft = float(np.polyfit(ks[ok] * a0, np.log(cp[ok] / cm[ok]), 1, w=wts[ok])[0]) if ok.sum() > 2 else None
            sims[(e, "ft")] = (ks[ok] * a0, np.log(cp[ok] / cm[ok]))
        out.append(dict(drive=e, history_entropy_rate=round(h, 5), ln_x=round(math.log(x), 5),
                        entropy_production=round(sigma, 6), mean_log_ratio=round(float(A.mean()), 4),
                        expected=round(sigma * n, 4), frac_backward_looking=round(float((A < 0).mean()), 4),
                        fluctuation_theorem_slope=None if ft is None else round(ft, 3)))
    return dict(x=x, steps=n, histories=histories, rows=out), dict(sims=sims, rows=out, n=n)


def fig_d2(path, D, R):
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(16, 7.2), dpi=100)
    cols = [MUTED, BLUE, ORANGE, AQUA]
    for c, r in zip(cols, D["rows"]):
        A = D["sims"][r["drive"]]
        lab = (f"drive {r['drive']}: h = {r['history_entropy_rate']:.3f}, σ = {r['entropy_production']:.4f};"
               f" {r['frac_backward_looking']:.1%} look backward")
        if r["drive"] == 0:
            axs[0].axvline(0, color=c, lw=3, label=lab.replace("0.0% look backward", "every history is exactly symmetric"))
        else:
            axs[0].hist(A, bins=np.linspace(-8, 16, 97), histtype="step", lw=2, color=c, density=True, label=lab)
    axs[0].set_xlim(-8, 16)
    axs[0].axvline(0, color=INK, lw=1)
    axs[0].set_xlabel(f"ln [P(history) / P(reversed history)] after {D['n']} events"); axs[0].set_ylabel("fraction of histories")
    axs[0].set_title("Same amount of time, different strength of direction", fontsize=14.5)
    axs[0].legend(fontsize=9.6, loc="upper right")
    _tag(axs[0], "Proven")
    ax = axs[1]
    for e, c in ((0.05, BLUE), (0.1, ORANGE), (0.2, AQUA)):
        xa, ya = D["sims"][(e, "ft")]
        ax.plot(xa, ya, "o", color=c, ms=7, label=f"drive {e}")
    ax.plot([0, 8], [0, 8], color=INK, ls="--", lw=1.2)
    ax.legend(fontsize=11, loc="upper left")
    ax.set_xlabel("log-ratio a"); ax.set_ylabel("ln [ P(a) / P(−a) ]")
    ax.set_title(f"Fluctuation theorem: slopes {', '.join(str(q['fluctuation_theorem_slope']) for q in D['rows'] if q['drive'] > 0)} (theory 1)", fontsize=13.5)
    _tag(ax, "Proven")
    fig.suptitle("D2 · The direction of time: a gently driven cavity. History entropy counts time; entropy production orients it",
                 x=0.02, ha="left", fontsize=16.5, fontweight="bold", color=INK)
    fig.subplots_adjust(top=0.8, wspace=0.25)
    return _finish(fig, path)


def d3_chaos(points=400_000, grid=256, steps=14, seed=5):
    """Deterministic universes: baker's maps with m strips (KS entropy = ln m) and two cat maps
    (KS = ln((3+sqrt5)/2) and ln(2+sqrt3)). A small blob of initial conditions; the coarse-grained entropy grows
    at the KS rate (Latora-Baranger 1999) until it saturates at ln(grid^2)."""
    rng = np.random.default_rng(seed)
    res, curves = [], {}

    def coarse(xy):
        i = np.clip((xy[:, 0] * grid).astype(int), 0, grid - 1) * grid + np.clip((xy[:, 1] * grid).astype(int), 0, grid - 1)
        return _H(np.bincount(i, minlength=grid * grid) / len(i))
    maps = {}
    for m in (2, 3):
        def baker(xy, m=m):
            x, y = xy[:, 0], xy[:, 1]
            k = np.minimum((x * m).astype(int), m - 1)
            return np.stack([x * m - k, (y + k) / m], 1)
        maps[f"baker map, {m} strips"] = (baker, math.log(m))

    def cat(xy):
        x, y = xy[:, 0], xy[:, 1]
        return np.stack([(2 * x + y) % 1.0, (x + y) % 1.0], 1)
    maps["cat map [[2,1],[1,1]]"] = (cat, math.log((3 + math.sqrt(5)) / 2))

    def cat2(xy):
        x, y = xy[:, 0], xy[:, 1]
        return np.stack([(3 * x + 2 * y) % 1.0, (x + y) % 1.0], 1)
    maps["cat map [[3,2],[1,1]]"] = (cat2, math.log(2 + math.sqrt(3)))
    for name, (f, ks) in maps.items():
        xy = 0.4 + 1e-4 * rng.random((points, 2))
        S = [coarse(xy)]
        for _ in range(steps):
            xy = f(xy)
            S.append(coarse(xy))
        S = np.array(S)
        # slope over the linear stretch: entropy between 1.5 and 0.75 * max
        top = math.log(grid * grid)
        idx = np.where((S > S[0] + 1.0) & (S < 0.75 * top))[0]
        slope = float(np.polyfit(idx, S[idx], 1)[0]) if len(idx) >= 2 else float("nan")
        curves[name] = S
        res.append(dict(map=name, ks_entropy=round(ks, 4), measured_growth=round(slope, 4)))
    return dict(points=points, grid=grid, rows=res), dict(curves=curves, rows=res, top=math.log(grid * grid))


def fig_d3(path, D, R):
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(16, 7.2), dpi=100)
    cols = [AQUA, BLUE, ORANGE, RED]
    for c, (name, S) in zip(cols, D["curves"].items()):
        axs[0].plot(S, "o-", color=c, lw=2, ms=4, label=name)
    axs[0].axhline(D["top"], color=MUTED, ls="--", lw=1)
    axs[0].set_xlabel("time steps"); axs[0].set_ylabel("coarse-grained entropy (units of k)")
    axs[0].set_title("A tiny blob spreads: entropy grows linearly, then saturates", fontsize=14.5)
    axs[0].legend(fontsize=11, loc="lower right")
    _tag(axs[0], "Established physics")
    ax = axs[1]
    ks = [r["ks_entropy"] for r in D["rows"]]; me = [r["measured_growth"] for r in D["rows"]]
    for c, r in zip(cols, D["rows"]):
        ax.plot(r["ks_entropy"], r["measured_growth"], "o", color=c, ms=11, label=r["map"])
    ax.plot([0.5, 1.4], [0.5, 1.4], color=INK, ls="--", lw=1.2)
    ax.set_xlabel("Kolmogorov–Sinai entropy (theory)"); ax.set_ylabel("measured entropy growth per step")
    ax.set_title("Growth rate = KS entropy: ln x becomes h_KS", fontsize=14.5)
    ax.legend(fontsize=11, loc="upper left")
    _tag(ax, "Established physics")
    fig.suptitle("D3 · Deterministic chaos instead of random jumps: the rate C becomes the Kolmogorov–Sinai entropy",
                 x=0.02, ha="left", fontsize=17, fontweight="bold", color=INK)
    fig.subplots_adjust(top=0.8, wspace=0.25)
    return _finish(fig, path)


def d4_records(L=6, n=200_000, seed=6):
    """Recording the history: the minimum memory per event is the entropy rate (Shannon source coding).
    Compress a real history with an adaptive arithmetic-style bound (empirical conditional entropy)
    and with lzma; Landauer heat to erase the record."""
    import lzma
    rng = np.random.default_rng(seed)
    P = cavity(L)
    h, pi = _rate(P)
    cum = np.cumsum(P, 1)
    s = int(rng.choice(len(pi), p=pi))
    deg = np.count_nonzero(P, 1)
    nbr = [np.nonzero(P[i])[0] for i in range(len(P))]
    moves = np.empty(n, np.uint8)
    for k in range(n):
        j = int((cum[s] < rng.random()).sum())
        moves[k] = int(np.searchsorted(nbr[s], j))   # which neighbour (0..deg-1)
        s = j
    raw_bits = math.log2(L ** 3) * n
    naive_bits = 8 * len(moves.tobytes())
    lz = 8 * len(lzma.compress(moves.tobytes(), preset=9 | lzma.PRESET_EXTREME))
    # ideal adaptive code: sum of log2(deg) of each visited site = -log2 P(history)
    return dict(entropy_rate_bits=round(h / math.log(2), 5), raw_position_bits_per_event=round(math.log2(L ** 3), 4),
                lzma_bits_per_event=round(lz / n, 4), events=n,
                landauer_J_per_event_300K=float(f"{1.380649e-23 * 300 * h:.3e}")), None


def fig_d4(path, R, R6):
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(16, 7.2), dpi=100)
    ax = axs[0]
    labels = ["write the full\\nposition", "general-purpose\\ncompressor (lzma)", "theoretical minimum\\n= entropy rate"]
    labels = [l.replace("\\n", "\n") for l in labels]
    vals = [R["raw_position_bits_per_event"], R["lzma_bits_per_event"], R["entropy_rate_bits"]]
    ax.bar(range(3), vals, color=[MUTED, BLUE, AQUA], width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.1, f"{v:.3f}", ha="center", color=INK, fontsize=13)
    ax.set_xticks(range(3), labels); ax.set_ylabel("bits of memory per event")
    ax.set_title(f"Recording {R['events']:,} events of a 6×6×6 cavity", fontsize=14.5)
    _tag(ax, "Proven")
    ax = axs[1]
    for c, (name, row) in zip([MUTED, ORANGE, AQUA], R6["clocks"].items()):
        ax.plot(row["t"], row["reading"], color=c, lw=2.4, label=name)
    ax.plot([0, R6["t_max"]], [0, R6["t_max"]], color=FAINT, lw=1, ls=":")
    ax.set_xlabel("events that actually happened"); ax.set_ylabel("time the clock can still read")
    ax.set_title("Heat death: which clocks keep running", fontsize=14.5)
    ax.legend(fontsize=10.5, loc="upper left")
    _tag(ax, "Speculative")
    fig.suptitle("D4 · Records cost the entropy rate per event   ·   D6 · without free energy, record clocks stop too",
                 x=0.02, ha="left", fontsize=16.5, fontweight="bold", color=INK)
    fig.subplots_adjust(top=0.8, wspace=0.25)
    return _finish(fig, path)


def d6_heat_death(h_bits=2.4, memory_bits=2000, budget_bits=3000, t_max=3000, sat=400):
    """Three clocks in a universe that reaches equilibrium: (a) a state-entropy clock stops at saturation;
    (b) a record clock with finite memory and no free energy stops when memory is full;
    (c) the same with a free-energy budget that pays Landauer's price for erasing old records."""
    t = np.arange(t_max + 1)
    a = np.minimum(t, sat).astype(float)
    b = np.minimum(t, memory_bits / h_bits)
    c = np.minimum(t, (memory_bits + budget_bits) / h_bits)
    return dict(state_clock_stops_at=sat, record_clock_no_energy_stops_at=round(memory_bits / h_bits, 1),
                record_clock_with_budget_stops_at=round((memory_bits + budget_bits) / h_bits, 1),
                memory_bits=memory_bits, budget_bits=budget_bits, h_bits_per_event=h_bits,
                clocks={"state clock (spread of matter)": dict(t=t, reading=a),
                        f"record clock, {memory_bits} bits, no free energy": dict(t=t, reading=b),
                        f"+ free energy to erase {budget_bits} bits": dict(t=t, reading=c)}, t_max=t_max)


def d5_quantum(n_max=7):
    """Page-Wootters history states for a quantum cavity with x + 1 = 4 places.
    U = C/sqrt(3), C the antisymmetric conference matrix of order 4: every jump goes to one of the
    other 3 places with probability exactly 1/3. Without records the walker has period 2 (U^2 = -1);
    with a record of each position written into a fresh register, every tick is distinguishable."""
    C = np.array([[0, 1, 1, 1], [-1, 0, 1, -1], [-1, -1, 0, 1], [-1, 1, -1, 0]], float)
    U = C / math.sqrt(3)
    rows = []
    for N in range(1, n_max + 1):
        # coherent: system = particle only
        psi = [np.eye(4)[0]]
        for _ in range(N):
            psi.append(U @ psi[-1])
        G = np.array([[np.vdot(a, b) for b in psi] for a in psi]) / (N + 1)
        ev = np.clip(np.linalg.eigvalsh(G), 0, None)
        S_coh = float(-(ev[ev > 1e-12] * np.log(ev[ev > 1e-12])).sum())
        # recorded: particle (4) x N records (5 levels, 4 = blank). Build states explicitly.
        dim = 4 * 5 ** N
        state = np.zeros(dim); state[0 * 5 ** N + int("4" * N, 5)] = 1.0       # particle at 0, all records blank
        states = [state.copy()]
        for k in range(N):
            st = state.reshape([4] + [5] * N)
            st = np.tensordot(U, st, axes=([1], [0]))          # particle jumps
            new = np.zeros_like(st)
            # copy particle position into record k (blank 4 -> position)
            idx_blank = [slice(None)] * (N + 1); idx_blank[k + 1] = 4
            for pos in range(4):
                src = [pos] + [slice(None)] * N; src[k + 1] = 4
                dst = [pos] + [slice(None)] * N; dst[k + 1] = pos
                new[tuple(dst)] += st[tuple(src)]
            state = new.reshape(-1)
            states.append(state.copy())
        G = np.array([[np.vdot(a, b) for b in states] for a in states]) / (N + 1)
        ev = np.clip(np.linalg.eigvalsh(G), 0, None)
        S_rec = float(-(ev[ev > 1e-12] * np.log(ev[ev > 1e-12])).sum())
        # Shannon entropy of the records (as read out at the last tick) = history entropy
        amp = state.reshape([4] + [5] * N)
        prob = (np.abs(amp) ** 2).sum(0).ravel()
        H_rec = _H(prob)
        rows.append(dict(ticks=N, clock_system_entanglement_coherent=round(S_coh, 5),
                         clock_system_entanglement_recorded=round(S_rec, 5), ln_ticks_plus_1=round(math.log(N + 1), 5),
                         record_entropy=round(H_rec, 5), n_ln3=round(N * math.log(3), 5)))
    return dict(places=4, rows=rows, U_squared_is_minus_identity=bool(np.allclose(U @ U, -np.eye(4)))), rows


def fig_d5(path, rows):
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(16, 7.2), dpi=100)
    N = [r["ticks"] for r in rows]
    ax = axs[0]
    ax.plot(N, [r["clock_system_entanglement_recorded"] for r in rows], "o-", color=AQUA, lw=2.2, ms=8, label="each tick leaves a record")
    ax.plot(N, [r["ln_ticks_plus_1"] for r in rows], "--", color=INK, lw=1.2, label="maximum: ln(ticks + 1)")
    ax.plot(N, [r["clock_system_entanglement_coherent"] for r in rows], "s-", color=RED, lw=2, ms=7, label="no records (pure quantum hopping)")
    ax.set_xlabel("number of clock ticks"); ax.set_ylabel("clock–universe entanglement (units of k)")
    ax.set_title("Time exists where ticks are distinguishable", fontsize=14)
    ax.legend(fontsize=10.5, loc="upper left")
    _tag(ax, "Model")
    ax = axs[1]
    ax.plot(N, [r["record_entropy"] for r in rows], "o", color=ORANGE, ms=10, label="entropy of the records (computed)")
    ax.plot(N, [r["n_ln3"] for r in rows], "-", color=INK, lw=1.4, label="S = n ln x with x = 3")
    ax.set_xlabel("number of clock ticks n"); ax.set_ylabel("entropy (units of k)")
    ax.set_title("Records reproduce S = C n", fontsize=14)
    ax.legend(fontsize=11, loc="upper left")
    _tag(ax, "Proven")
    fig.suptitle("D5 · Quantum version (Page–Wootters history state, 4-place cavity)", x=0.02, ha="left",
                 fontsize=18, fontweight="bold", color=INK)
    fig.subplots_adjust(top=0.8, wspace=0.25)
    return _finish(fig, path)


def run_dev(out="etime", log=print):
    t0 = time.perf_counter()
    J = lambda n: os.path.join(out, n)
    R = {}
    log("D1"); R["D1_no_background_clock"], A = d1_no_clock(); fig_d1(J("et05_no_clock.jpg"), A, R["D1_no_background_clock"])
    log("D2"); R["D2_direction"], B = d2_direction(); fig_d2(J("et06_direction.jpg"), B, R["D2_direction"])
    log("D3"); R["D3_chaos"], Cc = d3_chaos(); fig_d3(J("et07_chaos.jpg"), Cc, R["D3_chaos"])
    log("D4"); R["D4_records"], _ = d4_records()
    H6 = d6_heat_death()
    R["D6_heat_death"] = {k: v for k, v in H6.items() if k not in ("clocks", "t_max")}
    fig_d4(J("et08_records_heat_death.jpg"), R["D4_records"], H6)
    log("D5"); R["D5_quantum"], rows = d5_quantum(); fig_d5(J("et09_quantum.jpg"), rows)
    R["seconds"] = round(time.perf_counter() - t0, 1)
    return R

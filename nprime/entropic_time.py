"""Study T1b: "Emergence of Entropy based Time" (V S. Nihal, about 2021), tested.

Nihal's model: one particle in a closed cavity with x + 1 allowed places. Each
unit of time it jumps to one of the other x places with probability 1/x. After
n jumps there are W = x^n equally likely histories, so Boltzmann's formula gives
S = k ln W = k n ln x: entropy proportional to the number of time units.
(The note writes x^n = e^{n ln(x^n)}; the correct identity is x^n = e^{n ln x},
which keeps the linear result with C = k ln x.)

``nprime etime --out DIR`` runs four experiments (about 20 s):

* ET1 path entropy vs state entropy: Nihal's complete-graph model and a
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
                nihal_path_rate_nats=round(float(Pgp[-1] / n), 6), ln_x=round(math.log(x), 6),
                nihal_state_entropy_after_1=round(float(Sg[1]), 6), nihal_state_entropy_max=round(math.log(x + 1), 6),
                cavity_path_rate_nats=round(rate_c, 4), cavity_state_entropy_final=round(float(Sc[-1]), 4),
                cavity_state_entropy_max=round(3 * math.log(L), 4),
                mc_vs_exact_path_entropy_max_rel=round(float(np.max(np.abs(mc[1:] - Pcp[1:]) / Pcp[1:])), 4)), \
        dict(Sg=Sg, Pgp=Pgp, Sc=Sc, Pcp=Pcp, mc=mc, n=n, x=x, L=L)


def fig_et1(path, D, R):
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(16, 7.2), dpi=100)
    t = np.arange(D["n"] + 1)
    for ax, (S, Pp, name) in zip(axs, ((D["Sg"], D["Pgp"], f"Nihal's model: x = {D['x']} other places"),
                                      (D["Sc"], D["Pcp"], f"3D cavity {D['L']}×{D['L']}×{D['L']}, moves to neighbours only"))):
        ax.plot(t, Pp, color=ORANGE, lw=2.6, label="entropy of the history (path)  S = k ln W")
        ax.plot(t, S, color=BLUE, lw=2.6, label="entropy of where the particle is now (state)")
        if ax is axs[1]:
            ax.plot(t[::10], D["mc"][::10], "o", color=INK, ms=4, label="path entropy from 4,000 sampled histories")
        ax.set_xlabel("time (number of jumps n)"); ax.set_ylabel("entropy (units of k)")
        ax.set_title(name, fontsize=14.5)
        ax.legend(fontsize=10.5, loc="upper left")
    top = D["Pgp"][-1]
    _note(axs[0], f"slope = ln x = {R['ln_x']:.3f}:  Nihal's S = C n", (150, D["Pgp"][150]), (95, 0.42 * top), color=ORANGE)
    _note(axs[0], f"stuck near ln(x+1) = {R['nihal_state_entropy_max']:.2f} after 1 jump", (190, D["Sg"][190]), (70, 0.14 * top), color=BLUE)
    tp = D["Pcp"][-1]
    _note(axs[1], f"levels off at {R['cavity_state_entropy_final']:.2f} (equilibrium {R['cavity_state_entropy_equilibrium']:.2f} − ln 2:\n"
          "each step reaches only half the sites)", (185, D["Sc"][185]), (62, 0.13 * tp), color=BLUE, fontsize=11)
    _tag(axs[0], "Proven"); _tag(axs[1], "Proven")
    fig.suptitle("ET1 · Nihal's S = C n is the entropy of the history, which grows forever; the entropy of the state stops",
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
                record_bits_per_tick_nihal_x26=round(math.log2(26), 4),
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
    ax.text(0.98, 0.05, f"clock B's price: log₂ x bits of memory per tick ({R['record_bits_per_tick_nihal_x26']} bits for x = 26),\n"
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
        lab = f"p = {p}: σ = {D['sigma'][p]:.4f} k per step" if p != 0.5 else "p = 0.5 (Nihal's model): σ = 0"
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
    R["generated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    R["seconds"] = round(time.perf_counter() - t0, 1)
    with open(J("results.json"), "w", encoding="utf-8") as f:
        json.dump(R, f, ensure_ascii=False, indent=1)
    return R

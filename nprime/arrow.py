"""Study T1: time, entropy, structure and observation.

``nprime arrow --out DIR`` runs every experiment of the study, writes the
figures te01-te12 (plus one GIF), ``results.json`` and ``results.md``.
About 4 minutes on 4 cores. Every number quoted on the web page comes from
``results.json``.

Experiments (each figure says Proven / Established physics / Model /
Speculative):

* E1  reversible gas: an exactly reversible integer molecular dynamics
       (Levesque-Verlet bit-reversible leapfrog). Entropy rises, an exact
       velocity reversal brings it back down, a nudge of one integer unit
       (2.4e-7 of a particle diameter) does not.
* E2  Arnold's cat map on a p x p grid: a chaotic, reversible scramble that
       returns the picture after a time set by the arithmetic of p.
* E3  cat-map recurrence time for every prime p < 3000 against the
       theorem (Wall 1960): T | p-1 if p = +-1 mod 5, T | p+1 if p = +-2 mod 5.
* E4  fluctuation theorems: a bead dragged in an optical trap (overdamped
       Langevin, 200,000 runs); Jarzynski <exp(-W/kT)> = 1, Crooks slope 1.
* E5  order versus entropy: 2D Ising model, Monte Carlo entropy by
       thermodynamic integration against Onsager's exact result, and
       compressed size of a snapshot as a "structure meter".
* E6  entropy budget of making order: cool the magnet by contact with a
       bath; system entropy falls, bath entropy rises more.
* E7  the observer's resolution: the same gas, entropy at several
       coarse-grainings; Sackur-Tetrode for argon (h sets the phase-space cell).
* E8  decoherence and quantum Darwinism: a qubit recorded by n environment
       qubits; coherence, entropy, recoherence and the mutual-information plateau.
* E9  measurement limits: wave-particle duality V^2 + D^2 = 1, visibility
       after N weak hits, weak measurements averaging to <sigma_z>.
* E10 emergence with scale: Ehrenfest urn fluctuations and recurrence,
       Ising transition sharpening with L (Binder cumulant).
* E11 the primon gas: Z = zeta(beta), Hagedorn point beta = 1, bosons and
       fermions, Monte Carlo sampling of "microstates = integers".
* E12 prime-based entropy: Shannon entropy of prime gaps near x = 10^4..10^12
       against a random (Cramer) model and the Hardy-Littlewood model.
"""
from __future__ import annotations

import io
import json
import math
import os
import time
import zlib

import numpy as np
import numba
from PIL import Image, ImageDraw

from .explained import _plt, _finish, _note, BG, INK, MUTED, FAINT, BLUE, ORANGE, AQUA, RED
from .export import save_gif, _font
from .sieve import primes_between, simple_sieve

LABEL_COL = {"Proven": AQUA, "Established physics": BLUE, "Model": ORANGE, "Conjecture": INK, "Speculative": RED}


def _tag(ax, label, x=0.0, y=1.1):
    ax.text(x, y, label.upper(), transform=ax.transAxes, ha="left", va="bottom", fontsize=10,
            color=BG, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", fc=LABEL_COL[label], ec="none"))


def _H(p):
    p = np.asarray(p, float)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


# =========================================================== E1 reversible gas
SC = 1 << 22  # integer position units per particle diameter


@numba.njit(cache=True)
def _accel_int(X, L, dt2):
    n = X.shape[0]
    F = np.zeros((n, 2))
    x = X.astype(np.float64) / SC
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i, 0] - x[j, 0]
            dy = x[i, 1] - x[j, 1]
            r2 = dx * dx + dy * dy
            if r2 < 1.0:
                r = np.sqrt(r2)
                f = 50.0 * (1.0 - r) / max(r, 1e-9)
                F[i, 0] += f * dx
                F[i, 1] += f * dy
                F[j, 0] -= f * dx
                F[j, 1] -= f * dy
        for d in range(2):
            if x[i, d] < 0.5:
                F[i, d] += 50.0 * (0.5 - x[i, d])
            if x[i, d] > L - 0.5:
                F[i, d] -= 50.0 * (x[i, d] - (L - 0.5))
    A = np.zeros((n, 2), np.int64)
    for i in range(n):
        for d in range(2):
            A[i, d] = np.int64(np.round(F[i, d] * dt2 * SC))
    return A


@numba.njit(cache=True)
def _run_gas(Xprev, X, L, dt2, steps, every, out):
    k = 0
    for s in range(steps):
        if s % every == 0:
            out[k] = X
            k += 1
        A = _accel_int(X, L, dt2)
        Xn = 2 * X - Xprev + A
        Xprev = X
        X = Xn
    return Xprev, X


def gas_init(L=20.0, a=1.1, seed=1, T=1.0, dt=0.01):
    rng = np.random.default_rng(seed)
    pts = [(0.6 + a * i + 0.05 * rng.random(), 0.6 + a * j + 0.05 * rng.random())
           for i in range(int((L / 2 - 0.6) / a)) for j in range(int((L - 1.2) / a) + 1)]
    P = np.array(pts)
    P = P[P[:, 1] < L - 0.5]
    V = rng.normal(0, math.sqrt(T), P.shape)
    V -= V.mean(0)
    X = np.round(P * SC).astype(np.int64)
    Xp = np.round((P - V * dt) * SC).astype(np.int64)
    return Xp, X


def gas_entropy(frames, L, m):
    x = frames.astype(float) / SC
    ix = np.clip((x[..., 0] / L * m).astype(int), 0, m - 1)
    iy = np.clip((x[..., 1] / L * m).astype(int), 0, m - 1)
    idx = ix * m + iy
    return np.array([_H(np.bincount(f, minlength=m * m) / len(f)) for f in idx])


def e1_gas(L=20.0, dt=0.01, every=10):
    Xp, X = gas_init(L)
    n = len(X)
    res = dict(particles=n, box=L, dt=dt, integer_units_per_diameter=SC)
    runs = {}
    Tmax = 3000
    out = np.zeros((Tmax // every,) + X.shape, np.int64)
    Xp1, X1 = _run_gas(Xp, X, L, dt * dt, Tmax, every, out)
    fwd = out.copy()
    for T in (1000, 2000, 3000):
        o = np.zeros((T // every,) + X.shape, np.int64)
        a, b = _run_gas(Xp, X, L, dt * dt, T, every, o)
        r = np.zeros_like(o)
        a2, b2 = _run_gas(b, a, L, dt * dt, T, every, r)   # exact reversal: swap the two time slices
        exact = int(np.abs(a2 - X).max() + np.abs(b2 - Xp).max())
        y = b.copy()
        y[0, 0] += 1                                        # one integer unit = 2.4e-7 diameters
        rp = np.zeros_like(o)
        a3, _ = _run_gas(y, a, L, dt * dt, T, every, rp)
        miss = float(np.sqrt(((a3 - X).astype(float) ** 2).sum(1)).mean() / SC)
        runs[T] = dict(rev=r, pert=rp, exact_error_units=exact, nudged_mean_miss=miss)
        res[f"reverse_T{T}"] = dict(steps=T, time=T * dt, exact_return_error_units=exact,
                                    nudged_mean_distance_from_start=round(miss, 4))
    # Lyapunov growth: nudge one particle by 1 unit at t=0
    y = X.copy()
    y[0, 0] += 1
    o2 = np.zeros_like(fwd)
    _run_gas(Xp, y, L, dt * dt, Tmax, every, o2)
    d = np.sqrt(((o2 - fwd).astype(float) ** 2).sum((1, 2))) / SC
    t = np.arange(len(d)) * every * dt
    ok = (d > 1e-5) & (d < 1)
    lam = float(np.polyfit(t[ok], np.log(d[ok]), 1)[0]) if ok.sum() > 5 else float("nan")
    res["lyapunov_per_time_unit"] = round(lam, 3)
    res["entropy_max_6x6"] = round(math.log(36), 4)
    return res, dict(fwd=fwd, runs=runs, dist=d, t=t, L=L, every=every, dt=dt)


def fig_gas(path, D, R):
    plt = _plt()
    L, every, dt = D["L"], D["every"], D["dt"]
    fig = plt.figure(figsize=(16, 9.6), dpi=100)
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.15], hspace=0.5, wspace=0.28, top=0.86)
    fwd = D["fwd"]
    r1 = D["runs"][1000]
    r2 = D["runs"][2000]
    snaps = [(fwd[0], "t = 0: all on the left"), (fwd[200], "t = 20: spread out"),
             (r2["rev"][-1], "exact reversal at 20:\nback to the start"),
             (r2["pert"][-1], "reversal at 20, one\nparticle nudged 2·10⁻⁷")]
    for k, (f, title) in enumerate(snaps):
        ax = fig.add_subplot(gs[0, k])
        x = f.astype(float) / SC
        col = [BLUE if v < L / 2 else ORANGE for v in fwd[0][:, 1].astype(float) / SC]
        ax.scatter(x[:, 0], x[:, 1], s=22, c=col, edgecolors="none")
        ax.set_xlim(0, L); ax.set_ylim(0, L); ax.set_aspect("equal")
        ax.axvline(L / 2, color=FAINT, lw=1, ls="--")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(title, fontsize=12.5)
    ax = fig.add_subplot(gs[1, :3])
    S0 = gas_entropy(fwd, L, 6)
    t = np.arange(len(S0)) * every * dt
    ax.plot(t, S0, color=INK, lw=2, label="forward in time")
    cols = {1000: AQUA, 2000: BLUE, 3000: ORANGE}
    for T in (1000, 2000):
        run = D["runs"][T]
        tt = T * dt + np.arange(len(run["rev"])) * every * dt
        ax.plot(tt, gas_entropy(run["rev"], L, 6), color=cols[T], lw=2, label=f"exact reversal at t = {T*dt:.0f}")
        ax.plot(tt, gas_entropy(run["pert"], L, 6), color=cols[T], lw=1.6, ls=":",
                label=f"reversal at t = {T*dt:.0f} with a 2·10⁻⁷ nudge")
    ax.axhline(math.log(36), color=MUTED, lw=1, ls="--")
    ax.text(0, math.log(36) + 0.012, "maximum: evenly spread over 36 cells", color=MUTED, fontsize=11)
    ax.set_ylim(2.8, 3.68)
    ax.set_xlabel("time"); ax.set_ylabel("coarse-grained entropy (6×6 cells)")
    ax.set_title("Entropy rises; an exact reversal undoes it; a tiny error does not")
    ax.legend(loc="lower left", bbox_to_anchor=(0.44, 0.01), fontsize=10.5)
    _tag(ax, "Established physics")
    ax = fig.add_subplot(gs[1, 3])
    d = D["dist"]
    ax.semilogy(D["t"], np.maximum(d, 1e-8), color=RED, lw=2)
    ax.set_xlabel("time"); ax.set_ylabel("distance between two copies")
    ax.set_title(f"Chaos: errors ×e every {1/R['lyapunov_per_time_unit']:.2f}", fontsize=13)
    _note(ax, "start: 2.4·10⁻⁷", (0.0, 2.4e-7), (5, 1e-6), fontsize=10.5)
    fig.suptitle(f"E1 · The arrow of time in a box of {R['particles']} particles (exactly reversible integer dynamics)",
                 x=0.02, ha="left", fontsize=18, fontweight="bold", color=INK)
    return _finish(fig, path)


# =========================================================== E2/E3 cat map
def cat_period(n):
    a, b, c, d = 1, 0, 0, 1
    k = 0
    while True:
        a, b, c, d = (2 * a + b) % n, (a + b) % n, (2 * c + d) % n, (c + d) % n
        k += 1
        if (a, b, c, d) == (1, 0, 0, 1):
            return k


def _picture(p):
    img = Image.new("L", (p, p), 0)
    dr = ImageDraw.Draw(img)
    f = _font(int(p * 0.78))
    dr.text((p / 2, p / 2 + p * 0.02), "N", fill=255, font=f, anchor="mm")
    dr.ellipse([p * 0.06, p * 0.06, p * 0.94, p * 0.94], outline=255, width=max(2, p // 40))
    return (np.array(img) > 127)


def cat_step(A):
    p = A.shape[0]
    x, y = np.meshgrid(np.arange(p), np.arange(p), indexing="ij")
    B = np.zeros_like(A)
    B[(2 * x + y) % p, (x + y) % p] = A[x, y]
    return B


def block_entropy(A, b):
    p = A.shape[0]
    m = p // b
    f = A[:m * b, :m * b].reshape(m, b, m, b).mean((1, 3)).ravel()
    h = -(f * np.log2(np.where(f > 0, f, 1)) + (1 - f) * np.log2(np.where(f < 1, 1 - f, 1)))
    return float(h.mean())


def e2_cat(p=101):
    T = cat_period(p)
    A = _picture(p)
    frames = [A]
    for _ in range(T):
        frames.append(cat_step(frames[-1]))
    S = [block_entropy(f, 10) for f in frames]
    return dict(p=p, period=T, back_exactly=bool((frames[-1] == A).all()),
                entropy_bits=[round(s, 4) for s in S]), frames


def fig_cat(path, gif_path, frames, R):
    plt = _plt()
    T = R["period"]
    show = [0, 1, 2, 3, T // 2, T - 2, T - 1, T]
    fig = plt.figure(figsize=(16, 8.6), dpi=100)
    gs = fig.add_gridspec(2, 8, height_ratios=[1, 1.1], hspace=0.45, top=0.86)
    for k, s in enumerate(show):
        ax = fig.add_subplot(gs[0, k])
        ax.imshow(frames[s], cmap="magma", interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"step {s}", fontsize=12, color=AQUA if s in (0, T) else INK)
    ax = fig.add_subplot(gs[1, :])
    ax.plot(range(T + 1), R["entropy_bits"], color=BLUE, lw=2.2, marker="o", ms=5)
    ax.set_xlabel("step"); ax.set_ylabel("entropy seen by a coarse observer\n(bits per pixel, 10×10 blocks)")
    ax.set_title(f"Arnold's cat map on a {R['p']}×{R['p']} grid: scrambled in 3 steps, back exactly after {T}")
    _tag(ax, "Proven")
    _note(ax, "a reversible, chaotic rule\nstill returns the picture", (T, R["entropy_bits"][-1]),
          (T - 9, 0.45), color=AQUA)
    fig.suptitle("E2 · Recurrence: in a finite world, scrambling is temporary (x, y) → (2x + y, x + y) mod p",
                 x=0.02, ha="left", fontsize=18, fontweight="bold", color=INK)
    _finish(fig, path)
    big = []
    for k, f in enumerate(frames):
        im = Image.fromarray(np.where(f, 235, 18).astype(np.uint8)).resize((404, 404), Image.NEAREST).convert("RGB")
        c = Image.new("RGB", (404, 440), BG)
        c.paste(im, (0, 36))
        ImageDraw.Draw(c).text((10, 8), f"cat map, {R['p']}×{R['p']} grid · step {k}/{T}", fill=INK, font=_font(18))
        big.append(c)
        if k in (0, T):
            big += [c] * 8
    save_gif(big, gif_path, fps=4)


def e3_periods(limit=3000):
    ps = [int(p) for p in simple_sieve(limit) if p > 2]
    rows = []
    bad = 0
    for p in ps:
        T = cat_period(p)
        cls = "5" if p == 5 else ("pm1" if p % 5 in (1, 4) else "pm2")
        if cls == "pm1" and (p - 1) % T:
            bad += 1
        if cls == "pm2" and (p + 1) % T:
            bad += 1
        rows.append((p, T, cls))
    comp = {n: cat_period(n) for n in (100, 128, 199, 200, 256, 257, 1000, 1009, 1024)}
    return dict(primes_tested=len(rows), theorem_violations=bad,
                examples=comp, short_examples=[r for r in rows if r[1] * 15 < r[0]][:12]), rows


def fig_periods(path, rows, R):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(14, 8.4), dpi=100)
    p = np.array([r[0] for r in rows]); T = np.array([r[1] for r in rows]); c = np.array([r[2] for r in rows])
    x = np.linspace(3, p.max(), 10)
    ax.plot(x, x + 1, color=ORANGE, lw=1, ls="--"); ax.plot(x, x - 1, color=BLUE, lw=1, ls=":")
    ax.scatter(p[c == "pm2"], T[c == "pm2"], s=14, color=ORANGE, label="p ≡ ±2 mod 5 → time divides p + 1")
    ax.scatter(p[c == "pm1"], T[c == "pm1"], s=14, color=BLUE, label="p ≡ ±1 mod 5 → time divides p − 1")
    ax.scatter(p[c == "5"], T[c == "5"], s=40, color=AQUA, label="p = 5")
    ax.set_xlabel("grid size p (a prime)"); ax.set_ylabel("steps until the picture returns")
    ax.set_title("How long a scrambled picture takes to come back depends on p mod 5, not on how big p is")
    _tag(ax, "Proven")
    for n, Tn in [(199, R["examples"][199]), (1009, R["examples"][1009])]:
        _note(ax, f"{n}×{n}: back after only {Tn} steps", (n, Tn), (n + 150 + (n > 500) * 300, Tn + 1250 - (n > 500) * 500), color=AQUA)
    _note(ax, f"257×257: needs {R['examples'][257]}", (257, R["examples"][257]), (500, 1900), color=ORANGE)
    ax.legend(loc="upper left", fontsize=11.5)
    ax.text(0.99, 0.02, f"{R['primes_tested']} primes checked, {R['theorem_violations']} exceptions (Wall 1960; Dyson & Falk 1992)",
            transform=ax.transAxes, ha="right", color=MUTED, fontsize=11)
    fig.subplots_adjust(top=0.82)
    fig.suptitle("E3 · Recurrence time of a chaotic map is set by prime arithmetic", x=0.02, ha="left",
                 fontsize=18, fontweight="bold", color=INK)
    return _finish(fig, path)


# =========================================================== E4 fluctuation theorems
def e4_jarzynski(n=200_000, dist=3.0, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    Ws = {}
    for tau in (0.3, 1.0, 3.0, 10.0):
        steps = max(int(tau / 1e-3), 50)
        dt = tau / steps
        v = dist / tau
        x = rng.normal(0, 1, n)
        lam = 0.0
        W = np.zeros(n)
        for _ in range(steps):
            W += -(x - lam) * v * dt
            lam += v * dt
            x += -(x - lam) * dt + math.sqrt(2 * dt) * rng.normal(size=n)
        Ws[tau] = W
        out[str(tau)] = dict(mean_work=round(float(W.mean()), 4), frac_negative_work=round(float((W < 0).mean()), 4),
                             jarzynski_avg=round(float(np.exp(-W).mean()), 4),
                             jarzynski_std_error=round(float(np.exp(-W).std() / math.sqrt(n)), 4),
                             exact_mean_work=round(dist ** 2 / tau * (1 - (1 - math.exp(-tau)) / tau), 4))
    # Crooks: protocol is symmetric so P_R(-W) = P_F(-W); ln P(W)/P(-W) should equal W
    W = Ws[1.0]
    bins = np.arange(-4, 4.01, 0.5)
    h, _ = np.histogram(W, bins=bins)
    hm, _ = np.histogram(-W, bins=bins)
    c = 0.5 * (bins[1:] + bins[:-1])
    ok = (h > 50) & (hm > 50) & (c > 0)
    slope = float(np.polyfit(c[ok], np.log(h[ok] / hm[ok]), 1)[0])
    return dict(runs=n, drag_distance=dist, units="kT = 1, trap stiffness 1, friction 1", taus=out,
                crooks_slope=round(slope, 3)), Ws


def fig_jarz(path, Ws, R):
    plt = _plt()
    fig, axs = plt.subplots(1, 3, figsize=(17, 7.2), dpi=100, gridspec_kw=dict(width_ratios=[1.4, 1, 1]))
    ax = axs[0]
    cols = {0.3: RED, 1.0: ORANGE, 3.0: BLUE, 10.0: AQUA}
    for tau, W in Ws.items():
        ax.hist(W, bins=np.arange(-6, 14, 0.25), histtype="step", lw=2, color=cols[tau], density=True,
                label=f"drag time {tau:g}: {R['taus'][str(tau)]['frac_negative_work']:.1%} of runs gain energy")
    ax.axvline(0, color=INK, lw=1)
    ax.set_xlabel("work done on the bead (units of kT)"); ax.set_ylabel("fraction of runs")
    ax.set_title("Dragging a bead usually costs work")
    ax.legend(fontsize=10.5, loc="upper right")
    _tag(ax, "Established physics")
    ax = axs[1]
    t = list(Ws)
    ax.bar(range(4), [R["taus"][str(x)]["jarzynski_avg"] for x in t], color=[cols[x] for x in t])
    ax.axhline(1, color=INK, lw=1.4, ls="--")
    ax.set_xticks(range(4), [f"{x:g}" for x in t]); ax.set_xlabel("drag time")
    ax.set_ylim(0, 1.3); ax.set_title("Jarzynski: mean of e^(−W/kT) = 1")
    _tag(ax, "Proven")
    ax = axs[2]
    W = Ws[1.0]
    bins = np.arange(-4, 4.01, 0.5)
    h, _ = np.histogram(W, bins=bins); hm, _ = np.histogram(-W, bins=bins)
    c = 0.5 * (bins[1:] + bins[:-1]); ok = (h > 50) & (hm > 50)
    ax.plot(c[ok], np.log(h[ok] / hm[ok]), "o", color=ORANGE, ms=8)
    ax.plot([-4, 4], [-4, 4], color=INK, lw=1.2, ls="--")
    ax.set_xlabel("work W"); ax.set_ylabel("ln [ P(W) / P(−W) ]")
    ax.set_title(f"Crooks: slope {R['crooks_slope']} (theory 1)")
    _tag(ax, "Proven")
    fig.suptitle(f"E4 · The second law is a statistical law: {R['runs']:,} simulated drags of a bead in a laser trap",
                 x=0.02, ha="left", fontsize=18, fontweight="bold", color=INK)
    fig.subplots_adjust(top=0.8, wspace=0.3)
    return _finish(fig, path)


# =========================================================== E5/E6 Ising
@numba.njit(cache=True)
def _ising_sweeps(s, beta, nsw, seed):
    np.random.seed(seed)
    L = s.shape[0]
    Es = np.zeros(nsw)
    Ms = np.zeros(nsw)
    for k in range(nsw):
        for i in range(L):
            for j in range(L):
                h = s[(i + 1) % L, j] + s[i - 1, j] + s[i, (j + 1) % L] + s[i, j - 1]
                dE = 2 * s[i, j] * h
                if dE <= 0 or np.random.random() < np.exp(-beta * dE):
                    s[i, j] = -s[i, j]
        e = 0.0
        m = 0.0
        for i in range(L):
            for j in range(L):
                e -= s[i, j] * (s[(i + 1) % L, j] + s[i, (j + 1) % L])
                m += s[i, j]
        Es[k] = e / (L * L)
        Ms[k] = m / (L * L)
    return Es, Ms


def onsager_lnZ(beta):
    if beta == 0:
        return math.log(2)
    k = 2 * math.sinh(2 * beta) / math.cosh(2 * beta) ** 2
    t = np.linspace(0, math.pi / 2, 4001)
    f = np.log(0.5 * (1 + np.sqrt(np.maximum(1 - k * k * np.sin(t) ** 2, 0))))
    I = float(((f[1:] + f[:-1]) * 0.5 * np.diff(t)).sum())
    return math.log(2 * math.cosh(2 * beta)) + I / math.pi


def onsager_SE(beta, h=1e-4):
    g = onsager_lnZ(beta)
    E = -(onsager_lnZ(beta + h) - onsager_lnZ(max(beta - h, 0))) / (beta + h - max(beta - h, 0))
    return g + beta * E, E


def _compress_bits(s):
    b = np.packbits((s > 0).astype(np.uint8).ravel()).tobytes()
    return 8 * len(zlib.compress(b, 9)) / s.size


def e5_ising(L=64, betas=None):
    if betas is None:
        betas = np.linspace(0, 1.0, 51)
    s = np.random.default_rng(0).choice(np.array([-1, 1], np.int64), (L, L))
    E, C, snaps = [], [], {}
    for i, b in enumerate(betas):
        _ising_sweeps(s, b, 300, i)
        e, _ = _ising_sweeps(s, b, 1500, 1000 + i)
        E.append(e.mean())
        C.append(_compress_bits(s))
        for T in (5.0, 2.6, 2.27, 1.8, 1.2):
            if abs(b - 1 / T) < 0.0101 and T not in snaps:
                snaps[T] = s.copy()
    E = np.array(E)
    cum = np.concatenate([[0], np.cumsum(0.5 * (E[1:] + E[:-1]) * np.diff(betas))])
    S_mc = math.log(2) + betas * E - cum
    S_ex = np.array([onsager_SE(b)[0] for b in betas])
    # random-bit baseline for compression overhead
    rnd = np.random.default_rng(1).choice(np.array([-1, 1]), (L, L))
    over = _compress_bits(rnd)
    # E6: entropy budget of cooling from T=5 to T=1.2 via k baths
    def SE(T):
        return onsager_SE(1 / T)
    T0, T1 = 5.0, 1.2
    budget = {}
    for k in (1, 3, 10, 100):
        Ts = np.linspace(T0, T1, k + 1)
        dS_bath = 0.0
        for a, b in zip(Ts[:-1], Ts[1:]):
            Q = SE(a)[1] - SE(b)[1]
            dS_bath += Q / b
        dS_sys = SE(T1)[0] - SE(T0)[0]
        budget[k] = dict(dS_system=round(dS_sys, 4), dS_baths=round(dS_bath, 4), dS_total=round(dS_sys + dS_bath, 4))
    R = dict(L=L, max_abs_err_vs_onsager=round(float(np.abs(S_mc - S_ex)[betas < 0.9].max()), 4),
             compress_bits_random=round(over, 3), cooling_budget_per_spin=budget,
             T_c=round(2 / math.log(1 + math.sqrt(2)), 4))
    return R, dict(betas=betas, E=E, S_mc=S_mc, S_ex=S_ex, C=np.array(C), snaps=snaps)


def fig_ising(path, D, R):
    plt = _plt()
    fig = plt.figure(figsize=(16, 9.6), dpi=100)
    gs = fig.add_gridspec(2, 5, height_ratios=[1, 1.2], hspace=0.5, wspace=0.6, top=0.86)
    from matplotlib.colors import ListedColormap
    cm = ListedColormap([BLUE, ORANGE])
    names = {5.0: "hot (T = 5)\ndisorder", 2.6: "T = 2.6", 2.27: "T = 2.27\ncritical point", 1.8: "T = 1.8",
             1.2: "cold (T = 1.2)\norder"}
    for k, T in enumerate(sorted(D["snaps"], reverse=True)):
        ax = fig.add_subplot(gs[0, k])
        ax.imshow(D["snaps"][T], cmap=cm, interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(names.get(T, f"T={T}"), fontsize=12.5)
    ax = fig.add_subplot(gs[1, :3])
    T = 1 / np.maximum(D["betas"], 1e-9)
    m = D["betas"] > 0.18
    ln2 = math.log(2)
    ax.plot(T[m], D["S_ex"][m] / ln2, color=INK, lw=2, label="exact (Onsager 1944)")
    ax.plot(T[m], D["S_mc"][m] / ln2, "o", color=AQUA, ms=5, label="simulation (thermodynamic entropy)")
    ax.plot(T[m], D["C"][m] / R["compress_bits_random"], "s", color=ORANGE, ms=4.5,
            label="compressed size of one snapshot (random = 1)")
    ax.axvline(R["T_c"], color=MUTED, ls="--", lw=1)
    ax.set_xlabel("temperature"); ax.set_ylabel("bits per spin")
    ax.set_title("More order = less entropy = more compressible")
    ax.legend(fontsize=10.5, loc="lower right")
    _tag(ax, "Proven")
    ax = fig.add_subplot(gs[1, 3:])
    B = R["cooling_budget_per_spin"]
    ks = list(B)
    x = np.arange(len(ks))
    ax.bar(x - 0.27, [B[k]["dS_system"] / ln2 for k in ks], 0.27, color=BLUE, label="magnet")
    ax.bar(x, [B[k]["dS_baths"] / ln2 for k in ks], 0.27, color=ORANGE, label="surroundings")
    ax.bar(x + 0.27, [B[k]["dS_total"] / ln2 for k in ks], 0.27, color=AQUA, label="total")
    ax.axhline(0, color=INK, lw=1)
    ax.set_xticks(x, [f"{k} bath{'s' if k > 1 else ''}" for k in ks])
    ax.set_ylabel("entropy change (bits per spin)")
    ax.set_title("Order is paid for elsewhere")
    ax.legend(fontsize=10.5)
    _tag(ax, "Established physics")
    fig.suptitle("E5–E6 · Structure and entropy: a magnet (2D Ising, 64×64) ordering as it cools",
                 x=0.02, ha="left", fontsize=18, fontweight="bold", color=INK)
    return _finish(fig, path)


# =========================================================== E7 observer resolution
def e7_observer(gD):
    fwd = gD["fwd"]
    L = gD["L"]
    curves = {m: gas_entropy(fwd, L, m) / math.log(m * m) for m in (2, 4, 8, 16, 48)}
    # Sackur-Tetrode for argon, 298.15 K, 1 bar
    h = 6.62607015e-34; kB = 1.380649e-23; NA = 6.02214076e23
    m = 39.948e-3 / NA; T = 298.15; P = 1e5
    lam3 = (h * h / (2 * math.pi * m * kB * T)) ** 1.5
    S = kB * NA * (math.log(kB * T / P / lam3) + 2.5)
    return dict(argon_sackur_tetrode_J_per_molK=round(S, 3), argon_measured=154.846, argon_measured_unc=0.003,
                argon_rel_diff=round((S - 154.846) / 154.846, 6),
                resolutions=list(curves)), curves


def fig_observer(path, curves, gD, R):
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(16, 7.4), dpi=100, gridspec_kw=dict(width_ratios=[1.5, 1]))
    ax = axs[0]
    t = np.arange(len(next(iter(curves.values())))) * gD["every"] * gD["dt"]
    cols = [AQUA, BLUE, ORANGE, RED, INK]
    for c, (m, S) in zip(cols, curves.items()):
        ax.plot(t, S, color=c, lw=2, label=(f"observer sees {m}×{m} cells" if m < 48 else
                                           "48×48: sees every particle → no change"))
    ax.set_xlabel("time"); ax.set_ylabel("entropy / its maximum")
    ax.set_title("Same particles, same motion, different observers, different entropies")
    ax.legend(fontsize=11, loc="lower right")
    _tag(ax, "Established physics")
    ax = axs[1]
    ax.axis("off")
    txt = ("Sackur–Tetrode (1912): the entropy of a gas\n"
           "counts cells of size h in position × momentum.\n\n"
           f"argon, 25 °C, 1 bar\n  predicted  {R['argon_sackur_tetrode_J_per_molK']:.3f} J/(mol·K)\n"
           f"  measured   {R['argon_measured']:.3f} ± {R['argon_measured_unc']}  (CODATA)\n"
           f"  difference {R['argon_rel_diff']*100:+.3f} %\n\n"
           "Planck's constant h is the finest resolution\n"
           "nature allows. Coarser observers see more\n"
           "entropy; no observer can see less than this.")
    ax.text(0.02, 0.95, txt, va="top", fontsize=14, color=INK, family="DejaVu Sans Mono")
    _tag(ax, "Established physics", y=1.0)
    fig.suptitle("E7 · Entropy depends on what the observer can resolve, down to a floor set by quantum mechanics",
                 x=0.02, ha="left", fontsize=17, fontweight="bold", color=INK)
    fig.subplots_adjust(top=0.8)
    return _finish(fig, path)


# =========================================================== E8/E9 quantum observation
def _mix_entropy(p, ov):
    """von Neumann entropy (bits) of p|u><u| + (1-p)|v><v| with |<u|v>| = ov."""
    d = math.sqrt(max(0.0, 1 - 4 * p * (1 - p) * (1 - ov * ov)))
    lam = [(1 + d) / 2, (1 - d) / 2]
    return -sum(l * math.log2(l) for l in lam if l > 1e-15)


def e8_decoherence(seed=3):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 40, 4001)
    curves = {}
    for n in (1, 2, 4, 8, 32):
        g = rng.uniform(0.5, 1.5, n) * 0.25
        coh = np.prod(np.abs(np.cos(2 * np.outer(t, g))), axis=1)   # |<E1|E0>| for pure dephasing
        curves[n] = dict(coh=coh, S=np.array([_mix_entropy(0.5, c) for c in coh]))
    late = {n: round(float(curves[n]["coh"][t > 10].max()), 4) for n in curves}
    # quantum Darwinism: n = 50 env qubits, each with overlap c (partial record)
    N = 50
    dar = {}
    for c in (0.9, 0.5):
        I = []
        for m in range(N + 1):
            SS = _mix_entropy(0.5, c ** N)
            SF = _mix_entropy(0.5, c ** m)
            SSF = _mix_entropy(0.5, c ** (N - m))
            I.append(SS + SF - SSF)
        dar[c] = I
    return dict(max_coherence_after_t10=late,
                darwinism_fragment_for_90pct=dict((str(c), int(np.argmax(np.array(I) >= 0.9))) for c, I in dar.items())), \
        dict(t=t, curves=curves, dar=dar, N=N)


def fig_decoherence(path, D, R):
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(16, 7.4), dpi=100)
    ax = axs[0]
    cols = {1: RED, 2: ORANGE, 4: BLUE, 8: AQUA, 32: INK}
    for n, c in D["curves"].items():
        ax.plot(D["t"], c["coh"], color=cols[n], lw=1.6 if n < 32 else 2.4,
                label=("1 partner: comes back" if n == 1 else f"{n} partners"))
    ax.set_xlabel("time"); ax.set_ylabel("quantum coherence left (1 = full superposition)")
    ax.set_title("Any interaction 'observes': coherence leaks away")
    ax.set_xlim(0, 58)
    ax.legend(fontsize=10.5, loc="upper right")
    _tag(ax, "Established physics")
    ax = axs[1]
    for c, col in ((0.9, BLUE), (0.5, ORANGE)):
        ax.plot(range(D["N"] + 1), D["dar"][c], color=col, lw=2.2, marker="o", ms=3.5,
                label=f"each particle keeps a {'faint' if c > 0.6 else 'clear'} record")
    ax.axhline(1, color=MUTED, ls="--", lw=1)
    ax.set_xlabel(f"how many of the {D['N']} environment particles you look at")
    ax.set_ylabel("what you learn about the qubit (bits)")
    ax.set_title("Quantum Darwinism: many copies of 1 bit")
    ax.legend(fontsize=11, loc="lower right")
    _note(ax, "plateau: any small piece\nalready tells you the answer", (12, 1.0), (16, 0.45), fontsize=11)
    _tag(ax, "Established physics")
    fig.suptitle("E8 · Observation is not about humans: a qubit decohering in an environment of particles",
                 x=0.02, ha="left", fontsize=18, fontweight="bold", color=INK)
    fig.subplots_adjust(top=0.8, wspace=0.25)
    return _finish(fig, path)


def e9_measurement(seed=5):
    rng = np.random.default_rng(seed)
    D = np.linspace(0, 1, 101)
    V = np.sqrt(1 - D ** 2)
    hits = np.arange(0, 4001)
    vis = {eps: (1 - eps) ** hits for eps in (1e-2, 1e-3)}
    # weak measurement of sigma_z on a qubit with <sz> = 0.6, pointer noise sigma
    truth = 0.6
    p_up = (1 + truth) / 2
    weak = {}
    for sig in (0.1, 1.0, 5.0):
        Nrep = 200000
        z = np.where(rng.random(Nrep) < p_up, 1.0, -1.0) + rng.normal(0, sig, Nrep)
        run = np.cumsum(z) / np.arange(1, Nrep + 1)
        weak[sig] = dict(run=run, coherence_kept=math.exp(-1 / (2 * sig * sig)))
    return dict(weak={str(s): dict(estimate_after_200000=round(float(w["run"][-1]), 4),
                                   coherence_kept_per_measurement=round(w["coherence_kept"], 4))
                      for s, w in weak.items()}, true_value=truth), dict(D=D, V=V, hits=hits, vis=vis, weak=weak)


def fig_measurement(path, D, R):
    plt = _plt()
    fig, axs = plt.subplots(1, 3, figsize=(17.5, 6.8), dpi=100)
    ax = axs[0]
    ax.plot(D["D"], D["V"], color=AQUA, lw=2.6)
    ax.fill_between(D["D"], 0, D["V"], color=AQUA, alpha=0.12)
    ax.set_xlabel("which-path knowledge D"); ax.set_ylabel("interference visibility V")
    ax.set_title("V² + D² ≤ 1: knowing costs waviness", fontsize=14.5)
    ax.text(0.05, 0.3, "allowed", color=AQUA, fontsize=13)
    ax.text(0.72, 0.85, "forbidden", color=RED, fontsize=13)
    _tag(ax, "Established physics")
    ax = axs[1]
    for eps, col in ((1e-2, ORANGE), (1e-3, BLUE)):
        ax.plot(D["hits"], D["vis"][eps], color=col, lw=2.2, label=f"each hit leaks {eps:g} of the coherence")
    ax.set_xlabel("number of air molecules or photons that bounce off"); ax.set_ylabel("visibility left")
    ax.set_title("Big things are hit all the time", fontsize=14.5)
    ax.legend(fontsize=10.5)
    _tag(ax, "Established physics")
    ax = axs[2]
    cols = {0.1: RED, 1.0: ORANGE, 5.0: BLUE}
    for s, w in D["weak"].items():
        n = np.arange(1, len(w["run"]) + 1)
        ax.semilogx(n, w["run"], color=cols[s], lw=1.8,
                    label=f"{'strong' if s < 0.5 else 'weak' if s > 2 else 'medium'} (noise {s:g}): keeps {w['coherence_kept']:.0%} coherence")
    ax.axhline(R["true_value"], color=INK, ls="--", lw=1)
    ax.set_ylim(-0.6, 1.9)
    ax.set_xlabel("number of measurements"); ax.set_ylabel("running average")
    ax.set_title("Weak measurements: gentle, but many needed", fontsize=14.5)
    ax.legend(fontsize=9.8, loc="upper right")
    _tag(ax, "Established physics")
    fig.suptitle("E9 · The limits of looking: complementarity, environmental 'observers' and weak measurement",
                 x=0.02, ha="left", fontsize=18, fontweight="bold", color=INK)
    fig.subplots_adjust(top=0.8, wspace=0.3)
    return _finish(fig, path)


# =========================================================== E10 emergence with scale
def e10_emergence():
    from math import comb, log
    Ns = [2, 4, 10, 20, 50, 100, 200, 500, 1000, 2000]
    rows = []
    for N in Ns:
        # P(|left fraction - 1/2| >= 0.1) exact binomial (log-space for large N)
        k_lo = math.floor(0.4 * N + 1e-9); k_hi = math.ceil(0.6 * N - 1e-9)
        if N <= 2000:
            tot = sum(comb(N, k) for k in range(0, N + 1) if k <= k_lo or k >= k_hi)
            P = tot / 2 ** N
        else:
            lg = [math.lgamma(N + 1) - math.lgamma(k + 1) - math.lgamma(N - k + 1) - N * log(2) for k in range(0, k_lo + 1)]
            mx = max(lg); P = 2 * math.exp(mx) * sum(math.exp(x - mx) for x in lg)
        rows.append(dict(N=N, P_deviation_10pct=P, log10_recurrence_steps=round(N * math.log10(2), 3)))
    # Ising Binder cumulant vs L
    bind = {}
    Ts = np.linspace(1.8, 2.9, 23)
    for L in (4, 8, 16, 32):
        s = np.ones((L, L), np.int64)
        U = []
        Mabs = []
        for i, T in enumerate(Ts):
            _ising_sweeps(s, 1 / T, 500, 7 + i)
            _, M = _ising_sweeps(s, 1 / T, 6000 if L <= 16 else 3000, 99 + i)
            U.append(1 - (M ** 4).mean() / (3 * (M ** 2).mean() ** 2))
            Mabs.append(np.abs(M).mean())
        bind[L] = dict(U=U, M=Mabs)
    return dict(urn=rows, ising_T=list(map(float, Ts))), dict(rows=rows, bind=bind, Ts=Ts)


def fig_emergence(path, D, R):
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(16, 7.4), dpi=100)
    ax = axs[0]
    N = np.array([r["N"] for r in D["rows"]]); P = np.array([max(r["P_deviation_10pct"], 1e-300) for r in D["rows"]])
    ax.loglog(N, P, "o-", color=ORANGE, lw=2, ms=7, label="chance a snapshot is ≥10% lopsided")
    ax.set_xlabel("number of particles N"); ax.set_ylabel("probability")
    ax.set_ylim(1e-20, 3)
    ax.set_title("Irreversibility grows with N")
    for r in D["rows"]:
        if r["N"] in (10, 100, 500):
            ax.annotate(f"N={r['N']}: {r['P_deviation_10pct']:.2g}", (r["N"], max(r["P_deviation_10pct"], 1e-300)),
                        xytext=(8, -16), textcoords="offset points", color=INK, fontsize=10.5)
    ax.text(0.03, 0.06, "time to see all N gather on one side again ≈ 2ᴺ steps\n"
            "N = 100: 10³⁰ steps · one mole: 10^(1.8×10²³) steps", transform=ax.transAxes, color=MUTED, fontsize=11)
    _tag(ax, "Proven")
    ax = axs[1]
    cols = {4: RED, 8: ORANGE, 16: BLUE, 32: AQUA}
    for L, b in D["bind"].items():
        ax.plot(D["Ts"], b["M"], "o-", color=cols[L], lw=1.8, ms=4, label=f"{L}×{L} = {L*L} spins")
    ax.axvline(2 / math.log(1 + math.sqrt(2)), color=MUTED, ls="--", lw=1)
    ax.text(2.28, 0.05, "Tc of the infinite magnet", color=MUTED, fontsize=10.5)
    ax.set_xlabel("temperature"); ax.set_ylabel("average |magnetisation|")
    ax.set_title("A sharp transition needs large N")
    ax.legend(fontsize=11)
    _tag(ax, "Proven")
    fig.suptitle("E10 · At what scale does a new behaviour appear? Not at one number: it sharpens as N grows",
                 x=0.02, ha="left", fontsize=17.5, fontweight="bold", color=INK)
    fig.subplots_adjust(top=0.8, wspace=0.25)
    return _finish(fig, path)


# =========================================================== E11 primon gas
def e11_primon(seed=11):
    import mpmath as mp
    mp.mp.dps = 30
    betas = np.concatenate([np.linspace(1.02, 1.2, 10), np.linspace(1.25, 4, 30)])
    rows = []
    for b in betas:
        lnZ = mp.log(mp.zeta(b))
        E = -mp.diff(lambda x: mp.log(mp.zeta(x)), b)
        C = b * b * mp.diff(lambda x: mp.log(mp.zeta(x)), b, 2)
        lnZf = mp.log(mp.zeta(b)) - mp.log(mp.zeta(2 * b))
        Ef = -mp.diff(lambda x: mp.log(mp.zeta(x)) - mp.log(mp.zeta(2 * x)), b)
        rows.append(dict(beta=float(b), T=float(1 / b), E=float(E), S=float(lnZ + b * E), C=float(C),
                         E_f=float(Ef), S_f=float(lnZf + b * Ef)))
    # Hagedorn: E * (beta - 1) -> 1
    hag = rows[0]["E"] * (rows[0]["beta"] - 1)
    # Monte Carlo: microstates = integers
    rng = np.random.default_rng(seed)
    P = simple_sieve(10**6).astype(np.float64)
    samp = {}
    for b in (1.5, 2.0, 3.0):
        n = 200_000
        q = P ** (-b)
        logn = np.zeros(n)
        small = np.zeros(n, np.int64) + 1
        nparticles = np.zeros(n, np.int64)
        # occupation of prime p is geometric: P(k) = (1-q) q^k
        for j in range(len(P)):
            if q[j] > 1e-3:
                k = rng.geometric(1 - q[j], n) - 1
                idx = np.nonzero(k)[0]
                k = k[idx]
            else:   # rare: choose which samples hold this prime (double occupation has prob q^2 < 1e-6)
                m = rng.binomial(n, q[j])
                if m == 0:
                    continue
                idx = rng.choice(n, m, replace=False)
                k = 1 + (rng.random(m) < q[j]).astype(np.int64)
            if idx.size == 0:
                continue
            logn[idx] += k * math.log(P[j])
            nparticles[idx] += k
            sm = small[idx]
            ok = (sm > 0) & (np.log(np.maximum(sm, 1)) + k * math.log(P[j]) <= math.log(10**6))
            small[idx] = np.where(ok, sm * (P[j] ** np.where(ok, k, 0)).astype(np.int64), 0)
        counts = np.bincount(small[(small > 0) & (small <= 40)], minlength=41)[1:41] / n
        exact = np.array([k ** (-b) for k in range(1, 41)]) / float(mp.zeta(b))
        tail = float(sum(P[P > 5e5] ** (-b)))
        samp[b] = dict(counts=counts, exact=exact, mean_logn=float(logn.mean()),
                       exact_E=float(-mp.diff(lambda x: mp.log(mp.zeta(x)), b)),
                       mean_particles=float(nparticles.mean()),
                       max_abs_err=float(np.abs(counts - exact).max()))
    return dict(hagedorn_E_times_beta_minus_1_at_beta_1p02=round(hag, 4),
                samples={str(b): dict(mean_energy_mc=round(v["mean_logn"], 4), mean_energy_exact=round(v["exact_E"], 4),
                                      mean_particles=round(v["mean_particles"], 4),
                                      max_prob_error_n_le_40=round(v["max_abs_err"], 5))
                         for b, v in samp.items()}), dict(rows=rows, samp=samp)


def fig_primon(path, D, R):
    plt = _plt()
    fig, axs = plt.subplots(1, 3, figsize=(17.5, 7.2), dpi=100, gridspec_kw=dict(width_ratios=[1.1, 1.1, 1.2]))
    rows = D["rows"]
    T = np.array([r["T"] for r in rows])
    ax = axs[0]
    ax.plot(T, [r["E"] for r in rows], color=ORANGE, lw=2.2, label="bosons: energy  (Z = ζ(β))")
    ax.plot(T, [r["E_f"] for r in rows], color=BLUE, lw=2.2, label="fermions: energy  (Z = ζ(β)/ζ(2β))")
    ax.plot(T, [r["S"] for r in rows], color=ORANGE, lw=1.6, ls="--", label="bosons: entropy")
    ax.plot(T, [r["S_f"] for r in rows], color=BLUE, lw=1.6, ls="--", label="fermions: entropy")
    ax.axvline(1, color=RED, lw=1.2)
    ax.text(0.97, 0.1, "Hagedorn\nwall T = 1", color=RED, ha="right", fontsize=11)
    ax.set_yscale("log"); ax.set_xlabel("temperature (units of the energy ε)"); ax.set_ylabel("per gas, units of ε or k")
    ax.set_title("A prime gas cannot pass T = 1", fontsize=14)
    ax.legend(fontsize=9.8, loc="upper left")
    _tag(ax, "Proven")
    ax = axs[1]
    s = D["samp"][2.0]
    k = np.arange(1, 41)
    ax.bar(k, s["counts"], color=[AQUA if _isp(x) else (FAINT if x == 1 else MUTED) for x in k], width=0.8, label="simulated")
    ax.plot(k, s["exact"], "o", color=INK, ms=4, label="exact n^−β / ζ(β)")
    ax.set_yscale("log"); ax.set_xlabel("microstate = the integer n"); ax.set_ylabel("probability at T = 1/2")
    ax.set_title("Each integer n is one state", fontsize=14)
    ax.legend(fontsize=10.5)
    ax.text(0.98, 0.72, "green bar: n is prime = one particle\ngrey bar: n = several particles", transform=ax.transAxes,
            ha="right", color=MUTED, fontsize=10.5)
    _tag(ax, "Model")
    ax = axs[2]; ax.axis("off")
    txt = ("Primon gas (Julia 1990; Spector 1990)\n"
           "one particle type per prime p, energy ε·ln p\n"
           "state with particles p₁,p₂,… ↔ integer n = p₁p₂…\n"
           "energy of state n = ε·ln n\n"
           "partition function Z = Σ n^−β = ζ(β)   (Euler)\n\n"
           "fermions (no repeats): squarefree n,\n"
           "Z = ζ(β)/ζ(2β); (−1)^#particles = μ(n),\n"
           "so Σ μ(n) n^−β = 1/ζ(β) is a 'Witten index'.\n\n"
           f"Near T = 1: E·(β−1) = {R['hagedorn_E_times_beta_minus_1_at_beta_1p02']} (theory → 1)\n"
           f"Simulation at T = 1/2: mean energy {R['samples']['2.0']['mean_energy_mc']}\n"
           f"   vs exact −ζ'/ζ(2) = {R['samples']['2.0']['mean_energy_exact']}\n\n"
           "No real material is known to be a primon gas.\n"
           "Its maths is exact; its physics is a model.")
    ax.text(0.0, 0.98, txt, va="top", fontsize=12.2, color=INK, family="DejaVu Sans Mono")
    fig.suptitle("E11 · The primon gas: where primes are literally the particles of a thermodynamic system",
                 x=0.02, ha="left", fontsize=18, fontweight="bold", color=INK)
    fig.subplots_adjust(top=0.8, wspace=0.28)
    return _finish(fig, path)


def _isp(n):
    return n > 1 and all(n % d for d in range(2, int(n ** 0.5) + 1))


# =========================================================== E12 prime entropy
def _singular(gmax, plist):
    S = np.ones(gmax + 1)
    for p in plist:
        if p == 2:
            continue
        S[::p] *= (p - 1) / (p - 2)
    return S


def e12_prime_entropy(kmax=12, wmax=10**9, log=print):
    """Gap entropy from every prime in [10^k, 10^k + W), W = min(10^k, wmax), exact window sieve."""
    from .windows import window
    plist = simple_sieve(10**6 + 10)
    rows = []
    base = None
    for k in range(4, kmax + 1):
        x = 10 ** k
        W = min(x, wmax)
        if base is None or base[-1] ** 2 < x + W:
            base = simple_sieve(math.isqrt(x + W) + 1)
        w = window(x, W, base=base)
        hist = np.zeros(max(w["gap_hist"]) + 1)
        for g, c in w["gap_hist"].items():
            hist[g] = c
        ngaps = hist.sum()
        H = _H(hist / ngaps) / math.log(2)
        gs = np.arange(hist.size)
        mean = float((gs * hist).sum() / ngaps)      # = ln x to leading order (prime number theorem)
        gs = np.arange(hist.size + 400)
        ev = gs[(gs % 2 == 0) & (gs > 0)].astype(float)
        S = _singular(int(ev.max()), plist)[ev.astype(int)]

        def fit(wt):                     # decay rate chosen so the model's mean gap equals the real one
            lo, hi = 0.2 * mean, 5 * mean
            for _ in range(80):
                mu = 0.5 * (lo + hi)
                P_ = wt * np.exp(-ev / mu); P_ /= P_.sum()
                lo, hi = (mu, hi) if (ev * P_).sum() < mean else (lo, mu)
            return P_
        Hc = _H(fit(np.ones_like(ev))) / math.log(2)
        Hh = _H(fit(S)) / math.log(2)
        pair = np.array(w["last_digit_transitions"], float)
        Hd = _H(pair.sum(1) / pair.sum()) / math.log(2)
        Hcond = (_H(pair.ravel() / pair.sum()) / math.log(2)) - Hd
        rows.append(dict(x=x, window=W, gaps=int(ngaps), mean_gap=round(mean, 4), H_gaps_bits=round(H, 4),
                         H_random_model=round(Hc, 4), H_hardy_littlewood=round(Hh, 4),
                         structure_bits=round(Hc - H, 4), hl_structure_bits=round(Hc - Hh, 4),
                         hl_minus_actual=round(Hh - H, 4), H_last_digit=round(Hd, 5),
                         H_next_digit_given_last=round(Hcond, 5),
                         same_last_digit_fraction=round(float(np.trace(pair) / pair.sum()), 4),
                         seconds=w["seconds"]))
        log(f"  10^{k}: {int(ngaps):,} gaps, structure {Hc - H:.4f} bits, HL {Hc - Hh:.4f}  [{w['seconds']} s]")
    return dict(rows=rows), rows


def hl_gap_information(limit=10**8):
    """D = sum over odd primes of E[f_p log2 f_p]: the bits of order per prime gap that the
    Hardy-Littlewood singular series implies in the limit x -> infinity (see docs/research/TIME_ENTROPY.md)."""
    P = simple_sieve(limit).astype(np.float64)
    P = P[P > 2]
    t = (1 / (P - 1)) * np.log(P / (P - 1)) + ((P - 2) / (P - 1)) * np.log(P * (P - 2) / (P - 1) ** 2)
    tail = 1 / (limit * math.log(limit))        # sum of 1/p^2 beyond the limit, an upper bound on the rest
    return dict(bits=round(math.fsum(t) / math.log(2), 9), nats=round(math.fsum(t), 9), primes_used=int(P.size),
                tail_bound_bits=float(f"{tail / math.log(2):.1e}"))


def fig_prime_entropy(path, rows, D):
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(16, 7.4), dpi=100)
    k = [math.log10(r["x"]) for r in rows]
    ax = axs[0]
    ax.plot(k, [r["H_random_model"] for r in rows], "s--", color=RED, lw=1.6, label="random gaps with the same average")
    ax.plot(k, [r["H_hardy_littlewood"] for r in rows], "^-", color=BLUE, lw=1.6, label="Hardy–Littlewood model")
    ax.plot(k, [r["H_gaps_bits"] for r in rows], "o", color=INK, ms=8, label="actual primes (every gap counted)")
    ax.set_xlabel("primes near 10^k (k)"); ax.set_ylabel("entropy of the gap to the next prime (bits)")
    ax.set_title("Prime gaps are less surprising than random gaps")
    ax.legend(fontsize=11, loc="lower right")
    _tag(ax, "Conjecture")
    ax = axs[1]
    ax.plot(k, [r["structure_bits"] for r in rows], "o-", color=AQUA, lw=2.2, ms=7, label="measured: random − actual")
    ax.plot(k, [r["hl_structure_bits"] for r in rows], "^--", color=BLUE, lw=1.6, ms=6,
            label="Hardy–Littlewood prediction at that size")
    ax.axhline(D["bits"], color=ORANGE, lw=1.6, ls=":")
    ax.text(7.2, D["bits"] + 0.004, f"limit if Hardy–Littlewood holds: D = {D['bits']:.7f} bits", color=ORANGE, fontsize=11)
    ax.plot(k, [2 - r["H_next_digit_given_last"] for r in rows], "s-", color=MUTED, lw=1.4, ms=5,
            label="last-digit memory: 2 − H(next digit | this digit)")
    ax.set_ylim(0, 0.14)
    ax.set_xlabel("primes near 10^k (k)"); ax.set_ylabel("bits of order per prime")
    ax.set_title("How much order each prime gap carries")
    ax.legend(fontsize=10.5, loc="lower left")
    _tag(ax, "Conjecture")
    fig.suptitle(f"E12 · Entropy of the primes themselves: every gap in windows near 10⁴ … 10{str(int(k[-1])).translate(str.maketrans('0123456789', '⁰¹²³⁴⁵⁶⁷⁸⁹'))}",
                 x=0.02, ha="left", fontsize=18, fontweight="bold", color=INK)
    fig.subplots_adjust(top=0.8, wspace=0.25)
    return _finish(fig, path)


# =========================================================== driver
def run(out="arrow", quick=False, log=print):
    t0 = time.perf_counter()
    os.makedirs(out, exist_ok=True)
    R = {}
    J = lambda n: os.path.join(out, n)
    log("E1 gas"); R["E1_gas"], gD = e1_gas(); fig_gas(J("te01_gas_arrow.jpg"), gD, R["E1_gas"])
    log("E2 cat"); R["E2_cat"], fr = e2_cat(); fig_cat(J("te02_cat_map.jpg"), J("te02_cat_map.gif"), fr, R["E2_cat"])
    log("E3 periods"); R["E3_periods"], rows = e3_periods(); fig_periods(J("te03_recurrence_primes.jpg"), rows, R["E3_periods"])
    log("E4 jarzynski"); R["E4_fluctuation"], Ws = e4_jarzynski(50_000 if quick else 200_000); fig_jarz(J("te04_fluctuation.jpg"), Ws, R["E4_fluctuation"])
    log("E5 ising"); R["E5_E6_ising"], iD = e5_ising(); fig_ising(J("te05_order_entropy.jpg"), iD, R["E5_E6_ising"])
    log("E7 observer"); R["E7_observer"], cv = e7_observer(gD); fig_observer(J("te06_observer.jpg"), cv, gD, R["E7_observer"])
    log("E8 decoherence"); R["E8_decoherence"], dD = e8_decoherence(); fig_decoherence(J("te07_decoherence.jpg"), dD, R["E8_decoherence"])
    log("E9 measurement"); R["E9_measurement"], mD = e9_measurement(); fig_measurement(J("te08_measurement.jpg"), mD, R["E9_measurement"])
    log("E10 emergence"); R["E10_emergence"], eD = e10_emergence(); fig_emergence(J("te09_emergence.jpg"), eD, R["E10_emergence"])
    log("E11 primon"); R["E11_primon"], pD = e11_primon(); fig_primon(J("te10_primon_gas.jpg"), pD, R["E11_primon"])
    log("E12 prime entropy"); R["E12_prime_entropy"], prow = e12_prime_entropy(10 if quick else 18, log=log)
    R["E12_prime_entropy"]["hl_limit_D"] = Dhl = hl_gap_information()
    fig_prime_entropy(J("te11_prime_entropy.jpg"), prow, Dhl)
    R["generated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    R["seconds"] = round(time.perf_counter() - t0, 1)
    with open(J("results.json"), "w", encoding="utf-8") as f:
        json.dump(R, f, ensure_ascii=False, indent=1, default=float)
    return R

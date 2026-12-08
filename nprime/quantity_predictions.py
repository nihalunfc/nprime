"""Testable predictions of the quantity of time (companion note to study Q1).

Every number in docs/paper/quantity-predictions/ is produced here:

    python -m nprime.quantity_predictions --out qp/            # about 1 minute
    python -m nprime.quantity_predictions --out qp/ --primes 1e10,1e11   # + prime-clock check

N_T = exp I(t; X_t), t uniform over the history (study Q1).
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np

GAMMA = 0.5772156649015329


# ----------------------------------------------------------------------------- P1 scale-free counters
def NT_scale_free(alpha: float, n: int = 200_000) -> float:
    """N_T for X_t = t^(alpha/2) Z, Z ~ N(0,1), t uniform on (0, 1]: free (alpha = 1) or anomalous
    diffusion read from the displacement. Independent of the duration and the diffusion constant.
    I = h(Y) - h(W) with Y = ln|X| = (alpha/2) ln t + W, W = ln|Z| and ln t ~ -Exp(1)."""
    from scipy.signal import fftconvolve

    w = np.linspace(-25.0, 6.0, n)
    dw = w[1] - w[0]
    fw = 2 * np.exp(-np.exp(2 * w) / 2) / math.sqrt(2 * math.pi) * np.exp(w)
    hW = -float(np.sum(fw * np.log(np.where(fw > 0, fw, 1.0)))) * dw
    fu = np.where(w <= 0, (2 / alpha) * np.exp(2 * w / alpha), 0.0)
    fy = np.clip(fftconvolve(fu, fw), 0, None) * dw
    m = fy > 1e-300
    hY = -float(np.sum(fy[m] * np.log(fy[m]))) * dw
    return math.exp(hY - hW)


# ----------------------------------------------------------------------------- P2 molecular motors
def randomness(rates) -> float:
    """Randomness parameter r = Var/mean^2 of the dwell time for sequential substeps."""
    k = np.asarray(rates, float)
    return float(np.sum(1 / k**2) / np.sum(1 / k) ** 2)


def NT_motor(n_mean: float, rates, G: int = 400) -> float:
    """Exact N_T of a stepping motor read from its step count over a window holding n_mean steps
    on average; each step is a sequence of exponential substeps with the given rates."""
    from scipy.linalg import expm

    ks = np.asarray(rates, float)
    m = len(ks)
    T = n_mean * float(np.sum(1 / ks))
    Kmax = int(2 * n_mean + 40)
    S = (Kmax + 1) * m
    Q = np.zeros((S, S))
    for K in range(Kmax + 1):
        for j in range(m):
            i = K * m + j
            Q[i, i] -= ks[j]
            if j < m - 1:
                Q[i, i + 1] += ks[j]
            elif K < Kmax:
                Q[i, (K + 1) * m] += ks[j]
    E = expm(Q * (T / G))
    p = np.zeros(S)
    p[0] = 1.0
    p = p @ expm(Q * (T / G / 2))
    P = []
    for _ in range(G):
        P.append(p.reshape(Kmax + 1, m).sum(1))
        p = p @ E
    P = np.array(P)
    P /= P.sum(1, keepdims=True)
    pk = P.mean(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        I = float(np.nansum(P * np.log(P / pk))) / G
    return math.exp(I)


def motor_rates_for(r: float) -> list[float]:
    """Four sequential substeps (1, 1, 1, c) with randomness r (needs 1/4 < r < 1)."""
    from scipy.optimize import brentq

    c = brentq(lambda c: randomness([1, 1, 1, c]) - r, 1e-3, 1.0)
    return [1.0, 1.0, 1.0, c]


def kinesin(ns=(100, 125, 175), rs=(0.33, 0.39, 0.45), dG_step=20.0):
    rows = []
    for n in ns:
        for r in rs:
            rows.append(dict(steps=n, r=r, NT_exact=NT_motor(n, motor_rates_for(r)),
                             NT_asym=math.sqrt(n / (2 * math.pi * r)),
                             ceiling=math.sqrt(n * dG_step / (4 * math.pi)),
                             efficiency_sq=2 / (r * dG_step)))
    return rows


# ----------------------------------------------------------------------------- P3 circadian clocks
def NT_wrapped_phase(T_days: float, tc_days: float, G: int = 4000, B: int = 720) -> float:
    """N_T of a free-running oscillator (period 1 day) read from its phase modulo one cycle, with
    phase diffusion such that <cos(phase error)> = exp(-t/tc)."""
    ts = (np.arange(G) + 0.5) / G * T_days
    th = (np.arange(B) + 0.5) / B * 2 * np.pi
    mu = (2 * np.pi * ts) % (2 * np.pi)
    var = 2 * ts / tc_days
    P = np.zeros((G, B))
    for k in range(-6, 7):
        d = th[None, :] - mu[:, None] + 2 * np.pi * k
        P += np.exp(-d * d / (2 * var[:, None])) / np.sqrt(var[:, None])
    P /= P.sum(1, keepdims=True)
    pk = P.mean(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        I = float(np.nansum(P * np.log(P / pk))) / G
    return math.exp(I)


def NT_unwrapped_phase(T_days: float, tc_days: float) -> float:
    """Same oscillator with a cycle counter: law L1 with J = 2 pi/day, D = 1/tc."""
    return math.sqrt(math.pi * T_days * tc_days)


def circadian(tcs=(100, 166, 300), Ts=(1, 3, 10, 30, 100, 1000)):
    return [dict(tc=tc, T=T, wrapped=NT_wrapped_phase(T, tc), unwrapped=NT_unwrapped_phase(T, tc))
            for tc in tcs for T in Ts]


# ----------------------------------------------------------------------------- P4 resonator clocks
def resonator_check(Q=50.0, kT=0.01, E0=1.0, M=4000, dt=0.01, T=1000.0, seed=1):
    """Langevin check of the resonator law: a self-sustained oscillator (omega = 1, damping 1/Q,
    thermal noise) has phase diffusion D = gamma kT/(4E) and beats sqrt(Sigma/4pi) by 2Q."""
    rng = np.random.default_rng(seed)
    w = 1.0
    g = w / Q
    x = np.full(M, math.sqrt(2 * E0))
    v = np.zeros(M)
    n = int(T / dt)
    s = math.sqrt(2 * g * kT * dt)
    prev = np.arctan2(-v / w, x)
    unw = np.zeros(M)
    steps = 0
    for i in range(n):
        E = 0.5 * v * v + 0.5 * w * w * x * x
        a = -w * w * x - g * v + g * v * (E0 / E)
        v = v + a * dt + s * rng.standard_normal(M)
        x = x + v * dt
        if i % 10 == 9:
            ph = np.arctan2(-v / w, x)
            unw += (ph - prev + np.pi) % (2 * np.pi) - np.pi
            prev = ph
            steps = i + 1
    D = float(np.var(unw - w * steps * dt)) / (2 * steps * dt)
    sigma = g * E0 / kT
    return dict(Q=Q, D=D, D_pred=g * kT / (4 * E0), ratio=math.sqrt((w * w / D) / sigma), two_Q=2 * Q)


def clock_examples():
    """Counter ceilings for real clocks (white frequency noise: var x(T) = sigma_y(1 s)^2 T)."""
    kB = 1.380649e-23
    out = {}
    # optical lattice clock, 4.8e-17/sqrt(tau) (Oelker et al. 2019), 1 day, 1 kW wall power at 300 K
    T = 86400.0
    NT = math.sqrt(T / (2 * math.pi)) / 4.8e-17
    Sigma = 1e3 * T / 300 / kB
    out["optical_clock"] = dict(NT=NT, ceiling=math.sqrt(Sigma / (4 * math.pi)),
                                ratio=NT / math.sqrt(Sigma / (4 * math.pi)))
    return out


# ----------------------------------------------------------------------------- P5 quantum records
def quantum_records(Ns=(1, 3, 7, 15), ps=(0.25, 0.5, 0.75, 1.0)):
    from .quantity import record_NT_quantum

    rows = []
    for N in Ns:
        for p in ps:
            q = 1 - p
            k = np.arange(N + 1)
            gram = float((q ** np.abs(k[:, None] - k[None, :])).sum())
            rows.append(dict(N=N, p=p, eE=record_NT_quantum(N, p), linear=1 + N * p,
                             renyi2=(N + 1) ** 2 / gram, renyi2_floor=(N + 1) * p / (2 - p)))
    return rows


# ----------------------------------------------------------------------------- P6 emergence exponents
CRITICAL = {  # (beta, gamma, nu, d) from standard references (conformal bootstrap / exact)
    "mean field (Curie-Weiss, Kuramoto)": (0.5, 1.0, None, None),
    "2D Ising": (0.125, 1.75, 1.0, 2),
    "3D Ising": (0.326419, 1.237075, 0.629971, 3),
    "3D XY": (0.34869, 1.3178, 0.67175, 3),
    "3D Heisenberg": (0.3689, 1.3960, 0.7112, 3),
    "2D percolation": (5 / 36, 43 / 18, 4 / 3, 2),
    "3D percolation": (0.4181, 1.793, 0.8765, 3),
}


def emergence_table():
    return [dict(system=k, onset_exponent=2 * b + g, d_nu=(d * nu if nu else None))
            for k, (b, g, nu, d) in CRITICAL.items()]


# ----------------------------------------------------------------------------- P8 cosmology
def cosmology(log10_SdS=122.50, S_now=3.1e104):
    tP = 5.391247e-44
    age = 13.787e9 * 365.25 * 86400
    S = 10**log10_SdS
    return dict(planck_per_hubble=math.sqrt(S / math.pi), counter_ceiling_dS=math.sqrt(S / (4 * math.pi)),
                records_dS=S / math.log(2), planck_times_since_bang=age / tP,
                counter_ceiling_now=math.sqrt(S_now / (4 * math.pi)),
                finest_counter_interval_now_s=age / math.sqrt(S_now / (4 * math.pi)),
                records_now=S_now / math.log(2))


# ----------------------------------------------------------------------------- P9 prime clock forecast
CLOCK = [(1e6, 0.7557088782773467), (1e7, 0.7418755787905563), (1e8, 0.7329267970350054),
         (1e9, 0.7254408023513158), (4e9, 0.7216621490302695)]  # study Q1, exact


def prime_forecast(targets=(1e10, 1e11, 1e12, 1e15, 1e18)):
    """Forecast N_T/pi(N) over [2, N] from the exact values to 4e9 with four fit forms; the spread
    is the stated uncertainty. Registered 2026-12-08 05:23 UTC before any computation above 4e9."""
    from scipy.optimize import curve_fit

    a = math.exp(GAMMA - 1)
    L = np.log([n for n, _ in CLOCK])
    r = np.array([v for _, v in CLOCK])
    forms = {
        "a+b/L^th": (lambda L, b, th: a + b / L**th, [1, 0.5]),
        "a+b/L+c/L^2": (lambda L, b, c: a + b / L + c / L**2, [1, 0]),
        "a+b lnL/L+c/L": (lambda L, b, c: a + b * np.log(L) / L + c / L, [1, 0]),
        "A+b/L": (lambda L, A, b: A + b / L, [0.6, 1]),
    }
    preds = {t: [] for t in targets}
    for f, p0 in forms.values():
        p, _ = curve_fit(f, L, r, p0=p0, maxfev=20000)
        for t in targets:
            preds[t].append(float(f(math.log(t), *p)))
    return [dict(N=t, mean=float(np.mean(v)), half_range=float((max(v) - min(v)) / 2 + 2e-4))
            for t, v in preds.items()]


def prime_clock_ratio(N: int, seg: int = 500_000_000) -> dict:
    """Exact N_T/pi(N) for t uniform on [2, N] (streamed; same statistic as quantity.prime_clock)."""
    from .sieve import primes_between

    lo, last, cnt, acc = 2, None, 0, 0.0
    while lo <= N:
        hi = min(lo + seg, N + 1)
        pr = primes_between(lo, hi).astype(np.int64)
        if len(pr):
            new = len(pr)
            if last is not None:
                pr = np.concatenate([[last], pr])
            g = np.diff(pr).astype(float)
            acc += float((g * np.log(g)).sum())
            cnt += new
            last = int(pr[-1])
        lo = hi
    tail = N + 1 - last
    acc += tail * math.log(tail) if tail > 1 else 0.0
    Lc = float(N + 1 - 2)
    I = math.log(Lc) - acc / Lc
    return dict(N=N, pi=cnt, NT_over_pi=math.exp(I) / cnt)


def run(out="quantity-predictions", primes=()):
    os.makedirs(out, exist_ok=True)
    res = dict(
        scale_free=[dict(alpha=a, NT=NT_scale_free(a)) for a in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)],
        arrow=dict(fixed_sample_90=2 * 1.2815515655446004**2,
                   sprt_mean_90=(1 - 2 * 0.1) * math.log(0.9 / 0.1)),
        kinesin=kinesin(),
        circadian=circadian(),
        resonator=resonator_check(),
        clocks=clock_examples(),
        quantum_records=quantum_records(),
        emergence=emergence_table(),
        cosmology=cosmology(),
        prime_forecast=prime_forecast(),
        prime_check=[prime_clock_ratio(int(float(n))) for n in primes],
    )
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(res, f, indent=1)
    figures(res, os.path.join(out, "figs"))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="quantity-predictions")
    ap.add_argument("--primes", default="", help="comma list, e.g. 1e10,1e11")
    a = ap.parse_args()
    res = run(a.out, [p for p in a.primes.split(",") if p])
    print(json.dumps(res, indent=1)[:4000])


def figures(res: dict, out: str):
    """Figure 1 of the note: (a) scale-free counters, (b) circadian clock with and without a
    cycle counter, (c) prime-clock forecast and checks."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out, exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    a = [r["alpha"] for r in res["scale_free"]]
    ax[0].plot(a, [r["NT"] for r in res["scale_free"]], "o-", color="#2a6fb0")
    ax[0].axvline(1, ls=":", c="grey")
    ax[0].set_xlabel(r"diffusion exponent $\alpha$ (MSD $\propto t^\alpha$)")
    ax[0].set_ylabel(r"$N_T$ (any duration)")
    ax[0].set_title("(a) free and anomalous diffusion", fontsize=10)
    for tc, col in ((100, "#9bbbe0"), (166, "#2a6fb0"), (300, "#123a66")):
        rows = [r for r in res["circadian"] if r["tc"] == tc]
        T = [r["T"] for r in rows]
        ax[1].loglog(T, [r["wrapped"] for r in rows], "o-", color=col, label=f"phase only, $\\tau_c$={tc} d")
        ax[1].loglog(T, [r["unwrapped"] for r in rows], "--", color=col)
    ax[1].set_xlabel("history length (days)")
    ax[1].set_ylabel(r"$N_T$")
    ax[1].set_title("(b) circadian clock: dashed = with a day counter", fontsize=10)
    ax[1].legend(fontsize=7)
    f = res["prime_forecast"]
    ax[2].errorbar([r["N"] for r in f], [r["mean"] for r in f], yerr=[r["half_range"] for r in f],
                   fmt="s", color="#d9822b", label="forecast (registered)")
    ax[2].semilogx([n for n, _ in CLOCK], [v for _, v in CLOCK], "o", color="#2a6fb0", label="exact (study Q1)")
    if res.get("prime_check"):
        ax[2].semilogx([r["N"] for r in res["prime_check"]], [r["NT_over_pi"] for r in res["prime_check"]],
                       "*", ms=11, color="#2e8b57", label="exact, checked after forecast")
    ax[2].axhline(math.exp(GAMMA - 1), ls=":", c="grey")
    ax[2].set_xlabel("N")
    ax[2].set_ylabel(r"$N_T/\pi(N)$")
    ax[2].set_title(r"(c) the primes as a clock; limit $e^{\gamma-1}$", fontsize=10)
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig1_predictions.pdf"))
    fig.savefig(os.path.join(out, "fig1_predictions.png"), dpi=160)
    plt.close(fig)

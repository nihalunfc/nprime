"""Altermagnet clocks with freely decaying magnons (altermagnet page, open part).

The page's clock law assumes a steady spin wave whose phase diffuses (quality factor Q). A
magnon excited once and left alone instead decays: its amplitude falls as e^{-Gamma t}, and a
readout with fixed noise sigma (relative to the starting amplitude) sees a phase error that
grows as var(t) = sigma^2 e^{2 Gamma t} / 2. The count of distinguishable instants N_T is then
set by sigma and the number of cycles before the signal is lost, n_life = wbar / (2 pi Gamma).

This computes N_T = exp I(t; theta_+, theta_-) with that variance, one hand (antiferromagnet)
against two hands (altermagnet, split Delta), and compares with a simple prediction:
one hand reads the phase within one turn, N_1 ~ 2 pi / (sqrt(2 pi e) sigma_eff); two hands add
the vernier, which unwraps turns while the beat error sigma / (Delta t) stays below half a turn.

    python -m nprime.altermagnet_decay -> docs/results/AM_decay.json
"""
import json
import math
import time
from pathlib import Path

import numpy as np

from .altermagnet import _wn_entropy


def snapshot_NT_var(wbar, Delta, var_fn, T, hands=2, M=512, G=None, sig0=0.05):
    G = G or int(min(100000, max(2000, 6 * wbar * T / sig0)))
    th = (np.arange(M) + 0.5) * 2 * np.pi / M
    ts = (np.arange(G) + 0.5) / G * T
    wp, wm = wbar + Delta / 2, wbar - Delta / 2
    Pm = np.zeros((M, M)) if hands == 2 else np.zeros(M)
    Hc = 0.0
    chunk = max(1, int(2e6 // M))
    cache = {}
    for s in range(0, G, chunk):
        tt = ts[s:s + chunk]
        var = np.minimum(np.maximum(var_fn(tt), 1e-10), 400.0)
        wind = 4 + int(3 * math.sqrt(var.max()))
        A = np.zeros((len(tt), M)); B = np.zeros((len(tt), M))
        for w in range(-wind, wind + 1):
            A += np.exp(-0.5 * (th[None, :] - ((wp * tt) % (2 * np.pi))[:, None] + 2 * np.pi * w) ** 2 / var[:, None])
            if hands == 2:
                B += np.exp(-0.5 * (th[None, :] - ((wm * tt) % (2 * np.pi))[:, None] + 2 * np.pi * w) ** 2 / var[:, None])
        A /= A.sum(1, keepdims=True)
        if hands == 2:
            B /= B.sum(1, keepdims=True)
            Pm += A.T @ B
        else:
            Pm += A.sum(0)
        for v in var:
            key = round(math.log(v), 2)
            if key not in cache:
                cache[key] = _wn_entropy(v)
            Hc += hands * cache[key]
    Pm /= G
    p = Pm[Pm > 0]
    H = float(-(p * np.log(p)).sum() + math.log((2 * np.pi / M) ** hands))
    return float(math.exp(H - Hc / G))


def best(wbar, Delta, sigma, Gamma, hands):
    var_fn = lambda t: 0.5 * sigma ** 2 * np.exp(2 * Gamma * t)
    t_life = math.log(1.0 / sigma) / Gamma          # amplitude falls to the noise level
    Ts = t_life * np.array([0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5])
    vals = [snapshot_NT_var(wbar, Delta, var_fn, T, hands, sig0=sigma) for T in Ts]
    i = int(np.argmax(vals))
    return dict(N=vals[i], T=float(Ts[i]), T_over_life=float(Ts[i] / t_life))


def run():
    t0 = time.time()
    rows = []
    wbar = 1.0
    for sigma in (0.1, 0.03):
        for n_life in (3, 10, 30):
            Gamma = wbar / (2 * math.pi * n_life)
            one = best(wbar, 0.0, sigma, Gamma, 1)
            # scan the split for two hands
            two = []
            for r in (0.02, 0.05, 0.1, 0.2, 0.4):
                b = best(wbar, r * wbar, sigma, Gamma, 2)
                b["r"] = r
                two.append(b)
            bt = max(two, key=lambda x: x["N"])
            rows.append(dict(sigma=sigma, n_life=n_life, one_hand=one, two_hands=bt, two_scan=two,
                             gain=bt["N"] / one["N"]))
            print(sigma, n_life, round(one["N"], 2), round(bt["N"], 2), bt["r"], round(bt["N"] / one["N"], 2), flush=True)
    return dict(rows=rows, seconds=time.time() - t0)


if __name__ == "__main__":
    r = run()
    out = Path(__file__).resolve().parents[1] / "docs" / "results" / "AM_decay.json"
    out.write_text(json.dumps(r, indent=1))

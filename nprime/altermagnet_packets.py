"""Study AM1, follow-up: clocks with many hands (packets of many spin-wave wavevectors).

Section D of study AM1 read the time from a snapshot of two chiral magnon phases. A packet of many
wavevectors carries many phases (hands) at once: theta_j(t) = omega_j t + sqrt(2D) W_j(t) mod 2 pi,
j = 1..h, independent phase noise, t uniform on [0, T]. The time count is N_T = exp I(t; theta_1..h).

With more than two hands the M^h grid of altermagnet.snapshot_NT is too big, so I is estimated by Monte
Carlo: I = E[log p(theta | t)] - E[log p(theta)], with p(theta) = (1/G) sum_g p(theta | t_g) on a fine
time grid. Checked against the exact two-hand grid value.

Questions:
  1. how the best count grows with the number of hands (equal spacing vs nested verniers);
  2. does the altermagnet still win once a packet is used? In a plain antiferromagnet different
     wavevectors already tick at different rates (dispersion), so a packet gives verniers anyway.
     Compare an antiferromagnet packet of h wavevectors (h hands) with the same packet in an
     altermagnet (2h hands: each wavevector split by Delta / omega = 6 %, MnTe's measured value).

python -m nprime.altermagnet_packets OUT -> OUT/AM_packets.json
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np

TWO_PI = 2 * np.pi


def _logwn(d, var, wind=2):
    """log wrapped-normal density of angle difference d (any real) with variance var (broadcast)."""
    d = (d + np.pi) % TWO_PI - np.pi
    acc = np.zeros(np.broadcast(d, var).shape)
    for w in range(-wind, wind + 1):
        acc += np.exp(-0.5 * (d + TWO_PI * w) ** 2 / var)
    return np.log(acc + 1e-300) - 0.5 * np.log(TWO_PI * var)


def count_mc(freqs, D, T, S=3000, G=None, seed=0):
    freqs = np.asarray(freqs, float)
    rng = np.random.default_rng(seed)
    t = rng.random(S) * T
    var_t = np.maximum(2 * D * t, 1e-12)
    th = freqs[None, :] * t[:, None] + rng.normal(size=(S, freqs.size)) * np.sqrt(var_t)[:, None]
    lc = _logwn(th - freqs[None, :] * t[:, None], var_t[:, None]).sum(1)
    sig_min = math.sqrt(2 * D * T / (2 * math.e))
    G = G or int(min(60000, max(800, 8 * freqs.max() * T / max(sig_min, 1e-9))))
    tg = (np.arange(G) + 0.5) / G * T
    vg = np.maximum(2 * D * tg, 1e-12)
    lm = np.empty(S)
    ch = max(1, int(2e7 // (G * freqs.size)))
    for s in range(0, S, ch):
        L = np.zeros((min(ch, S - s), G))
        for j, w in enumerate(freqs):
            L += _logwn(th[s:s + ch, j][:, None] - w * tg[None, :], vg[None, :])
        m = L.max(1, keepdims=True)
        lm[s:s + ch] = (m[:, 0] + np.log(np.exp(L - m).mean(1)))
    I = float(np.mean(lc - lm))
    se = float(np.std(lc - lm) / math.sqrt(S))
    return math.exp(I), se


def best_over_T(freqs, D, Ts, **kw):
    res = [(count_mc(freqs, D, T, **kw)[0], T) for T in Ts]
    return max(res), res


def run(out, Q=300.0):
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    wbar = 1.0
    D = wbar / (2 * Q)
    R = dict(Q=Q, wbar=wbar, D=D)
    # check against the exact two-hand grid
    from nprime.altermagnet import snapshot_NT
    chk = []
    for Delta, T in [(0.1, 200.0), (0.2, 600.0)]:
        ex = snapshot_NT(wbar, Delta, D, T)
        mc, se = count_mc([wbar + Delta / 2, wbar - Delta / 2], D, T, S=6000)
        chk.append(dict(Delta=Delta, T=T, exact=ex, mc=mc, mc_rel_se=se))
        print("check", chk[-1], flush=True)
    R["check_two_hands"] = chk
    Ts = np.geomspace(5, 3000, 11)
    rows = []
    for h in (1, 2, 3, 4, 6):
        for design in (("equal", "nested") if h > 2 else ("equal",)):
            best = None
            for r in (0.03, 0.06, 0.1, 0.15, 0.25):
                if h == 1 and r != 0.03:
                    continue
                if design == "equal":
                    fr = wbar * (1 + r * (np.arange(h) / max(h - 1, 1) - 0.5))
                else:          # nested verniers: offsets r, r^2/..., each hand slower by a factor 1/r
                    fr = wbar * np.concatenate([[1.0], 1 + np.cumprod(np.full(h - 1, r)) ])
                (N, T), _ = best_over_T(fr, D, Ts)
                if best is None or N > best["N_T"]:
                    best = dict(h=h, design=design, r=r, N_T=N, T_best=T)
            rows.append(best)
            print(best, f"{time.time() - t0:.0f}s", flush=True)
            json.dump(dict(R, hands=rows), open(os.path.join(out, "AM_packets.json"), "w"), indent=1)
    R["hands"] = rows
    # antiferromagnet packet vs altermagnet packet (MnTe split 6 %)
    cmp_rows = []
    for h in (1, 2, 3):
        for spread in (0.05, 0.15):
            base = wbar * (1 + spread * (np.arange(h) / max(h - 1, 1) - 0.5)) if h > 1 else np.array([wbar])
            afm = base
            alt = np.concatenate([base * 1.03, base * 0.97])
            (Na, Ta), _ = best_over_T(afm, D, Ts)
            (Nb, Tb), _ = best_over_T(alt, D, Ts)
            cmp_rows.append(dict(wavevectors=h, dispersion_spread=spread if h > 1 else 0.0, afm_hands=len(afm),
                                 afm_N_T=Na, alt_hands=len(alt), alt_N_T=Nb, gain=Nb / Na))
            print(cmp_rows[-1], flush=True)
            if h == 1:
                break
    R["afm_vs_alt_packets"] = cmp_rows
    R["status"] = "computation (independent phase diffusion per hand; Monte Carlo mutual information, checked against the exact 2-hand grid)"
    json.dump(R, open(os.path.join(out, "AM_packets.json"), "w"), indent=1)
    return R


if __name__ == "__main__":
    run(sys.argv[1])

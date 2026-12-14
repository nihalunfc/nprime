"""Independent reruns of the headline numbers of the quantity-of-time paper (Q1 v1.5).

Each number is recomputed by a method that shares no code with the original module
(nprime/quantity.py, second_law.py, instant_price.py, sieve.py):

  R1  unbiased-counter constant F0 = 1.14218: continuum integral of the scale-free mixture
      K | t ~ N(0, t), t ~ U(0, 1), by adaptive quadrature (original: lattice sums).
  R2  record law N_T/(N+1) -> e^{-h(p)/p}: exact finite-N record clock by a direct O(N^2) posterior
      (original: closed forms + Lean limit).
  R3  prime clock N_T/pi(N) at 1e7, 1e8, 1e9: own numpy byte sieve (original: Numba segmented sieve).
  R4  counting law excess: N_T - sqrt(J^2 T/4 pi D) -> about 0.36 for a driven ring, with the
      exact uniformisation code of time_stress (original: Skellam sums).
  R5  maximum-entropy constant e^{gamma-1}: N_T/n of n iid exponential gaps in the limit, by
      the closed form E[S ln S] = 1 - gamma for S ~ Exp(1) checked by quadrature.

Run: python -m nprime.time_rerun --out DIR [--quick]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np
from scipy import integrate

EULER_GAMMA = 0.5772156649015329


def r1_counter_constant():
    """I(t; K) for t ~ U(0,1), K | t ~ N(0, t). h(K|t) = 0.5 ln(2 pi e t), E over t:
    0.5 ln(2 pi e) - 1/2. Mixture density f(k) = int_0^1 phi(k; 0, t) dt."""
    def f(k):
        if k == 0:
            return math.inf
        val, _ = integrate.quad(lambda t: math.exp(-k * k / (2 * t)) / math.sqrt(2 * math.pi * t),
                                0, 1, limit=200, epsabs=1e-14, epsrel=1e-12)
        return val

    def integrand(k):
        v = f(k)
        return -2 * v * math.log(v) if v > 0 else 0.0  # symmetric, k > 0

    hmix, _ = integrate.quad(integrand, 0, 1, limit=400, epsabs=1e-13, epsrel=1e-12)
    h2, _ = integrate.quad(integrand, 1, 12, limit=400, epsabs=1e-13, epsrel=1e-12)
    hmix += h2
    hcond = 0.5 * math.log(2 * math.pi * math.e) - 0.5
    I = hmix - hcond
    return dict(I=I, F0=math.exp(I), paper=1.14218)


def r2_record_law(N=3000, ps=(0.2, 0.5, 0.8)):
    """Record clock: tick t in 0..N writes record r_t ~ Bernoulli(p); readout = written set up to
    t. Sufficient statistic for t given the readout: the last written index l (and t >= l, with
    no writes in (l, t]). Posterior over t given l: weight (1-p)^(t-l) for t in [l, N] (l = -1 if
    nothing written). I(t; X) computed by enumerating l."""
    out = []
    for p in ps:
        q = 1 - p
        # P(l, t) = (1/(N+1)) * p * q^(t-l)  for 0 <= l <= t ; P(-1, t) = q^(t+1)/(N+1)
        Hcond = 0.0  # H(t | l)
        Ht = math.log(N + 1)
        # for each l: weights over t = l..N
        for l in range(-1, N + 1):
            ks = np.arange(0, N - l + (0 if l >= 0 else 0))
            if l >= 0:
                w = p * q ** np.arange(0, N - l + 1) / (N + 1)
            else:
                w = q ** (np.arange(0, N + 1) + 1) / (N + 1)
            Z = w.sum()
            if Z <= 0:
                continue
            pw = w / Z
            pw = pw[pw > 0]
            Hcond += Z * float(-(pw * np.log(pw)).sum())
        I = Ht - Hcond
        h = -(p * math.log(p) + q * math.log(q))
        out.append(dict(p=p, N=N, NT=math.exp(I), ratio=math.exp(I) / (N + 1), limit=math.exp(-h / p)))
    return out


def r3_prime_clock(Ns=(10 ** 7, 10 ** 8, 10 ** 9)):
    rows = []
    Nmax = max(Ns)
    sieve = np.ones(Nmax + 2, dtype=np.bool_)
    sieve[:2] = False
    for i in range(2, int(math.isqrt(Nmax + 1)) + 1):
        if sieve[i]:
            sieve[i * i::i] = False
    for N in Ns:
        pr = np.flatnonzero(sieve[:N + 1])
        cells = np.diff(np.append(pr, N + 1)).astype(np.float64)
        L = float(N - 1)
        I = math.log(L) - float(np.sum(cells * np.log(cells))) / L
        rows.append(dict(N=N, pi=int(pr.size), NT_over_pi=math.exp(I) / pr.size))
    del sieve
    paper = {10 ** 7: 0.74188, 10 ** 8: 0.73293, 10 ** 9: 0.72544}
    for r in rows:
        r["paper"] = paper.get(r["N"])
    return rows


def r4_counter_excess(quick=False):
    from .time_stress import counter_NT, ring
    out = []
    for aff in (1.0, 3.0):
        a = math.exp(aff / 6); b = math.exp(-aff / 6)
        W, C = ring(3, a, b)
        for T in ((50, 200) if quick else (50, 200, 800)):
            NT, S, J, D = counter_NT(W, C, T, M=300, readout="K")
            out.append(dict(affinity=aff, T=T, NT=NT, law=math.sqrt(J * J * T / (4 * math.pi * D)),
                            excess=NT - math.sqrt(J * J * T / (4 * math.pi * D))))
    return out


def r5_maxent_constant():
    val, _ = integrate.quad(lambda s: s * math.log(s) * math.exp(-s), 0, math.inf)
    return dict(E_SlnS=val, one_minus_gamma=1 - EULER_GAMMA, NT_over_n=math.exp(-val),
                e_gamma_minus_1=math.exp(EULER_GAMMA - 1))


def run(out, quick=False, log=print):
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    R = {"study": "independent reruns of Q1 headline numbers"}
    R["R1"] = r1_counter_constant(); log(f"R1 F0 = {R['R1']['F0']:.6f} (paper 1.14218)")
    R["R2"] = r2_record_law(1000 if quick else 3000); log("R2 " + str([(r['p'], round(r['ratio'], 5), round(r['limit'], 5)) for r in R['R2']]))
    R["R5"] = r5_maxent_constant(); log(f"R5 {R['R5']}")
    R["R4"] = r4_counter_excess(quick); log("R4 " + str([(r['T'], round(r['excess'], 3)) for r in R['R4']]))
    R["R3"] = r3_prime_clock((10 ** 6, 10 ** 7) if quick else (10 ** 7, 10 ** 8, 10 ** 9))
    log("R3 " + str(R["R3"]))
    R["seconds"] = time.time() - t0
    with open(os.path.join(out, "TR_time_rerun.json"), "w") as f:
        json.dump(R, f, indent=1)
    return R


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="time_rerun")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    run(a.out, a.quick)

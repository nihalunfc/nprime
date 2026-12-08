"""Are the primes a most-ordered (lowest-entropy) structure?

Test: compare the entropy of the primes in exact windows with the maximum-entropy sequences
that obey the same divisibility constraints. Given only "no multiple of a prime <= z" and the
observed density, the maximum-entropy sequence is i.i.d. Bernoulli on the admissible integers
(the Cramer-Granville sieve model with sieving limit z); z = 1 is Cramer's unconstrained model.

Statistics, per gap, in nats (plug-in estimates):
  H_gap      entropy of the gap distribution
  H_cond     H(g_{n+1} | g_n), memory between consecutive gaps
  H_res{q}   H(p_{n+1} mod q | p_n mod q), residue memory (q = 3, 5, 7)
plus a deterministic low-entropy reference: the admissible integers thinned by a fixed rule.
"""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np


def small_primes(n):
    s = np.ones(n + 1, bool)
    s[:2] = False
    for i in range(2, int(n ** .5) + 1):
        if s[i]:
            s[i * i::i] = False
    return np.nonzero(s)[0]


def seg_primes(x, W):
    """All primes in [x, x + W) by a segmented sieve (x > sqrt(x + W))."""
    ps = small_primes(int(math.isqrt(x + W)) + 1)
    alive = np.ones(W, bool)
    for p in ps:
        st = (-x) % p
        if x + st == p:
            st += p
        alive[st::p] = False
    return x + np.nonzero(alive)[0]


def _H(c):
    c = np.asarray(c, float)
    c = c[c > 0]
    p = c / c.sum()
    return float(-(p * np.log(p)).sum())


def stats(pos):
    pos = np.asarray(pos, np.int64)
    g = np.diff(pos)
    _, c1 = np.unique(g, return_counts=True)
    h1 = _H(c1)
    _, c2 = np.unique(g[:-1] * 100000 + g[1:], return_counts=True)
    out = dict(n=int(len(g)), mean=float(g.mean()), H_gap=h1, H_cond=_H(c2) - h1)
    for q in (3, 5, 7):
        r = pos % q
        _, ct = np.unique(r[:-1] * q + r[1:], return_counts=True)
        _, cr = np.unique(r, return_counts=True)
        out[f"H_res{q}"] = _H(ct) - _H(cr)
    return out


_ADM = {}


def admissible(x, W, z):
    """Integers in [x, x + W) and the mask of those with no prime factor <= z (cached)."""
    key = (x, W, z)
    if key not in _ADM:
        _ADM.clear()
        adm = np.ones(W, bool)
        for p in (small_primes(z) if z >= 2 else []):
            adm[(-x) % p::p] = False
        _ADM[key] = adm
    return np.arange(x, x + W, dtype=np.int64), _ADM[key]


def sieve_model(x, W, density, z, rng):
    """Maximum-entropy sequence with the sieve constraints up to z and the given density."""
    n, adm = admissible(x, W, z)
    rho = density * W / adm.sum()
    return n[adm & (rng.random(W) < rho)]


def ordered_model(x, W, density, z):
    """A deterministic, low-entropy sequence with the same constraints and density: every k-th
    admissible integer (k chosen to match the density)."""
    n, adm = admissible(x, W, z)
    a = n[adm]
    step = max(1, int(round(len(a) / (density * W))))
    return a[::step]


def run(out="maxent_primes", quick=False, log=print):
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    scales = [(10 ** 7, 2 * 10 ** 7)] if quick else [(10 ** 7, 2 * 10 ** 7), (10 ** 9, 10 ** 8), (10 ** 11, 10 ** 8), (10 ** 12, 10 ** 8)]
    zs = [1, 2, 3, 5, 7, 13, 31, 101, 1009]
    seeds = 2 if quick else 6
    rng = np.random.default_rng(7)
    res = dict(study="ME1 primes against maximum-entropy sieve sequences", scales=[])
    for x, W in scales:
        pr = seg_primes(x, W)
        dens = len(pr) / W
        row = dict(x=x, W=W, primes=stats(pr), models=[], ordered=stats(ordered_model(x, W, dens, 13)))
        for z in zs:
            ss = [stats(sieve_model(x, W, dens, z, rng)) for _ in range(seeds)]
            m = {k: float(np.mean([s[k] for s in ss])) for k in ss[0]}
            sd = {k + "_sd": float(np.std([s[k] for s in ss], ddof=1)) for k in ss[0] if k.startswith("H")}
            row["models"].append(dict(z=z, **m, **sd))
        res["scales"].append(row)
        log(f"x={x:.0e} done {time.time()-t0:.0f}s")
    res["seconds"] = time.time() - t0
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(res, f, indent=1)
    return res

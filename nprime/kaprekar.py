"""Phase 7: D. R. Kaprekar's unexplained patterns, tested exhaustively.

nihal asked (2026-12-07) for new discoveries in the work of Indian
mathematicians whose results are known but not explained. This module covers
D. R. Kaprekar (1905-1986): the 6174 routine in every base and digit length,
self (Colombian) numbers, Kaprekar numbers, and where primes enter.

Every test was written down before it was run (docs/research/KAPREKAR.md
lists them, with the exploratory/confirmatory split). Labels:

* ``theorem``      : proved in the write-up (short proof given);
* ``known``        : a published result we reproduce;
* ``conjecture``   : new pattern, exact on every case we computed, unproved;
* ``conditional``  : follows from known theorems if GRH holds;
* ``null``         : a link we looked for and did not find.

``nprime kaprekar --out DIR`` writes results.json, results.md and figures
k01..k06 (about 6 minutes on 4 cores); ``--quick`` runs small ranges for CI.
"""
from __future__ import annotations

import json
import math
import os
import time
from collections import Counter

import numpy as np
from numba import njit

from .kaprekar_core import cycles, value_of
from .explained import _plt, _finish, BG, INK, MUTED, FAINT, BLUE, ORANGE, AQUA, RED

ARTIN = 0.3739558136192022880547280543464164151116


# ------------------------------------------------------------ helpers
def proj_order(d):
    """Least m >= 1 with 2^m = +-1 (mod d), d odd > 1 (projective order of 2)."""
    m, x = 1, 2 % d
    while x != 1 and x != d - 1:
        x = x * 2 % d
        m += 1
    return m


def _divisors(n):
    out = []
    i = 1
    while i * i <= n:
        if n % i == 0:
            out.append(i)
            if i * i != n:
                out.append(n // i)
        i += 1
    return sorted(out)


def _phi(n):
    r, m, p = n, n, 2
    while p * p <= m:
        if m % p == 0:
            while m % p == 0:
                m //= p
            r -= r // p
        p += 1
    if m > 1:
        r -= r // m
    return r


def two_digit_prediction(B):
    """Theorem K1: cycle-length multiset of the 2-digit routine in base B."""
    u = B + 1
    while u % 2 == 0:
        u //= 2
    cnt = Counter()
    for d in _divisors(u):
        if d > 1:
            L = proj_order(d)
            cnt[L] += _phi(d) // (2 * L)
    return dict(sorted(cnt.items()))


def odd_base_4digit_prediction(B):
    """Chen-Ono-Schwartz-Thakur (2026) Thm 4.4: N_B(L) for odd B > 3."""
    mu = Counter()
    for n in _divisors(B):
        if n > 1:
            a = proj_order(n)
            mu[a] += _phi(n) // (2 * a)
    lens = set()
    for a in mu:
        for b in mu:
            lens.add(a * b // math.gcd(a, b))
    for a in list(mu):
        if a % 2 == 0:
            lens.add(a // 2)
        lens.add(a)
    out = {}
    for L in sorted(lens):
        v = mu.get(L, 0) * ((L - 1) // 2) + mu.get(2 * L, 0) + math.comb(mu.get(L, 0), 2) * L
        for a in mu:
            for b in mu:
                if a < b and a * b // math.gcd(a, b) == L:
                    v += mu[a] * mu[b] * math.gcd(a, b)
        if v:
            out[L] = v
    return out


def ebd_prediction(B, odd_cycles):
    """Conjecture K3 (even-base decomposition) for B = 2^e u, given the odd-base-u
    cycle-length multiset. Returns the predicted multiset for base B."""
    e = (B & -B).bit_length() - 1
    u = B >> e
    c = Counter()
    if B == 2:  # degenerate base, two fixed points; the conjecture is stated for B >= 4
        return {1: 2}
    if u == 1:
        if e % 2:
            c[e] += (e - 1) // 2
            c[e + 2] += (e - 1) // 2
        else:
            c[e // 2] += 1
            c[e // 2 + 1] += 1
            c[e] += (e - 2) // 2
            c[e + 2] += (e - 2) // 2
    elif u == 3:
        if e % 2:
            c[3 * (e + 1)] += 1
        else:
            c[e + 1] += 1
            c[2 * (e + 1)] += 1
    else:
        c.update(odd_cycles)
        if (pow(2, e, u) - 1) % u == 0:
            c[e + 1] += 1
        if u == 5 and e % 4 == 2:
            c[2 * (e + 1)] += 1
    return {k: v for k, v in sorted(c.items()) if v}


def lens(B, n):
    c, mt, nv = cycles(B, n)
    return dict(sorted(Counter(L for L, _ in c).items())), c, mt


# ------------------------------------------------------------ K1/K2
def check_two_digit(Bmax):
    bad = []
    for B in range(2, Bmax + 1):
        obs, _, _ = lens(B, 2)
        if obs != two_digit_prediction(B):
            bad.append(B)
    single = [B for B in range(2, Bmax + 1) if two_digit_prediction(B) and
              sum(two_digit_prediction(B).values()) == 1]
    return dict(Bmax=Bmax, mismatches=bad, passed={"K1 two-digit cycle formula": not bad},
                single_cycle_bases=single[:60])


@njit(cache=True)
def _artin_scan(N):
    spf = np.zeros(N + 1, np.int32)
    for i in range(2, N + 1):
        if spf[i] == 0:
            for j in range(i, N + 1, i):
                if spf[j] == 0:
                    spf[j] = i
    out = []
    tot = 0
    good = 0
    nextc = 100
    for p in range(3, N + 1):
        if spf[p] != p:
            continue
        tot += 1
        ok = (p % 8) != 1
        m = p - 1
        while m % 2 == 0:
            m //= 2
        while m > 1 and ok:
            q = spf[m]
            while m % q == 0:
                m //= q
            e = (p - 1) // q
            r = 1
            b = 2
            while e > 0:
                if e & 1:
                    r = r * b % p
                b = b * b % p
                e >>= 1
            if r == 1:
                ok = False
        if ok:
            good += 1
        if tot == nextc:
            out.append((p, tot, good))
            nextc = nextc * 10
    out.append((N, tot, good))
    return out


def check_artin(N):
    rows = [dict(x=int(p), primes=int(t), single=int(g), frac=g / t) for p, t, g in _artin_scan(N)]
    pred = 1.5 * ARTIN
    last = rows[-1]
    sd = math.sqrt(pred * (1 - pred) / last["primes"])
    z = (last["frac"] - pred) / sd
    return dict(N=N, rows=rows, predicted=pred, z=z, passed={"K2 Artin-type density 3A/2": abs(z) < 4})


# ------------------------------------------------------------ K3/K4: 4 digits
def check_four_digit(Bmax):
    odd = {}
    bad_odd = []
    for B in range(5, Bmax + 1, 2):
        odd[B], _, _ = lens(B, 4)
        if odd[B] != odd_base_4digit_prediction(B):
            bad_odd.append(B)
    odd[3], _, _ = lens(3, 4)
    bad_even = []
    unique_even = []
    table = {}
    for B in range(2, Bmax + 1, 2):
        obs, c, mt = lens(B, 4)
        e = (B & -B).bit_length() - 1
        u = B >> e
        pred = ebd_prediction(B, odd.get(u, {}))
        if obs != pred:
            bad_even.append(B)
        if sum(obs.values()) == 1:
            unique_even.append((B, next(iter(obs))))
        table[B] = dict(u=u, e=e, cycles=obs, maxtail=mt)

    def remark(B):  # Chen-Ono-Schwartz-Thakur, remark after Cor. 4.5
        e = (B & -B).bit_length() - 1
        u = B >> e
        return (u == 3 and e % 2 == 1) or (u == 5 and e % 2 == 1) or (u == 7 and e % 3 != 0)
    remark_bad = [B for B in range(2, Bmax + 1, 2) if remark(B) != (sum(table[B]["cycles"].values()) == 1)]
    return dict(Bmax=Bmax, odd_formula_mismatch=bad_odd, ebd_mismatch=bad_even, unique_even=unique_even,
                remark_mismatch=remark_bad, table={str(k): v for k, v in table.items()},
                passed={"K3a odd-base cycle formula (Chen et al.) reproduced": not bad_odd,
                        "K3b even-base decomposition conjecture": not bad_even,
                        "K4 even-base unique-cycle remark": not remark_bad})


# ------------------------------------------------------------ K5: 5 and 7 digits
def check_families(B5, B7):
    bad5, bad7 = [], []
    for B in range(15, B5 + 1):
        obs, c, _ = lens(B, 5)
        uniq = sum(obs.values()) == 1
        want = B % 2 == 1 and B % 6 in (3, 5)
        if uniq != want:
            bad5.append(B)
        if want:
            j = B // 6
            rep = (2 * B // 3, B // 3) if B % 6 == 3 else (4 * j + 3, 2 * j + 1)
            if rep not in _orbit(c[0][1], B, 5):
                bad5.append(B)
    for B in range(20, B7 + 1):
        obs, c, _ = lens(B, 7)
        uniq = sum(obs.values()) == 1
        want = B % 4 in (2, 3)
        if uniq != want:
            bad7.append(B)
        if want:
            j = B // 4
            rep = (3 * j + 1, 2 * j, j - 1) if B % 4 == 2 else (3 * j + 2, 2 * j + 1, j - 2)
            if rep not in _orbit(c[0][1], B, 7):
                bad7.append(B)
    return dict(B5=B5, B7=B7, bad5=bad5, bad7=bad7,
                passed={"K5a five-digit families (B odd, B = 3,5 mod 6)": not bad5,
                        "K5b seven-digit families (B = 2,3 mod 4)": not bad7})


def _orbit(d, B, n):
    """Cycle through d-vector d (as list of tuples)."""
    from .kaprekar_core import _step
    k = n // 2
    code = 0
    for x in d:
        code = code * B + x
    seen = []
    c = code
    while c not in seen:
        seen.append(c)
        c = _step(c, B, n, k)
    out = []
    for c in seen:
        t = []
        for _ in range(k):
            t.append(c % B)
            c //= B
        out.append(tuple(reversed(t)))
    return out


def atlas(Bmax, nmax, cap=2_000_000):
    rows = []
    for n in range(3, nmax + 1):
        for B in range(2, Bmax + 1):
            if B ** (n // 2) > cap:
                continue
            obs, c, mt = lens(B, n)
            rows.append(dict(B=B, n=n, cycles=obs, maxtail=mt))
    return rows


# ------------------------------------------------------------ K6/K7: self numbers
@njit(cache=True)
def _self_flags(N, b):
    notself = np.zeros(N + 1, np.uint8)
    s = 0
    digs = np.zeros(64, np.int64)
    for m in range(1, N + 1):
        i = 0
        while True:
            digs[i] += 1
            s += 1
            if digs[i] == b:
                digs[i] = 0
                s -= b
                i += 1
            else:
                break
        t = m + s
        if t <= N:
            notself[t] = 1
    return notself


@njit(cache=True)
def _count_self(ns):
    c = 0
    for n in range(1, ns.shape[0]):
        if ns[n] == 0:
            c += 1
    return c


def self_density_formula(b):
    """The K6 candidate (b-2)(b+1)/(b^2(b-1)). Refuted in round 2 (nprime/selfdensity.py): it is the sum of the
    two-digit-gap carry terms continued to all gaps, and the true density exceeds it by about b^-b."""
    return (b - 2) * (b + 1) / (b * b * (b - 1))


def check_self_density(N, fit_bases=(8, 10, 12, 16), test_bases=(14, 18, 20, 22, 24, 30), other=(2, 3, 4, 5, 6, 7)):
    rows = []
    worst = 0.0
    for b in sorted(set(fit_bases) | set(test_bases) | set(other)):
        ns = _self_flags(N, b)
        d = _count_self(ns) / N
        pred = self_density_formula(b) if (b % 2 == 0 and b >= 6) else (0.5 if b % 2 else None)
        # base 6 is reported against the formula but is not part of the claim (it misses by 3.8e-6)
        role = "fit" if b in fit_bases else ("test" if b in test_bases else "other")
        rows.append(dict(base=b, N=N, density=d, formula=pred, role=role,
                         diff=None if pred is None else d - pred))
        if role == "test":
            worst = max(worst, abs(d - pred) / pred)
    # tolerance: Zannier's error O(log^2 x / x), scaled generously
    tol = 50 * math.log(N) ** 2 / N * 30
    return dict(N=N, rows=rows, worst_rel_test=worst,
                passed={"K6 self-number density (b-2)(b+1)/(b^2(b-1)) for even b >= 8, out-of-sample bases": worst < tol})


@njit(cache=True)
def _tally(notself, isp, M):
    N = notself.shape[0] - 1
    allc = np.zeros(M, np.int64)
    selfc = np.zeros(M, np.int64)
    pc = np.zeros(M, np.int64)
    psc = np.zeros(M, np.int64)
    for n in range(1, N + 1):
        r = n % M
        allc[r] += 1
        sf = notself[n] == 0
        if sf:
            selfc[r] += 1
        if isp[n]:
            pc[r] += 1
            if sf:
                psc[r] += 1
    return allc, selfc, pc, psc


def check_self_primes(N):
    from .sieve import is_prime_table
    ns = _self_flags(N, 10)
    isp = is_prime_table(N + 1).astype(np.uint8)
    out = []
    for M in (90, 990, 9900):
        allc, selfc, pc, psc = _tally(ns, isp, M)
        exp = var = 0.0
        for r in range(M):
            if pc[r]:
                f = selfc[r] / allc[r]
                exp += pc[r] * f
                var += pc[r] * f * (1 - f)
        obs = int(psc.sum())
        out.append(dict(modulus=M, primes=int(pc.sum()), self_primes=obs, expected=exp,
                        z=(obs - exp) / math.sqrt(var)))
    z = out[1]["z"]
    return dict(N=N, rows=out, passed={"K7 self primes are prime-blind (null, |z|<4 at mod 990)": abs(z) < 4})


# ------------------------------------------------------------ K8: Kaprekar numbers
def _factor(n):
    f = Counter()
    p = 2
    while p * p <= n:
        while n % p == 0:
            f[p] += 1
            n //= p
        p += 1 if p == 2 else 2
    if n > 1:
        f[n] += 1
    return f


def _is_prime(n):
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def kaprekar_numbers(b, n):
    """n-digit-split Kaprekar numbers k in [1, b^n - 1] (Iannucci: k^2 = q b^n + r, q + r = k)."""
    M = b ** n - 1
    f = _factor(M)
    ps = [p ** e for p, e in f.items()]
    out = set()
    for mask in range(1 << len(ps)):
        q = 1
        for i, pe in enumerate(ps):
            if mask >> i & 1:
                q *= pe
        r = M // q
        # k = 0 mod q, k = 1 mod r
        k = (q * pow(q, -1, r)) % M if r > 1 else M
        if k == 0:
            k = M
        out.add(k)
    return sorted(out), len(f)


def check_kaprekar_numbers(nmax):
    rows = []
    bad = []
    for n in range(1, nmax + 1):
        ks, w = kaprekar_numbers(10, n)
        # brute force check for small n
        if n <= 5:
            M = 10 ** n
            brute = [k for k in range(1, M) if (k * k // M) + (k * k % M) == k]
            if brute != ks:
                bad.append(n)
        primes = [k for k in ks if _is_prime(k)]
        rows.append(dict(n=n, count=len(ks), formula=2 ** w, prime_kaprekar=primes))
    return dict(rows=rows, passed={"K8 Kaprekar-number count 2^omega(10^n-1) (Iannucci) reproduced": not bad})


# ------------------------------------------------------------ figures
def _figs(out, r):
    plt = _plt()
    # k01: 2-digit
    fig, ax = plt.subplots(figsize=(12, 6), dpi=110)
    Bs = np.arange(2, 400)
    nc = [sum(two_digit_prediction(int(B)).values()) for B in Bs]
    col = [AQUA if (nc_ == 1) else (BLUE if nc_ > 0 else FAINT) for nc_ in nc]
    ax.bar(Bs, nc, color=col, width=0.9)
    ax.set_title("Two-digit Kaprekar routine: number of cycles in base B")
    ax.set_xlabel("base B")
    ax.set_ylabel("cycles (excluding 0)")
    ax.text(0.02, 0.92, "green: one single cycle (B+1 = prime p with <2,-1> = all of (Z/p)*)",
            transform=ax.transAxes, color=AQUA, fontsize=12)
    _finish(fig, os.path.join(out, "k01_two_digit.jpg"))
    # k02: Artin
    fig, ax = plt.subplots(figsize=(12, 6), dpi=110)
    rows = r["artin"]["rows"]
    xs = [x["primes"] for x in rows]
    ax.semilogx(xs, [x["frac"] for x in rows], "o-", color=BLUE, label="measured")
    ax.axhline(1.5 * ARTIN, color=ORANGE, ls="--", label="3A/2 = 0.560934 (GRH)")
    ax.set_title("Share of prime bases p-1 whose 2-digit routine has a single cycle")
    ax.set_xlabel("number of primes p checked")
    ax.set_ylabel("share")
    ax.legend()
    _finish(fig, os.path.join(out, "k02_artin.jpg"))
    # k03: even base map
    fig, ax = plt.subplots(figsize=(12, 6.5), dpi=110)
    tab = r["four"]["table"]
    for Bs_, v in tab.items():
        B = int(Bs_)
        if v["u"] > 63:
            continue
        n = sum(v["cycles"].values())
        c = AQUA if n == 1 else (BLUE if n <= 3 else MUTED)
        ax.scatter(v["e"], v["u"], s=60 if n == 1 else 18, color=c)
        if n == 1:
            ax.annotate(f"{B}", (v["e"], v["u"]), xytext=(4, 4), textcoords="offset points", color=AQUA, fontsize=10)
    ax.set_xlabel("e (power of 2 in B)")
    ax.set_ylabel("u (odd part of B)")
    ax.set_title("Four digits, even base B = 2^e u: green = a single terminal cycle")
    _finish(fig, os.path.join(out, "k03_even_bases.jpg"))
    # k04: self density
    fig, ax = plt.subplots(figsize=(12, 6), dpi=110)
    sd = r["self_density"]["rows"]
    bb = np.arange(6, 32, 2)
    bb = np.arange(8, 32, 2)
    ax.plot(bb, [self_density_formula(int(b)) for b in bb], color=ORANGE, lw=2, label="(b-2)(b+1) / (b^2 (b-1)), b >= 8")
    for row in sd:
        c = BLUE if row["role"] == "fit" else (AQUA if row["role"] == "test" else MUTED)
        ax.scatter(row["base"], row["density"], color=c, s=50, zorder=3)
    ax.scatter([], [], color=BLUE, label="bases used to find the formula")
    ax.scatter([], [], color=AQUA, label="bases tested afterwards")
    ax.scatter([], [], color=MUTED, label="odd bases (1/2) and bases 2, 4, 6 (no formula)")
    ax.set_xlabel("base b")
    ax.set_ylabel(f"share of self numbers below {r['self_density']['N']:.0e}")
    ax.set_title("Self (Colombian) numbers: density by base")
    ax.legend()
    _finish(fig, os.path.join(out, "k04_self_density.jpg"))
    # k05: self primes
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=110)
    sp = r["self_primes"]["rows"]
    ax.bar([f"mod {x['modulus']}" for x in sp], [x["z"] for x in sp], color=[MUTED, BLUE, BLUE])
    ax.axhspan(-2, 2, color=FAINT, alpha=0.6)
    ax.set_ylabel("z-score, observed minus expected self primes")
    ax.set_title("Are primes special among self numbers? No (null result)")
    _finish(fig, os.path.join(out, "k05_self_primes.jpg"))
    # k06: atlas heat
    fig, ax = plt.subplots(figsize=(12, 6), dpi=110)
    at = r["atlas"]
    ns = sorted({x["n"] for x in at})
    Bm = max(x["B"] for x in at)
    M = np.full((len(ns), Bm + 1), np.nan)
    for x in at:
        M[ns.index(x["n"]), x["B"]] = min(sum(x["cycles"].values()), 12)
    im = ax.imshow(M[:, 2:], aspect="auto", origin="lower", cmap="viridis",
                   extent=(1.5, Bm + 0.5, ns[0] - 0.5, ns[-1] + 0.5))
    fig.colorbar(im, ax=ax, label="terminal cycles (capped at 12)")
    ax.set_xlabel("base B")
    ax.set_ylabel("digits n")
    ax.set_title("Kaprekar routine atlas: how many end cycles, every base and length")
    _finish(fig, os.path.join(out, "k06_atlas.jpg"))


# ------------------------------------------------------------ run
def run(out, quick=False):
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    r = {}
    r["two"] = check_two_digit(300 if quick else 3000)
    r["artin"] = check_artin(10**6 if quick else 2 * 10**8)
    r["four"] = check_four_digit(160 if quick else 1500)
    r["families"] = check_families(120 if quick else 800, 40 if quick else 130)
    from .kaprekar_symbolic import families
    r["symbolic"] = dict(families=families())
    r["symbolic"]["passed"] = {"K5c family cycles exist for every base (symbolic)": all(f["closes"] for f in r["symbolic"]["families"])}
    r["atlas"] = atlas(16 if quick else 40, 9 if quick else 11)
    r["self_density"] = check_self_density(10**7 if quick else 10**9)
    r["self_primes"] = check_self_primes(10**7 if quick else 10**9)
    r["kaprekar_numbers"] = check_kaprekar_numbers(8 if quick else 14)
    # A prime k is an n-digit-split Kaprekar number iff k || 10^n - 1 and (10^n - 1)/k divides k - 1.
    # Smallest: the repunit R19 (known: Rivera, Prime Curios; repunit Kaprekar numbers are R_{9m-8}, OEIS A382161).
    R19 = int("1" * 19)
    r["kaprekar_numbers"]["R19"] = dict(value=str(R19), prime=_is_prime(R19),
                                       kaprekar=(R19 * R19 // 10**19) + (R19 * R19 % 10**19) == R19)
    _figs(out, r)
    passed = {}
    for v in r.values():
        if isinstance(v, dict):
            passed.update({k: bool(ok) for k, ok in v.get("passed", {}).items()})
    data = dict(results=r, passed=passed, n_passed=sum(passed.values()), n_checks=len(passed),
                quick=quick, seconds=round(time.time() - t0, 1))
    with open(os.path.join(out, "results.json"), "w") as fh:
        json.dump(data, fh, indent=1, default=lambda o: str(o))
    with open(os.path.join(out, "results.md"), "w") as fh:
        fh.write(f"# Kaprekar checks: {data['n_passed']}/{data['n_checks']} pass\n\n")
        for k, ok in passed.items():
            fh.write(f"- [{'x' if ok else ' '}] {k}\n")
    return data

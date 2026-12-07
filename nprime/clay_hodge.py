"""Clay study: the Hodge conjecture, checked by exact counting on examples.

Nothing here proves or disproves the Hodge conjecture. Every number is an
exact integer count (no floating point enters any classification), and every
statement in the write-up carries one label: Proven (published theorem),
Exact (computed here, no error), Reproduction (an exact computation that
matches a published value), Open, New observation (exact count, not a proof).

The objects
-----------
Fermat variety X_m^n : x_0^m + ... + x_{n+1}^m = 0 in P^{n+1}, n = 2k even.
By Weil/Katz/Ogus/Shioda its primitive middle cohomology splits into
one-dimensional eigenspaces indexed by characters a = (a_0..a_{n+1}),
1 <= a_i <= m-1, sum a_i = 0 (mod m). The eigenspace of a lies in H^{p,q}
with q + 1 = sum(a_i)/m, and it consists of Hodge classes iff

    sum_i ((t * a_i) mod m) = (k+1) m     for every t coprime to m.

Because every eigenspace is a line, the dimension of the space of primitive
Hodge classes equals the number of such "Hodge characters".

Classification used here (all permutation invariant):
  * pairs      : the indices split into pairs with a_i + a_j = m. These are
                 classes of linear subspaces (Shioda 1979, Ran 1980) - algebraic.
  * n=4 only   :
      pair+S   : contains one pair a_i + a_j = m, the other four form a
                 non-pair Hodge character of a Fermat surface,
      split33  : no pair, but a = (b0,b1,b2 | c0,c1,c2) with both
                 (b0,b1,b2,-sum b) and (c0,c1,c2,-sum c) Hodge characters of
                 a Fermat surface (Shioda's inductive structure, case P2).
    pair+S and split33 classes are algebraic: surface Hodge classes are
    algebraic (Lefschetz (1,1)), and Shioda's inductive structure carries
    products of algebraic classes to X_m^4.
  * residual   : Hodge characters reached by none of the one-step reductions.
    For these the Hodge conjecture needs a deeper argument (Shioda's
    quasi-decomposition P_m, Aoki's work for m = p^2, ...), and for some m
    (e.g. m = 33, da Silva 2021) Shioda's programme is known to fail.

Figures h01..h07 and clay_hodge.json are written by ``run(out)``.
"""
from __future__ import annotations

import json
import math
import os
import time
from math import gcd, comb, factorial

import numpy as np
from numba import njit

from .explained import BG, INK, MUTED, FAINT, BLUE, ORANGE, AQUA, RED, _plt, _finish, _note


# --------------------------------------------------------------------------
# primes / small arithmetic
# --------------------------------------------------------------------------

def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    f = 3
    while f * f <= n:
        if n % f == 0:
            return False
        f += 2
    return True


def units(m: int) -> np.ndarray:
    return np.array([t for t in range(1, m) if gcd(t, m) == 1], dtype=np.int64)


# --------------------------------------------------------------------------
# 1. Hodge numbers of smooth hypersurfaces (Griffiths residues / Jacobian ring)
# --------------------------------------------------------------------------

def _poly_pow(base, e):
    out = [1]
    for _ in range(e):
        new = [0] * (len(out) + len(base) - 1)
        for i, x in enumerate(out):
            if x:
                for j, y in enumerate(base):
                    new[i + j] += x * y
        out = new
    return out


def hypersurface_hodge(n: int, d: int) -> dict:
    """Exact Hodge numbers h^{p,n-p} of the middle cohomology of a smooth
    degree-d hypersurface in P^{n+1}.

    Griffiths: H^{p,q}_prim = R_{(q+1)d-(n+2)} with R the Jacobian ring; for
    any smooth X its Hilbert series is ((1 - t^{d-1})/(1 - t))^{n+2}
    (complete intersection of n+2 partials of degree d-1). Add 1 to h^{k,k}
    when n = 2k for the hyperplane power."""
    coeffs = _poly_pow([1] * (d - 1), n + 2) if d >= 2 else [1]
    h = []
    for p in range(n, -1, -1):
        q = n - p
        deg = (q + 1) * d - (n + 2)
        v = coeffs[deg] if 0 <= deg < len(coeffs) else 0
        h.append(v)
    # h is listed as h^{n,0}, h^{n-1,1}, ..., h^{0,n}
    if n % 2 == 0:
        h[n // 2] += 1
    return {"h": h, "b_mid": sum(h)}


def euler_char_hypersurface(n: int, d: int) -> int:
    """chi(X) for a smooth degree-d hypersurface in P^{n+1} (classical):
    chi = ((1-d)^{n+2} - 1)/d + n + 2."""
    return ((1 - d) ** (n + 2) - 1) // d + n + 2


def chi_from_hodge(n: int, d: int) -> int:
    """Euler characteristic from b_i: b_{2i}=1 off the middle (Lefschetz),
    odd b_i = 0 off the middle, middle from the Hodge numbers."""
    b_mid = hypersurface_hodge(n, d)["b_mid"]
    other = sum(1 for i in range(0, 2 * n + 1, 2) if i != n)
    return other + (-1) ** n * b_mid


# --------------------------------------------------------------------------
# 2. Fermat characters: exact enumeration
# --------------------------------------------------------------------------

def primitive_count(m: int, n: int) -> int:
    """#{a in [1,m-1]^{n+2}: sum = 0 mod m} = ((m-1)^{n+2} + (-1)^n (m-1))/m."""
    return ((m - 1) ** (n + 2) + (-1) ** n * (m - 1)) // m


@njit(cache=True)
def _is_hodge(v, L, m, U):
    half = (L // 2) * m
    for ui in range(U.shape[0]):
        t = U[ui]
        s = 0
        for i in range(L):
            s += (t * v[i]) % m
        if s != half:
            return False
    return True


@njit(cache=True)
def _perm_weight(v, L, fact):
    w = fact[L]
    run = 1
    for i in range(1, L):
        if v[i] == v[i - 1]:
            run += 1
        else:
            w //= fact[run]
            run = 1
    w //= fact[run]
    return w


@njit(cache=True)
def _surface_counts(m, U, fact):
    """Return (hodge, pairs) counts (with multiplicity) for X_m^2, and the
    number of unordered (sorted) exceptional tuples."""
    v = np.zeros(4, np.int64)
    hodge = 0
    pairs = 0
    exc_sorted = 0
    for a0 in range(1, m):
        for a1 in range(a0, m):
            for a2 in range(a1, m):
                a3 = 2 * m - a0 - a1 - a2  # t = 1 forces sum = 2m
                if a3 < a2 or a3 > m - 1:
                    continue
                v[0] = a0; v[1] = a1; v[2] = a2; v[3] = a3
                if not _is_hodge(v, 4, m, U):
                    continue
                w = _perm_weight(v, 4, fact)
                hodge += w
                if a0 + a1 == m or a0 + a2 == m or a0 + a3 == m:
                    pairs += w
                else:
                    exc_sorted += 1
    return hodge, pairs, exc_sorted


@njit(cache=True)
def _surf_hodge4(b0, b1, b2, m, U):
    s = (b0 + b1 + b2) % m
    if s == 0:
        return False
    b3 = m - s
    half = 2 * m
    for ui in range(U.shape[0]):
        t = U[ui]
        if (t * b0) % m + (t * b1) % m + (t * b2) % m + (t * b3) % m != half:
            return False
    return True


@njit(cache=True)
def _fourfold_counts(m, U, fact):
    """Counts (with multiplicity) of Hodge characters of X_m^4 by type:
    [total, all-pairs, pair+exceptional-surface, split33, residual] and the
    number of sorted residual tuples."""
    v = np.zeros(6, np.int64)
    out = np.zeros(6, np.int64)
    S = 3 * m
    # 10 ways to split 6 indices into two triples containing index 0
    trip = np.array([[0, 1, 2], [0, 1, 3], [0, 1, 4], [0, 1, 5], [0, 2, 3],
                     [0, 2, 4], [0, 2, 5], [0, 3, 4], [0, 3, 5], [0, 4, 5]])
    for a0 in range(1, m):
        for a1 in range(a0, m):
            s1 = a0 + a1
            if s1 + 4 * a1 > S:
                break
            for a2 in range(a1, m):
                s2 = s1 + a2
                if s2 + 3 * a2 > S:
                    break
                for a3 in range(a2, m):
                    s3 = s2 + a3
                    if s3 + 2 * a3 > S:
                        break
                    for a4 in range(a3, m):
                        a5 = S - s3 - a4
                        if a5 < a4:
                            break
                        if a5 > m - 1:
                            continue
                        v[0] = a0; v[1] = a1; v[2] = a2; v[3] = a3; v[4] = a4; v[5] = a5
                        if not _is_hodge(v, 6, m, U):
                            continue
                        w = _perm_weight(v, 6, fact)
                        out[0] += w
                        # complementary pairs
                        haspair = False
                        for i in range(6):
                            for j in range(i + 1, 6):
                                if v[i] + v[j] == m:
                                    haspair = True
                        if haspair:
                            # perfect matching into 3 complementary pairs?
                            pm = False
                            for j in range(1, 6):
                                if v[0] + v[j] != m:
                                    continue
                                rest = np.empty(4, np.int64)
                                c = 0
                                for k in range(1, 6):
                                    if k != j:
                                        rest[c] = v[k]; c += 1
                                if (rest[0] + rest[1] == m and rest[2] + rest[3] == m) or \
                                   (rest[0] + rest[2] == m and rest[1] + rest[3] == m) or \
                                   (rest[0] + rest[3] == m and rest[1] + rest[2] == m):
                                    pm = True
                            if pm:
                                out[1] += w
                            else:
                                out[2] += w
                            continue
                        found = False
                        for r in range(10):
                            i0 = trip[r, 0]; i1 = trip[r, 1]; i2 = trip[r, 2]
                            c = 0
                            cc = np.empty(3, np.int64)
                            for k in range(6):
                                if k != i0 and k != i1 and k != i2:
                                    cc[c] = v[k]; c += 1
                            if _surf_hodge4(v[i0], v[i1], v[i2], m, U) and \
                               _surf_hodge4(cc[0], cc[1], cc[2], m, U):
                                found = True
                                break
                        if found:
                            out[3] += w
                        else:
                            out[4] += w
                            out[5] += 1
    return out


_FACT = np.array([factorial(i) for i in range(9)], dtype=np.int64)


def surface_stats(m: int) -> dict:
    U = units(m)
    hodge, pairs, exc_sorted = _surface_counts(m, U, _FACT)
    lines_rank = 3 * (m - 1) * (m - 2) + (1 if m % 2 == 0 else 0)
    return dict(m=m, prim=primitive_count(m, 2), hodge=int(hodge), pairs=int(pairs),
                exceptional=int(hodge - pairs), exceptional_sorted=int(exc_sorted),
                rho=int(hodge) + 1, rho_lines_formula=lines_rank + 1,
                h11=hypersurface_hodge(2, m)["h"][1], b2=hypersurface_hodge(2, m)["b_mid"])


def fourfold_stats(m: int) -> dict:
    U = units(m)
    o = _fourfold_counts(m, U, _FACT)
    return dict(m=m, prim=primitive_count(m, 4), hodge=int(o[0]), pairs=int(o[1]),
                pair_plus_surface=int(o[2]), split33=int(o[3]), residual=int(o[4]),
                residual_sorted=int(o[5]),
                h22=hypersurface_hodge(4, m)["h"][2], b4=hypersurface_hodge(4, m)["b_mid"])


def residual_examples(m: int, limit: int = 5) -> list:
    """A few sorted residual fourfold characters (pure Python, for the record)."""
    U = list(units(m))
    ex = []

    def hod(v):
        L = len(v)
        return all(sum((t * x) % m for x in v) == (L // 2) * m for t in U)

    from itertools import combinations_with_replacement, combinations
    for c in combinations_with_replacement(range(1, m), 5):
        a5 = 3 * m - sum(c)
        if a5 < c[-1] or a5 > m - 1:
            continue
        v = list(c) + [a5]
        if not hod(v):
            continue
        if any(v[i] + v[j] == m for i in range(6) for j in range(i + 1, 6)):
            continue
        ok = False
        for T in combinations(range(6), 3):
            if 0 not in T:
                continue
            b = [v[i] for i in T]
            cc = [v[i] for i in range(6) if i not in T]
            sb = sum(b) % m
            sc = sum(cc) % m
            if sb and sc and hod(b + [m - sb]) and hod(cc + [m - sc]):
                ok = True
                break
        if not ok:
            ex.append(v)
            if len(ex) >= limit:
                break
    return ex


# brute force reference (tests / cross-check)
def brute_force(m: int, n: int) -> dict:
    from itertools import product
    U = list(units(m))
    L = n + 2
    tot = hod = 0
    for v in product(range(1, m), repeat=L):
        if sum(v) % m:
            continue
        tot += 1
        if all(sum((t * x) % m for x in v) == (L // 2) * m for t in U):
            hod += 1
    return dict(prim=tot, hodge=hod)


# --------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------

def _prime_colors(ms):
    return [BLUE if is_prime(m) else (AQUA if (gcd(m, 6) == 1) else ORANGE) for m in ms]


def h01_hodge_numbers(path):
    plt = _plt()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 7.2), dpi=110)
    ds = list(range(1, 13))
    H = [hypersurface_hodge(2, d)["h"] for d in ds]
    h20 = np.array([h[0] for h in H]); h11 = np.array([h[1] for h in H])
    a1.bar(ds, h20, color=ORANGE, label="h^{2,0} (never Hodge)")
    a1.bar(ds, h11, bottom=h20, color=AQUA, label="h^{1,1} (the only place Hodge classes live)")
    a1.bar(ds, h20, bottom=h20 + h11, color=BLUE, label="h^{0,2} (mirror of h^{2,0})")
    a1.set_yscale("log")
    a1.set_xlabel("degree d of the surface in 3-dimensional projective space")
    a1.set_ylabel("dimension (log scale)")
    a1.set_title("Surfaces: the middle cohomology splits in three")
    a1.legend(loc="upper left")
    _note(a1, "K3 surface (d=4): 1, 20, 1", xy=(4, 23), xytext=(0.6, 45), color=INK)
    a1.set_xticks(ds)
    # fourfolds: middle row
    ds2 = [3, 4, 5, 6, 7, 8]
    cols = [BLUE, AQUA, INK, ORANGE, RED, MUTED]
    for d, c in zip(ds2, cols):
        h = hypersurface_hodge(4, d)["h"]
        a2.plot(range(5), np.maximum(h, 0.8), "-o", color=c, label=f"d = {d}: " + ", ".join(map(str, h)))
    a2.set_yscale("log")
    a2.set_xticks(range(5))
    a2.set_xticklabels(["h^{4,0}", "h^{3,1}", "h^{2,2}", "h^{1,3}", "h^{0,4}"])
    a2.set_ylabel("dimension (log scale; 0 drawn at the bottom)")
    a2.set_title("Fourfolds in P^5: middle Hodge numbers")
    a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), fontsize=9.5, ncol=2)
    fig.text(0.01, 0.01, "Takeaway: the 'Hodge' slot h^{k,k} is only one piece of the middle cohomology, and the other pieces grow faster.",
             color=MUTED, fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    _finish(fig, path)


def h02_character_test(path):
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(15, 6.2), dpi=110, sharey=True)
    m = 6
    examples = [((1, 5, 2, 4), "pairs up: 1+5=6, 2+4=6", AQUA),
                ((1, 3, 4, 4), "no pair adds to 6 - an 'exceptional' class", ORANGE),
                ((1, 1, 4, 6 - 0) if False else (1, 1, 5, 5), "pairs up: 1+5, 1+5", AQUA)]
    examples[2] = ((1, 1, 1, 3), "t=1 gives 1, t=5 gives 3 - NOT Hodge (an h^{2,0} piece)", RED)
    for ax, (a, lab, col) in zip(axes, examples):
        ts = [1, 5]
        vals = []
        for t in ts:
            parts = [((t * x) % m) / m for x in a]
            vals.append(parts)
        for j, (t, parts) in enumerate(zip(ts, vals)):
            bottom = 0
            for i, p in enumerate(parts):
                ax.bar(j, p, bottom=bottom, color=col, edgecolor=BG, lw=2, width=0.6)
                ax.text(j, bottom + p / 2, f"{(t * a[i]) % m}/6", ha="center", va="center", fontsize=11, color=BG)
                bottom += p
            ax.text(j, bottom + 0.06, f"sum = {sum(parts):g}", ha="center", color=INK)
        ax.axhline(2, color=MUTED, ls="--", lw=1)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["t = 1", "t = 5"])
        ax.set_title(f"a = {a}", fontsize=15)
        ax.text(0.5, -0.17, lab, transform=ax.transAxes, ha="center", color=col, fontsize=12)
        ax.set_ylim(0, 3.4)
    axes[0].set_ylabel("sum of fractional parts <t a_i / 6>")
    fig.text(0.01, 0.885, "Each bar stacks the four fractions <t a_i / 6>. Dashed line: a Hodge class needs the sum to be 2 for every t.",
             color=MUTED, fontsize=12)
    fig.suptitle("How to test one 'character' of the Fermat sextic surface x^6+y^6+z^6+w^6 = 0", x=0.01, ha="left",
                 fontsize=17, fontweight="bold", color=INK)
    fig.text(0.01, 0.01, "Takeaway: a character is a Hodge class exactly when every twist t (coprime to 6) gives the same sum, 2. Pure integer arithmetic, no approximation.",
             color=MUTED, fontsize=12)
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    _finish(fig, path)


def h03_picard(path, S, published):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(14, 7.6), dpi=110)
    ms = np.array([s["m"] for s in S])
    ax.plot(ms, [s["b2"] for s in S], color=MUTED, lw=1.5, label="b2: all of the middle cohomology")
    ax.plot(ms, [s["h11"] for s in S], color=FAINT, lw=4, label="h^{1,1}: where Hodge classes could live")
    ax.plot(ms, [s["rho_lines_formula"] for s in S], color=BLUE, lw=1.5, ls="--",
            label="classes from lines: 3(m-1)(m-2)+1+[m even]")
    ax.scatter(ms, [s["rho"] for s in S], c=_prime_colors(ms), s=36, zorder=4,
               label="Picard number of the Fermat surface (exact count)")
    ax.axhline(1, color=RED, lw=1.5, label="a generic surface of degree >= 4: 1 (Noether-Lefschetz)")
    pm = [k for k in published if k <= ms.max()]
    ax.scatter(pm, [published[k] for k in pm], s=150, facecolors="none", edgecolors=INK, lw=1.5, zorder=5,
               label="published value (all match)")
    ax.set_yscale("log")
    ax.set_xlabel("degree m of the Fermat surface  x^m + y^m + z^m + w^m = 0")
    ax.set_ylabel("dimension (log scale)")
    ax.set_title("Fermat surfaces have huge numbers of Hodge classes; generic surfaces have one")
    for m0 in (6, 12):
        s = S[m0 - ms[0]]
        _note(ax, f"m={m0}: rho={s['rho']} > lines {s['rho_lines_formula']}", xy=(m0, s["rho"]),
              xytext=(m0 + 3, s["rho"] / 6), color=ORANGE, fontsize=11)
    ax.legend(loc="upper left", fontsize=11)
    ax.text(0.99, 0.02, "dot colours: blue = prime m, aqua = other m coprime to 6, orange = m shares a factor with 6",
            transform=ax.transAxes, ha="right", color=MUTED, fontsize=10)
    fig.text(0.01, 0.01, "Takeaway: for prime m (and m coprime to 6) every Hodge class comes from lines; for m divisible by 2 or 3 there are extra ones.",
             color=MUTED, fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    _finish(fig, path)


def h04_exceptional_surface(path, S):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(14, 7), dpi=110)
    ms = np.array([s["m"] for s in S])
    ex = np.array([s["exceptional"] for s in S])
    ax.bar(ms, ex, color=_prime_colors(ms), width=0.75)
    for m, e in zip(ms, ex):
        if e == 0:
            ax.text(m, 1, "0", ha="center", va="bottom", fontsize=8, color=BLUE if is_prime(m) else AQUA)
    ax.set_xlabel("degree m")
    ax.set_ylabel("number of exceptional Hodge characters")
    ax.set_title("Hodge classes of Fermat surfaces that do NOT come in pairs a_i + a_j = m")
    from matplotlib.patches import Patch
    ms2 = ms[(ms % 2 == 0) & np.array([is_prime(int(m) // 2) and m >= 14 for m in ms])]
    ax.scatter(ms2, 24 * (ms2 - 2), color=INK, marker="_", s=260, lw=2.5, zorder=5, label="value 24(m-2) for m = 2p (p prime)")
    ms3 = ms[(ms % 3 == 0) & np.array([is_prime(int(m) // 3) and m >= 15 for m in ms])]
    ax.scatter(ms3, 8 * (ms3 - 3), color=RED, marker="_", s=260, lw=2.5, zorder=5, label="value 8(m-3) for m = 3p (p prime)")
    h, l = ax.get_legend_handles_labels()
    ax.legend(handles=[Patch(color=BLUE, label="m prime"), Patch(color=AQUA, label="m composite, coprime to 6"),
                       Patch(color=ORANGE, label="m divisible by 2 or 3")] + h, loc="upper left")
    fig.text(0.01, 0.01, "Takeaway: zero exactly when m <= 4 or m is coprime to 6 (Shioda 1982), reproduced exactly; every prime gives zero.",
             color=MUTED, fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    _finish(fig, path)


def h05_fourfold_types(path, F):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(15, 7.6), dpi=110)
    ms = np.array([f["m"] for f in F])
    keys = [("pairs", BLUE, "three pairs a_i+a_j=m (linear subspaces)"),
            ("pair_plus_surface", AQUA, "one pair + exceptional surface class"),
            ("split33", ORANGE, "3+3 split into two surface classes"),
            ("residual", RED, "none of these one-step reductions")]
    bottom = np.zeros(len(ms))
    for k, c, lab in keys:
        v = np.array([f[k] for f in F], float)
        frac = v / np.array([f["hodge"] for f in F], float)
        ax.bar(ms, frac, bottom=bottom, color=c, label=lab, width=0.8)
        bottom += frac
    for m in ms:
        if is_prime(m):
            ax.text(m, 1.01, "p", ha="center", va="bottom", color=BLUE, fontsize=10, fontweight="bold")
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("degree m of the Fermat fourfold  x_0^m + ... + x_5^m = 0   ('p' = prime)")
    ax.set_ylabel("share of all Hodge characters")
    ax.set_title("Fermat fourfolds: where each Hodge class comes from", pad=16)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), fontsize=11, ncol=4, columnspacing=1.0)
    fig.text(0.01, 0.01, "Takeaway: for prime m every Hodge class is a sum of linear-subspace pieces (all blue). Composite m need more machinery.",
             color=MUTED, fontsize=12)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    _finish(fig, path)


def h06_residual(path, F):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(15, 7.2), dpi=110)
    ms = np.array([f["m"] for f in F])
    res = np.array([f["residual"] for f in F])
    cols = []
    for m in ms:
        cols.append(BLUE if is_prime(m) else (AQUA if gcd(m, 6) == 1 else ORANGE))
    ax.bar(ms, np.maximum(res, 0.6), color=cols, width=0.75)
    ax.set_yscale("log")
    ax.set_ylim(0.5, max(res.max() * 3, 10))
    for m, r in zip(ms, res):
        if r == 0:
            ax.text(m, 0.62, "0", ha="center", va="bottom", fontsize=8, color=INK)
    ax.axvspan(1.5, 20.5, color=FAINT, alpha=0.5, lw=0)
    ax.text(11, 4, "m <= 20: Hodge conjecture proven\nfor every n (Shioda 1979)", ha="center", va="center", color=INK, fontsize=11)
    for m0, lab, yt in ((25, "m = 25 = 5^2:\nproven (Aoki 1987)", 1.5e3), (33, "m = 33: Shioda's\nmethod fails\n(da Silva 2021)", 60)):
        if m0 in ms:
            r = res[list(ms).index(m0)]
            _note(ax, lab, xy=(m0, max(r, 0.6)), xytext=(2, yt), color=INK, fontsize=10,
                  bbox=dict(fc=BG, ec="none", pad=1))
    m5 = np.array([m for m in ms if m % 5 == 0 and gcd(int(m), 6) == 1 and m > 5])
    if len(m5):
        ax.plot(m5, 144 * (m5 - 5), color=AQUA, lw=1.2, ls="--", label="144(m-5): every aqua bar sits on this line")
    ax.set_xlabel("degree m")
    ax.set_ylabel("residual Hodge characters (log scale; '0' marked)")
    ax.set_title("Fourfold Hodge classes not reached by one-step reductions")
    from matplotlib.patches import Patch
    h, l = ax.get_legend_handles_labels()
    ax.legend(handles=[Patch(color=BLUE, label="m prime (always 0)"), Patch(color=AQUA, label="composite, coprime to 6"),
                       Patch(color=ORANGE, label="divisible by 2 or 3")] + h, loc="upper left")
    fig.text(0.01, 0.01, "Takeaway: a non-zero bar is NOT a counterexample - it marks where simple arguments stop and harder ones (or open questions) begin.",
             color=MUTED, fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    _finish(fig, path)


def h07_fraction(path, S, F):
    plt = _plt()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 7), dpi=110)
    for ax, D, key, title, n in ((a1, S, "h11", "surfaces (n = 2)", 2), (a2, F, "h22", "fourfolds (n = 4)", 4)):
        ms = np.array([d["m"] for d in D])
        frac = np.array([d["hodge"] / d["prim"] for d in D])
        hk = np.array([(d[key] - 1) / d["prim"] for d in D])
        ax.plot(ms, hk, color=MUTED, lw=1.5, label="h^{k,k} share (upper limit for any surface/fourfold)")
        ax.scatter(ms, frac, c=_prime_colors(ms), s=34, zorder=4, label="Fermat: Hodge share (exact)")
        pr = ms[[is_prime(int(m)) and m >= 3 for m in ms]]
        if n == 2:
            ax.plot(pr, [3 * (p - 1) * (p - 2) / primitive_count(p, 2) for p in pr], color=BLUE, lw=1,
                    label="primes: 3(p-1)(p-2)/#all  ~ 3/p")
        ax.set_yscale("log")

        ax.set_xlabel("degree m")
        ax.set_ylabel("fraction of primitive middle classes")
        ax.set_title(f"The Hodge fraction, {title}")
        ax.legend(loc="upper right", fontsize=10)
    fig.text(0.01, 0.045, "Compare: a very general hypersurface of the same degree (m >= 4 for surfaces, m >= 3 for fourfolds) has share 0 - no primitive Hodge classes at all (Noether-Lefschetz).",
             color=RED, fontsize=11.5)
    fig.text(0.01, 0.01, "Takeaway: Hodge classes are a shrinking sliver; generic varieties have none beyond the obvious, Fermat ones keep a few % - the special examples where the conjecture can be tested.",
             color=MUTED, fontsize=11.5)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    _finish(fig, path)


# --------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------

# Published values used as checks (see docs/research/CLAY_HODGE.md):
#  rho(X_m^2): m=3: 7 (cubic surface), m=4: 20 (Fermat quartic, Mizukami 1975),
#  m=5,7,11,13: 37, 91, 271, 397 (Schuett-Shioda-van Luijk 2010),
#  m=6: 86, m=8: 176, m=9: 217 (Aoki 1983, as quoted in arXiv:2607.17387).
PUBLISHED_RHO = {3: 7, 4: 20, 5: 37, 6: 86, 7: 91, 8: 176, 9: 217, 11: 271, 13: 397}


def run(out: str, quick: bool = False, log=print) -> dict:
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    p = lambda name: os.path.join(out, name)
    R = {"labels": "Proven / Exact / Reproduction / Open / New observation (exact count, not a proof)"}

    # --- hypersurface Hodge numbers
    hs = {}
    for n in (1, 2, 3, 4, 6):
        for d in range(1, 13):
            h = hypersurface_hodge(n, d)
            hs[f"n{n}_d{d}"] = dict(h=h["h"], b_mid=h["b_mid"], chi=euler_char_hypersurface(n, d),
                                    chi_from_hodge=chi_from_hodge(n, d),
                                    symmetric=h["h"] == h["h"][::-1])
    R["hypersurface_hodge"] = hs
    R["checks"] = dict(
        K3_h11=hypersurface_hodge(2, 4)["h"][1],
        cubic_surface_h11=hypersurface_hodge(2, 3)["h"][1],
        quintic3_h21=hypersurface_hodge(3, 5)["h"][1],
        cubic4_h=hypersurface_hodge(4, 3)["h"],
        all_symmetric=all(v["symmetric"] for v in hs.values()),
        all_chi_match=all(v["chi"] == v["chi_from_hodge"] for v in hs.values()),
    )
    log("h01"); h01_hodge_numbers(p("h01_hodge_numbers.png"))
    log("h02"); h02_character_test(p("h02_character_test.png"))

    # --- surfaces
    M2 = 40 if quick else 200
    S = [surface_stats(m) for m in range(2, M2 + 1)]
    R["surfaces"] = S
    R["surface_checks"] = dict(
        published_rho={k: dict(published=v, computed=S[k - 2]["rho"]) for k, v in PUBLISHED_RHO.items()},
        published_all_match=all(S[k - 2]["rho"] == v for k, v in PUBLISHED_RHO.items()),
        pairs_equal_lines_formula_minus1=all(s["pairs"] + 1 == s["rho_lines_formula"] for s in S),
        exceptional_zero_iff_m_le4_or_coprime6=all((s["exceptional"] == 0) == (s["m"] <= 4 or gcd(s["m"], 6) == 1) for s in S),
        primes_all_zero=all(s["exceptional"] == 0 for s in S if is_prime(s["m"])),
        brute_force_m_le_8=all(brute_force(m, 2) == dict(prim=S[m - 2]["prim"], hodge=S[m - 2]["hodge"]) for m in range(2, 9)),
    )
    # exceptional count as a function of m: residue classes mod 12 (new observation check)
    R["surface_exceptional_by_m"] = {s["m"]: s["exceptional"] for s in S}
    log("h03"); h03_picard(p("h03_picard_fermat_surfaces.png"), S, PUBLISHED_RHO)
    log("h04"); h04_exceptional_surface(p("h04_exceptional_surface.png"), S)

    # --- fourfolds
    M4 = 40 if quick else 150
    F = []
    tl = time.time()
    for m in range(2, M4 + 1):
        F.append(fourfold_stats(m))
        if not quick and time.time() - t0 > 360:
            log(f"time budget reached at m={m}")
            break
    R["fourfold_seconds"] = round(time.time() - tl, 1)
    R["fourfolds"] = F
    R["fourfold_checks"] = dict(
        brute_force_m_le_6=all(brute_force(m, 4) == dict(prim=F[m - 2]["prim"], hodge=F[m - 2]["hodge"]) for m in range(2, 7)),
        primes_all_pairs=all(f["hodge"] == f["pairs"] for f in F if is_prime(f["m"])),
        m4_all_pairs=F[2]["hodge"] == F[2]["pairs"],
        residual_zero_m_le_20=all(f["residual"] == 0 for f in F if f["m"] <= 20),
        m_with_residual=[f["m"] for f in F if f["residual"] > 0],
        m_coprime6_with_residual=[f["m"] for f in F if f["residual"] > 0 and gcd(f["m"], 6) == 1],
        m_nonpairs=[f["m"] for f in F if f["hodge"] != f["pairs"]],
    )
    # New observation: m coprime to 6 -> residual = 144(m-5) if 5 | m, m > 5, else 0.
    def _pred(m):
        return 144 * (m - 5) if (m % 5 == 0 and m > 5) else 0
    obs = {f["m"]: dict(residual=f["residual"], predicted=_pred(f["m"])) for f in F if gcd(f["m"], 6) == 1}
    if not quick:
        for m in range(F[-1]["m"] + 1, 201):
            if gcd(m, 6) == 1 and time.time() - t0 < 480:
                f = fourfold_stats(m)
                obs[m] = dict(residual=f["residual"], predicted=_pred(m))
    R["new_observation_coprime6"] = dict(
        statement="For m coprime to 6, the number of Hodge characters of X_m^4 not reached by the one-step "
                  "reductions (pairs, pair+surface, 3+3 split) equals 144(m-5) if 5 | m and m > 5, and 0 otherwise",
        m_checked=sorted(obs), holds_for_all=all(v["residual"] == v["predicted"] for v in obs.values()),
        values={m: v["residual"] for m, v in obs.items() if v["residual"]})
    # surface exceptional counts for m = 2p, 3p (reproduces the delta terms of the Aoki/Heijne formula)
    E = R["surface_exceptional_by_m"]
    R["surface_2p_3p"] = dict(
        m_2p_equal_24_m_minus_2=[m for m in E if m % 2 == 0 and is_prime(m // 2) and m // 2 > 3 and E[m] == 24 * (m - 2)],
        m_2p_not_equal=[m for m in E if m % 2 == 0 and is_prime(m // 2) and m // 2 > 3 and E[m] != 24 * (m - 2)],
        m_3p_equal_8_m_minus_3=[m for m in E if m % 3 == 0 and is_prime(m // 3) and m // 3 > 3 and E[m] == 8 * (m - 3)],
        m_3p_not_equal=[m for m in E if m % 3 == 0 and is_prime(m // 3) and m // 3 > 3 and E[m] != 8 * (m - 3)])
    R["residual_examples"] = {m: residual_examples(m, 3) for m in R["fourfold_checks"]["m_with_residual"][:6]}
    log("h05"); h05_fourfold_types(p("h05_fourfold_types.png"), F)
    log("h06"); h06_residual(p("h06_fourfold_residual.png"), F)
    log("h07"); h07_fraction(p("h07_hodge_fraction.png"), S, F)

    R["seconds"] = round(time.time() - t0, 1)
    with open(p("clay_hodge.json"), "w") as fh:
        json.dump(R, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return R

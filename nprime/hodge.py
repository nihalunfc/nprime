"""Hodge classes on Fermat varieties, diagonal K3 surfaces and CM abelian varieties.

Study H1 (Clay problem track): computational checks around the Hodge conjecture.
Nothing here proves or disproves the conjecture. Everything is exact integer
arithmetic on characters (Shioda's description of the cohomology of Fermat
varieties), so every count is a theorem-level computation of a known object;
the interpretation of the counts is labelled in docs/research/HODGE.md.

Fermat variety X_d^n : x_0^d + ... + x_{n+1}^d = 0 in P^{n+1}.
Its primitive middle cohomology splits into 1-dimensional eigenspaces V(a),
a = (a_0..a_{n+1}), 1 <= a_i <= d-1, sum a_i = 0 mod d (length l = n+2).
V(a) lies in H^{n-q,q} with q = sum(a_i)/d - 1.
For n = 2k, V(a) is spanned by a rational Hodge class iff for every unit t mod d
    sum_i <t a_i> = (k+1) d             (<x> = x mod d in 1..d-1).
A Hodge character is *pair-decomposable* if its entries split into pairs a+b = d
(classes of linear subspaces). The inductive structure (Shioda-Katsura) makes a
character algebraic if it splits into Hodge sub-blocks that are algebraic; blocks
of length 2 (pairs) and 4 (Fermat surfaces: Lefschetz (1,1)) always are.
We call a Hodge character an *atom* if it has no proper even-length Hodge
sub-block, and its *width* w(a) = min over block decompositions of the largest
block. w <= 4 means "algebraic by Lefschetz (1,1) + inductive structure alone".
"""
from __future__ import annotations

from math import factorial, gcd

import numpy as np
from numba import njit


def units(d):
    return np.array([t for t in range(1, d) if gcd(t, d) == 1], dtype=np.int64)


# ---------------------------------------------------------------- Hodge numbers
def hodge_numbers(d, n):
    """Primitive Hodge numbers h^{n-q,q}_prim of X_d^n by counting characters (DP)."""
    l = n + 2
    # count sequences of length l in [1,d-1] with given sum
    cnt = np.zeros(l * (d - 1) + 1, dtype=object)
    cnt[0] = 1
    for _ in range(l):
        new = np.zeros_like(cnt)
        for s in range(len(cnt)):
            if cnt[s]:
                for a in range(1, d):
                    if s + a < len(new):
                        new[s + a] += cnt[s]
        cnt = new
    return [int(cnt[(q + 1) * d]) if (q + 1) * d < len(cnt) else 0 for q in range(n + 1)]


def hodge_numbers_formula(d, n):
    """Independent check: Hirzebruch's generating function for smooth degree-d hypersurfaces."""
    import sympy as sp
    y, z = sp.symbols("y z")
    # sum_{p,q} h^{p,q}_prim y^p z^{p+q+1} = ((1+z)^{d-1} - (1-yz)^{d-1})... use the standard
    # formula: H(y,z) = ((1+y)^{d-1} - (1+z)^{d-1}) / ((1+z)^d y - (1+y)^d z)
    H = ((1 + y) ** (d - 1) - (1 + z) ** (d - 1)) / ((1 + z) ** d * y - (1 + y) ** d * z)
    ser = sp.series(sp.series(H, y, 0, n + 2).removeO(), z, 0, n + 2).removeO()
    poly = sp.Poly(sp.expand(ser), y, z)
    out = []
    for q in range(n + 1):
        p = n - q
        c = poly.coeff_monomial(y ** p * z ** q)
        # coefficient gives h^{p,q}_prim (up to the hyperplane correction for p = q)
        out.append(int(c))
    return out


# ---------------------------------------------------------------- enumeration
@njit(cache=True)
def _is_hodge(vals, l, d, U, half):
    for ti in range(U.shape[0]):
        t = U[ti]
        s = 0
        for i in range(l):
            s += (t * vals[i]) % d
        if s != half:
            return False
    return True


@njit(cache=True)
def _width(a, l, d, U):
    """min over decompositions into even Hodge blocks of the largest block (bitmask DP)."""
    full = (1 << l) - 1
    hod = np.zeros(1 << l, dtype=np.bool_)
    sub = np.zeros(l, dtype=np.int64)
    for m in range(1, full + 1):
        k = 0
        for i in range(l):
            if (m >> i) & 1:
                sub[k] = a[i]
                k += 1
        if k % 2 == 0:
            hod[m] = _is_hodge(sub, k, d, U, (k // 2) * d)
    INF = 99
    f = np.full(1 << l, INF, dtype=np.int64)
    f[0] = 0
    for m in range(1, full + 1):
        # lowest set bit must belong to the first block
        low = m & (-m)
        rest = m ^ low
        s = rest
        while True:
            b = s | low
            if hod[b]:
                pc = 0
                x = b
                while x:
                    pc += x & 1
                    x >>= 1
                v = f[m ^ b]
                if v < pc:
                    v = pc
                if v < f[m]:
                    f[m] = v
            if s == 0:
                break
            s = (s - 1) & rest
    return f[full]


@njit(cache=True)
def _coset_plus_one(a, l, d):
    """True if the multiset a (sorted, length l) is a coset {x + k d/r : k < r} of the
    subgroup of order r = l-1 of Z/d plus one more entry (Aoki's 'standard' shape)."""
    r = l - 1
    if d % r != 0:
        return False
    step = d // r
    for skip in range(l):
        # remaining r entries must be one coset of <step>
        x0 = -1
        ok = True
        seen = np.zeros(r, dtype=np.int64)
        for i in range(l):
            if i == skip:
                continue
            v = a[i]
            if x0 < 0:
                x0 = v % step
            if v % step != x0:
                ok = False
                break
            k = v // step
            if seen[k]:
                ok = False
                break
            seen[k] = 1
        if ok:
            return True
    return False


@njit(cache=True)
def _perm_weight(a, l, fact):
    w = fact[l]
    i = 0
    while i < l:
        j = i
        while j < l and a[j] == a[i]:
            j += 1
        w //= fact[j - i]
        i = j
    return w


@njit(cache=True)
def _census(d, l, U, fact, keep, maxkeep):
    """Enumerate sorted l-tuples in [1,d-1] with sum l*d/2; tally Hodge ones by width.
    Returns counts[w] (weighted by permutations), sorted-tuple counts[w], and up to
    maxkeep example atoms of width l."""
    half = (l // 2) * d
    a = np.zeros(l, dtype=np.int64)
    wcount = np.zeros(l + 1, dtype=np.int64)
    scount = np.zeros(l + 1, dtype=np.int64)
    ocount = np.zeros(2, dtype=np.int64)  # full-width atoms: [coset+1, other] (weighted)
    nkeep = 0
    # odometer over nondecreasing tuples with exact sum
    a[0] = 1
    pos = 0
    psum = np.zeros(l + 1, dtype=np.int64)
    # recursive emulation with explicit stack
    lo = np.zeros(l, dtype=np.int64)
    pos = 0
    a[0] = 0
    while pos >= 0:
        a[pos] += 1
        if pos == 0:
            lo_v = 1
        else:
            lo_v = a[pos - 1]
        if a[pos] < lo_v:
            a[pos] = lo_v
        r = l - pos - 1  # positions after this one
        s = psum[pos] + a[pos]
        # need remaining sum half - s achievable with r values each in [a[pos], d-1]
        if a[pos] > d - 1 or s + r * a[pos] > half:
            pos -= 1
            continue
        if s + r * (d - 1) < half:
            continue
        if r == 0:
            if s == half:
                if _is_hodge(a, l, d, U, half):
                    w = _width(a, l, d, U)
                    pw = _perm_weight(a, l, fact)
                    wcount[w] += pw
                    scount[w] += 1
                    if w == l:
                        if _coset_plus_one(a, l, d):
                            ocount[0] += pw
                        else:
                            ocount[1] += pw
                            if nkeep < maxkeep:
                                for i in range(l):
                                    keep[nkeep, i] = a[i]
                                nkeep += 1
            continue
        psum[pos + 1] = s
        pos += 1
        a[pos] = a[pos - 1] - 1
    return wcount, scount, nkeep, ocount


def fermat_census(d, n, maxkeep=64):
    l = n + 2
    assert l % 2 == 0
    U = units(d)
    fact = np.array([factorial(i) for i in range(l + 1)], dtype=np.int64)
    keep = np.zeros((maxkeep, l), dtype=np.int64)
    wc, sc, nk, oc = _census(d, l, U, fact, keep, maxkeep)
    return {
        "d": d, "n": n,
        "hodge_prim": int(wc.sum()),
        "by_width": {int(w): int(wc[w]) for w in range(2, l + 1, 2)},
        "by_width_sorted": {int(w): int(sc[w]) for w in range(2, l + 1, 2)},
        "atoms_coset_plus_one": int(oc[0]),
        "atoms_other": int(oc[1]),
        "atoms_other_examples": [list(map(int, keep[i])) for i in range(nk)],
    }


# ---------------------------------------------------------------- Tate classes mod p
@njit(cache=True)
def _is_tate(vals, l, d, U, Hs, target):
    """Stickelberger/Shioda-Katsura: V(a) is a Tate class over F_{p^f} iff for every unit t
    sum_{s in <p>} sum_i <t s a_i> = |<p>| l d / 2."""
    for ti in range(U.shape[0]):
        t = U[ti]
        s = 0
        for hi in range(Hs.shape[0]):
            ts = (t * Hs[hi]) % d
            for i in range(l):
                s += (ts * vals[i]) % d
        if s != target:
            return False
    return True


@njit(cache=True)
def _count_tate(d, l, U, Hs, half):
    target = Hs.shape[0] * (l // 2) * d
    a = np.zeros(l, dtype=np.int64)
    psum = np.zeros(l + 1, dtype=np.int64)
    fact = np.ones(l + 1, dtype=np.int64)
    for i in range(1, l + 1):
        fact[i] = fact[i - 1] * i
    total = 0
    pos = 0
    a[0] = 0
    while pos >= 0:
        a[pos] += 1
        lo_v = 1 if pos == 0 else a[pos - 1]
        if a[pos] < lo_v:
            a[pos] = lo_v
        r = l - pos - 1
        s = psum[pos] + a[pos]
        if a[pos] > d - 1 or s + r * a[pos] > half:
            pos -= 1
            continue
        if s + r * (d - 1) < half:
            continue
        if r == 0:
            if s == half and _is_tate(a, l, d, U, Hs, target):
                total += _perm_weight(a, l, fact)
            continue
        psum[pos + 1] = s
        pos += 1
        a[pos] = a[pos - 1] - 1
    return total


def tate_count(d, n, p):
    """Number of Tate classes in primitive H^n of X_d^n over F_{p^f} for f large (p not
    dividing d). By Stickelberger the condition is the Hodge condition averaged over <p>;
    every Hodge type (all exact sums (q+1)d) is scanned, since e.g. supersingular
    reductions make the whole middle cohomology Tate."""
    Hs, t = [], 1
    while True:
        Hs.append(t)
        t = (t * p) % d
        if t == 1:
            break
    U, Ha = units(d), np.array(Hs, dtype=np.int64)
    return int(sum(_count_tate(d, n + 2, U, Ha, (q + 1) * d) for q in range(n + 1)))


# ---------------------------------------------------------------- K3 (Brieskorn-Pham)
def egyptian4():
    """All a0<=a1<=a2<=a3 with 1/a0+1/a1+1/a2+1/a3 = 1."""
    from fractions import Fraction as F
    out = []
    for a in range(2, 5):
        for b in range(a, 13):
            r1 = 1 - F(1, a) - F(1, b)
            if r1 <= 0:
                continue
            for c in range(b, 100):
                r2 = r1 - F(1, c)
                if r2 <= 0:
                    continue
                if r2.numerator == 1 and r2.denominator >= c:
                    out.append((a, b, c, r2.denominator))
    return out


def diagonal_k3_rho(ex):
    """Picard number of the minimal resolution of x0^a0+...+x3^a3 = 0 (sum 1/a_i = 1) in
    weighted P^3: rank T = phi(lcm a_i) (Galois orbit of the (2,0) character)."""
    from math import lcm
    L = 1
    for a in ex:
        L = lcm(L, a)
    phi = len(units(L))
    return L, phi, 22 - phi


# ---------------------------------------------------------------- CM abelian varieties
def cm_types(m):
    """All CM types of Q(zeta_m) (one of each conjugate pair {t,-t}), as sorted tuples,
    modulo the Galois action Phi -> s*Phi."""
    U = [int(u) for u in units(m)]
    reps = [t for t in U if t < m - t]
    seen, out = set(), []
    for mask in range(1 << len(reps)):
        phi = frozenset(t if (mask >> i) & 1 else m - t for i, t in enumerate(reps))
        key = min(tuple(sorted((s * x) % m for x in phi)) for s in U)
        if key not in seen:
            seen.add(key)
            out.append(tuple(sorted(phi)))
    return out


@njit(cache=True)
def _cm_counts(U, inphi, k, m):
    """For subsets S of the embeddings G = U (|S| = 2k): Hodge if |tS cap Phi| = k for all
    t; Lefschetz if S is a disjoint union of Hodge pairs. Returns (hodge, lefschetz)."""
    g2 = U.shape[0]
    idx = np.zeros(m, dtype=np.int64)
    for i in range(g2):
        idx[U[i]] = i
    # Hodge pairs table
    hp = np.zeros((g2, g2), dtype=np.bool_)
    for i in range(g2):
        for j in range(i + 1, g2):
            ok = True
            for t in range(g2):
                c = inphi[idx[(U[t] * U[i]) % m]] + inphi[idx[(U[t] * U[j]) % m]]
                if c != 1:
                    ok = False
                    break
            hp[i, j] = ok
            hp[j, i] = ok
    nh = 0
    nl = 0
    S = np.zeros(2 * k, dtype=np.int64)
    # iterate combinations of size 2k
    for i in range(2 * k):
        S[i] = i
    while True:
        ok = True
        for t in range(g2):
            c = 0
            for i in range(2 * k):
                c += inphi[idx[(U[t] * U[S[i]]) % m]]
            if c != k:
                ok = False
                break
        if ok:
            nh += 1
            # perfect matching into Hodge pairs (small: brute recursion via bitmask DP)
            n2 = 2 * k
            ways = np.zeros(1 << n2, dtype=np.bool_)
            ways[0] = True
            for msk in range(1, 1 << n2):
                low = 0
                while not (msk >> low) & 1:
                    low += 1
                for j in range(low + 1, n2):
                    if (msk >> j) & 1 and hp[S[low], S[j]] and ways[msk ^ (1 << low) ^ (1 << j)]:
                        ways[msk] = True
                        break
            if ways[(1 << n2) - 1]:
                nl += 1
        # next combination
        i = 2 * k - 1
        while i >= 0 and S[i] == g2 - 2 * k + i:
            i -= 1
        if i < 0:
            break
        S[i] += 1
        for j in range(i + 1, 2 * k):
            S[j] = S[j - 1] + 1
    return nh, nl


def cm_census(m, phi):
    U = units(m)
    inphi = np.array([1 if int(u) in phi else 0 for u in U], dtype=np.int64)
    g = len(U) // 2
    rows = []
    for k in range(1, g):
        h, lf = _cm_counts(U, inphi, k, m)
        rows.append({"k": k, "hodge": int(h), "lefschetz": int(lf), "exceptional": int(h - lf)})
    return rows


def is_primitive_cm(m, phi):
    """A CM type is primitive (simple abelian variety) iff no nontrivial unit fixes it."""
    return all(frozenset((s * x) % m for x in phi) != frozenset(phi) for s in units(m) if s != 1)


# ---------------------------------------------------------------- Hilbert basis (Normaliz)
def hodge_monoid_hilbert(d):
    """Hilbert basis of the monoid of even-length Hodge characters of degree d.

    A character is a multiset of residues 1..d-1; as a vector n in N^{d-1} it is Hodge iff
    sum_a n_a (2<t a> - d) = 0 for every unit t (t and -t give the same equation) and
    sum_a n_a is even (Fermat varieties of even dimension). The Hilbert basis is the finite
    set of atoms; A(d) = largest atom length. By Shioda's inductive structure, the Hodge
    conjecture for X_d^n for every n follows from it for n <= A(d) - 2.
    Needs PyNormaliz (optional dependency)."""
    import PyNormaliz
    from collections import Counter
    U = [t for t in range(1, d) if gcd(t, d) == 1 and t <= d - t]
    N = d - 1
    E = [[2 * ((t * a) % d) - d for a in range(1, d)] for t in U]
    C = [[1] * N + [2]]
    I = [[1 if i == j else 0 for j in range(N)] for i in range(N)]
    cone = PyNormaliz.Cone(equations=E, congruences=C, inequalities=I)
    Hb = cone.HilbertBasis()
    lens = Counter(int(sum(h)) for h in Hb)
    longest = [[a + 1 for a in range(N) for _ in range(h[a])] for h in Hb if sum(h) == max(lens)]
    return {"d": d, "atoms": int(len(Hb)), "by_length": {int(k): int(v) for k, v in sorted(lens.items())},
            "A": int(max(lens)), "longest_examples": longest[:6]}


# ---------------------------------------------------------------- the coset law
def coset_characters(p, m):
    """The explicit Hodge characters alpha_x = {x, x+s, ..., x+(p-1)s, -p x}, s = m/p, x mod s != 0
    (Proposition in docs/paper/hodge): Hodge classes of X_m^{p-1} not from linear subspaces."""
    s = m // p
    return [sorted([(x + k * s) % m for k in range(p)] + [(-p * x) % m]) for x in range(1, s)]


def coset_law(p, m):
    """(p+1)! (m-p)/p if p | m else 0: predicted number of non-linear Hodge classes on X_m^{p-1}
    when every prime factor of m is >= p."""
    return factorial(p + 1) * (m - p) // p if m % p == 0 else 0

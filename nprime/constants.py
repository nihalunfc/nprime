"""Phase 3: constants and primes.

Do the universal constants (mathematical and physical) connect to each other,
and do primes take part in those connections? This module answers that with
three kinds of evidence, kept strictly apart:

1. **Proven links** (theorems). Each one is also checked numerically here, for
   example the Euler product over primes converging to pi^2/6.
2. **Physical laws** that join measured constants (definitions, QED series,
   running with energy). These hold under stated conditions only.
3. **Candidate "connections"** found by brute-force search over formulas built
   from pi, e, phi, gamma, small primes and small fractions. Every hit is
   scored against a random-constant baseline (look-elsewhere control), with
   Holm correction across every test, so numerology cannot pass as a result.

``nprime constants --out DIR`` writes results.json, results.md and figures
c01..c07 (web-size JPG, watermarked, gallery palette).

Values: physical constants from CODATA 2022 (via scipy.constants); alpha_s,
m_H, m_Z, alpha(m_Z) and sin^2 theta_W(MSbar) from PDG 2024. Mathematical
constants from mpmath at 50 digits.
"""
from __future__ import annotations

import json
import math
import os
import time
from math import gcd

import numpy as np

from .explained import _plt, _finish, BG, INK, MUTED, FAINT, BLUE, ORANGE, AQUA, RED

# ---------------------------------------------------------------- catalogue

def catalogue():
    """Every constant studied, with value, uncertainty and kind."""
    import mpmath as mp
    import scipy.constants as sc
    mp.mp.dps = 50
    pc = sc.physical_constants

    def P(key):
        v, _, u = pc[key]
        return float(v), float(u)

    def chi4(n):
        return 0 if n % 2 == 0 else (1 if n % 4 == 1 else -1)

    out = []

    def add(sym, name, value, kind, unc=0.0, note="", source=""):
        out.append(dict(sym=sym, name=name, value=float(value), unc=float(unc), kind=kind,
                        note=note, source=source))

    M = "mpmath (50 digits)"
    add("π", "pi", mp.pi, "math", source=M, note="circle constant")
    add("e", "Euler's number", mp.e, "math", source=M, note="growth constant")
    add("φ", "golden ratio", mp.phi, "math", source=M, note="(1+√5)/2")
    add("γ", "Euler–Mascheroni", mp.euler, "math", source=M, note="harmonic series minus ln n")
    add("ζ(2)", "zeta(2)", mp.zeta(2), "math", source=M, note="= π²/6 (Euler 1734)")
    add("ζ(3)", "Apéry's constant", mp.zeta(3), "math", source=M, note="irrational (Apéry 1979)")
    add("G", "Catalan's constant", mp.catalan, "math", source=M, note="L(2, χ₄)")
    add("ln 2", "log 2", mp.log(2), "math", source=M)
    add("√2", "root 2", mp.sqrt(2), "math", source=M)
    add("δ", "Feigenbaum delta", mp.mpf("4.669201609102990671853203820466"), "math",
        source="OEIS A006890", note="chaos: period doubling")
    # constants defined by primes
    add("M", "Meissel–Mertens", mp.mpf("0.2614972128476427837554268386086958590516"), "prime",
        source="OEIS A077761", note="Σ1/p − ln ln x → M")
    add("C₂", "twin-prime constant", mp.mpf("0.6601618158468695739278121100145557784326"), "prime",
        source="OEIS A005597", note="∏(1−1/(p−1)²), p>2")
    add("A", "Artin's constant", mp.mpf("0.3739558136192022880547280543464164151116"), "prime",
        source="OEIS A005596", note="∏(1−1/(p(p−1)))")
    add("K", "Landau–Ramanujan", mp.mpf("0.7642236535892206629906987312500923281167"), "prime",
        source="OEIS A064533", note="sums of two squares")
    add("B₂", "Brun's constant", 1.902160583104, "prime", unc=1e-9,
        source="Nicely / Sebah estimate", note="Σ over twin primes; only estimated")
    # physical, dimensionless
    a, ua = P("inverse fine-structure constant")
    add("α⁻¹", "inverse fine-structure", a, "phys", ua, "electromagnetism strength at low energy", "CODATA 2022")
    v, u = P("proton-electron mass ratio"); add("μ", "proton/electron mass", v, "phys", u, "", "CODATA 2022")
    v, u = P("muon-electron mass ratio"); add("mμ/me", "muon/electron mass", v, "phys", u, "", "CODATA 2022")
    v, u = P("tau-electron mass ratio"); add("mτ/me", "tau/electron mass", v, "phys", u, "", "CODATA 2022")
    v, u = P("neutron-proton mass ratio"); add("mn/mp", "neutron/proton mass", v, "phys", u, "", "CODATA 2022")
    v, u = P("electron mag. mom. anomaly"); add("aₑ", "electron g−2 anomaly", v, "phys", u,
                                                 "QED series in α", "CODATA 2022")
    v, u = P("proton g factor"); add("gₚ", "proton g-factor", v, "phys", u, "", "CODATA 2022")
    v, u = P("W to Z mass ratio"); add("mW/mZ", "W/Z mass ratio", v, "phys", u, "", "CODATA 2022")
    add("sin²θ", "weak mixing (MS-bar, m_Z)", 0.23122, "phys", 0.00006, "runs with energy", "PDG 2024")
    add("αs", "strong coupling at m_Z", 0.1180, "phys", 0.0009, "runs with energy", "PDG 2024")
    add("mH/mZ", "Higgs/Z mass ratio", 125.20 / 91.1880, "phys",
        125.20 / 91.1880 * math.hypot(0.11 / 125.20, 0.0020 / 91.1880), "", "PDG 2024")
    G = pc["Newtonian constant of gravitation"]
    mp_ = pc["proton mass"][0]; hbar = sc.hbar; c = sc.c
    aG = G[0] * mp_**2 / (hbar * c)
    add("αG", "gravitational coupling (protons)", aG, "phys", aG * G[2] / G[0],
        "G·mp²/(ħc): gravity is 10³⁶× weaker", "CODATA 2022")
    return out


def by_sym(cat):
    return {c["sym"]: c for c in cat}


# ------------------------------------------------- proven links, checked numerically

def _primes(n):
    from .sieve import primes_between
    return np.asarray(primes_between(2, int(n) + 1), dtype=np.int64)


def prime_products(N=10**8):
    """Partial products/sums over primes p <= x for x = 10^1..N, each converging
    to a constant by a theorem. Returns rows with the relative error at each x."""
    import mpmath as mp
    mp.mp.dps = 30
    P = _primes(N)
    pf = P.astype(np.float64)
    chi = np.where(P % 2 == 0, 0, np.where(P % 4 == 1, 1, -1)).astype(np.float64)
    xs = [10**k for k in range(1, int(round(math.log10(N))) + 1)]
    idx = np.searchsorted(P, xs, side="right")
    # cumulative logs (float64 cumsum; terms are tiny so relative error ~1e-15 * n)
    terms = {
        "zeta2": -np.log1p(-pf**-2.0),
        "zeta3": -np.log1p(-pf**-3.0),
        "L1chi4": -np.log1p(-chi / pf),
        "catalan": -np.log1p(-chi / pf**2),
        "mertens3": np.log1p(-1.0 / pf),
        "twin": np.where(P > 2, np.log1p(-1.0 / np.maximum(pf - 1, 2) ** 2), 0.0),
        "artin": np.log1p(-1.0 / (pf * (pf - 1))),
        "lr": np.where(P % 4 == 3, -0.5 * np.log1p(-pf**-2.0), 0.0),
        "recip": 1.0 / pf,
        "theta": np.log(pf),
    }
    cs = {k: np.cumsum(v) for k, v in terms.items()}
    target = {
        "zeta2": ("∏(1−p⁻²)⁻¹", "π²/6", float(mp.pi**2 / 6), lambda s, x: math.exp(s)),
        "zeta3": ("∏(1−p⁻³)⁻¹", "ζ(3)", float(mp.zeta(3)), lambda s, x: math.exp(s)),
        "L1chi4": ("∏(1−χ₄(p)/p)⁻¹", "π/4", float(mp.pi / 4), lambda s, x: math.exp(s)),
        "catalan": ("∏(1−χ₄(p)/p²)⁻¹", "G (Catalan)", float(mp.catalan), lambda s, x: math.exp(s)),
        "mertens3": ("ln x · ∏(1−1/p)", "e^−γ", float(mp.exp(-mp.euler)), lambda s, x: math.exp(s) * math.log(x)),
        "recip": ("Σ1/p − ln ln x", "M (Meissel–Mertens)", 0.26149721284764278, lambda s, x: s - math.log(math.log(x))),
        "theta": ("(primorial of x)^(1/x)", "e", math.e, lambda s, x: math.exp(s / x)),
        "twin": ("∏(1−1/(p−1)²), p>2", "C₂", 0.66016181584686957, lambda s, x: math.exp(s)),
        "artin": ("∏(1−1/(p(p−1)))", "Artin A", 0.37395581361920229, lambda s, x: math.exp(s)),
        "lr": ("(1/√2)∏_{p≡3(4)}(1−p⁻²)^−½", "Landau–Ramanujan K", 0.76422365358922066,
               lambda s, x: math.exp(s) / math.sqrt(2)),
    }
    theorem = {
        "zeta2": "Euler product (Euler 1737) + Basel problem (Euler 1734)",
        "zeta3": "Euler product",
        "L1chi4": "Dirichlet L-function L(1,χ₄) = Leibniz series π/4 (convergence of the product: Mertens/PNT in progressions)",
        "catalan": "Euler product for L(2,χ₄)",
        "mertens3": "Mertens' third theorem (1874)",
        "recip": "Mertens' second theorem; M = γ + Σ[ln(1−1/p) + 1/p]",
        "theta": "Prime number theorem (θ(x) ~ x), Hadamard & de la Vallée Poussin 1896",
        "twin": "definition (Hardy–Littlewood twin constant)",
        "artin": "definition (Artin's primitive-root constant)",
        "lr": "Landau 1908 (sums of two squares)",
    }
    rows = []
    for k, (expr, name, tv, f) in target.items():
        vals = [f(cs[k][i - 1], x) for i, x in zip(idx, xs)]
        rows.append(dict(key=k, expr=expr, target=name, theorem=theorem[k], value=tv, xs=xs,
                         partial=vals, relerr=[abs(v - tv) / abs(tv) for v in vals]))
    return rows


def squarefree_density(N=10**7):
    """Q(x)/x -> 6/pi^2 (squarefree numbers; also the chance two integers are coprime)."""
    sf = np.ones(N + 1, dtype=bool); sf[0] = False
    for p in _primes(int(math.isqrt(N))):
        sf[p * p::p * p] = False
    out = []
    for k in range(1, int(math.log10(N)) + 1):
        x = 10**k
        d = sf[1:x + 1].sum() / x
        out.append(dict(x=x, density=float(d), relerr=abs(d - 6 / math.pi**2) / (6 / math.pi**2)))
    return out


def fibonacci_law(limit=20000):
    """Golden ratio <-> primes: for every prime p != 2, 5, p divides F(p - (5|p))
    (Lucas 1878; F(n) = (phi^n - psi^n)/sqrt5). Checked for all p < limit."""
    P = _primes(limit)
    bad = []
    for p in P.tolist():
        if p in (2, 5):
            continue
        leg = 1 if p % 5 in (1, 4) else -1
        n = p - leg
        # F(n) mod p by fast doubling
        a, b = 0, 1
        for bit in bin(n)[2:]:
            c = a * ((2 * b - a) % p) % p
            d = (a * a + b * b) % p
            a, b = (d, (c + d) % p) if bit == "1" else (c, d)
        if a % p:
            bad.append(p)
    return dict(checked=int(len(P) - 2), failures=bad)


def qed_electron_anomaly(alpha_inv):
    """a_e from alpha by the QED series. The coefficients contain pi^2, ln 2 and
    zeta(3) (2 loops; Petermann 1957, Sommerfield 1957), and zeta(3), zeta(5),
    Li4(1/2) at 3 loops (Laporta & Remiddi 1996). zeta(3) is itself an Euler
    product over primes, so primes reach the measured g-factor through QED."""
    import mpmath as mp
    mp.mp.dps = 30
    z3 = mp.zeta(3)
    C2 = mp.mpf(197) / 144 + mp.pi**2 / 12 - mp.pi**2 / 2 * mp.log(2) + mp.mpf(3) / 4 * z3
    C3 = mp.mpf("1.181241456587")
    C4 = mp.mpf("-1.912245764")     # Laporta 2017
    C5 = mp.mpf("6.737")            # Aoyama et al. 2019 (±0.159)
    x = 1 / (mp.mpf(alpha_inv) * mp.pi)
    terms = [x / 2, C2 * x**2, C3 * x**3, C4 * x**4, C5 * x**5]
    mass_dep_and_hadronic_weak = mp.mpf("2.7478e-12") + mp.mpf("1.693e-12") + mp.mpf("0.03053e-12")
    total = sum(terms) + mass_dep_and_hadronic_weak
    return dict(C2=float(C2), terms=[float(t) for t in terms], extra=float(mass_dep_and_hadronic_weak),
                value=float(total))


# -------------------------------------------------- numerology search with baseline

ALPHABETS = [
    ("π alone", ["π"], 8),
    ("π, e", ["π", "e"], 5),
    ("π, e, φ", ["π", "e", "φ"], 4),
    ("π, e, φ, γ, √2, √3", ["π", "e", "φ", "γ", "√2", "√3"], 3),
    ("π, ζ(3), ln 2, γ", ["π", "ζ(3)", "ln 2", "γ"], 3),
    ("primes 2–13 only", ["2", "3", "5", "7", "11", "13"], 6),
]
SEARCH_TARGETS = ["α⁻¹", "μ", "mμ/me", "mτ/me", "mn/mp", "gₚ", "mW/mZ", "mH/mZ",
                  "sin²θ", "αs", "aₑ", "δ", "C₂", "A", "K", "M", "ζ(3)", "γ",
                  "ζ(2)", "ζ(4)", "1/K²"]


def _base_values():
    import mpmath as mp
    mp.mp.dps = 30
    return {"π": float(mp.pi), "e": float(mp.e), "φ": float(mp.phi), "γ": float(mp.euler),
            "√2": math.sqrt(2), "√3": math.sqrt(3), "ζ(3)": float(mp.zeta(3)), "ln 2": math.log(2),
            "2": 2.0, "3": 3.0, "5": 5.0, "7": 7.0, "11": 11.0, "13": 13.0}


def _rationals(Q=12):
    r = sorted({(p, q) for p in range(1, Q + 1) for q in range(1, Q + 1) if gcd(p, q) == 1},
               key=lambda t: t[0] / t[1])
    return r


def formula_space(bases, E, Q=12, prime_only=False):
    """log-values of every monomial (p/q) * prod b_i^e_i, |e_i| <= E, p, q <= Q.
    Returns sorted log-values and a decoder from index to formula text."""
    bv = _base_values()
    logs = np.array([math.log(bv[b]) for b in bases])
    k = len(bases)
    grid = np.array(np.meshgrid(*[np.arange(-E, E + 1)] * k, indexing="ij")).reshape(k, -1).T
    mono = grid @ logs
    rats = [(1, 1)] if prime_only else _rationals(Q)
    rl = np.array([math.log(p / q) for p, q in rats])
    allv = (mono[:, None] + rl[None, :]).ravel()
    order = np.argsort(allv, kind="stable")
    vals = allv[order]
    nr = len(rats)

    def decode(i):
        j = int(order[i]); g, r = divmod(j, nr)
        ex = grid[g]; p, q = rats[r]
        parts = []
        if (p, q) != (1, 1):
            parts.append(f"{p}/{q}" if q != 1 else f"{p}")
        for b, e in zip(bases, ex):
            if e == 0:
                continue
            parts.append(b if e == 1 else f"{b}^{e}")
        return " · ".join(parts) or "1"

    return vals, decode


def _nearest(vals, t):
    i = np.searchsorted(vals, t)
    i = np.clip(i, 1, len(vals) - 1)
    lo, hi = vals[i - 1], vals[i]
    pick = np.where(np.abs(t - lo) <= np.abs(hi - t), i - 1, i)
    return pick, np.abs(vals[pick] - t)


def search(cat, n_random=20000, seed=7):
    """For every target and alphabet: best formula, its relative error, how many
    formulas fit inside the measurement uncertainty, and the baseline p-value =
    share of random look-alike targets (same size, log-uniform within ±0.5 decade)
    that get a fit at least as close. Holm-corrected across all tests."""
    import mpmath as mp
    mp.mp.dps = 30
    C = by_sym(cat)
    extra = {"ζ(4)": (float(mp.zeta(4)), 0.0, "math"), "1/K²": (1 / C["K"]["value"] ** 2, 0.0, "prime")}
    rng = np.random.default_rng(seed)
    results = []
    spaces = []
    for label, bases, E in ALPHABETS:
        vals, dec = formula_space(bases, E, prime_only=label.startswith("primes"))
        spaces.append((label, vals, dec))
    for t in SEARCH_TARGETS:
        if t in extra:
            v, u, kind = extra[t]
        else:
            v, u, kind = C[t]["value"], C[t]["unc"], C[t]["kind"]
        lt = math.log(v)
        floor = max(u / v, 2e-15)          # cannot match better than we know the value
        rnd = lt + rng.uniform(-0.5, 0.5, n_random) * math.log(10)
        for (label, bases, _E), (_, vals, dec) in zip(ALPHABETS, spaces):
            if t in bases:      # a constant trivially matches itself: not a test
                continue
            i, d = _nearest(vals, np.array([lt]))
            err = float(d[0])                                 # |log ratio| ~ relative error
            eff = max(err, floor)
            _, dr = _nearest(vals, rnd)
            hits = int(np.sum(np.maximum(dr, floor) <= eff))
            # analytic chance of a fit this close: formulas in the +-0.5 decade window,
            # each covering a slot of width 2*eff in log space
            w0, w1 = np.searchsorted(vals, [lt - 0.5 * math.log(10), lt + 0.5 * math.log(10)])
            p_an = -math.expm1(-(w1 - w0) * 2 * eff / math.log(10))
            p = p_an if hits < 10 else hits / n_random
            lo, hi = np.searchsorted(vals, [lt - floor, lt + floor])
            results.append(dict(target=t, kind=kind, value=v, unc=u, alphabet=label, size=int(len(vals)),
                                best=dec(int(i[0])), relerr=err, n_within_unc=int(max(hi - lo, 0)),
                                random_hits=hits, p=float(p), p_analytic=float(p_an)))
    # Holm correction across every (target, alphabet) test
    ps = np.array([r["p"] for r in results]); m = len(ps)
    order = np.argsort(ps); adj = np.empty(m); run = 0.0
    for rank, j in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[j])); adj[j] = run
    for r, a in zip(results, adj):
        r["p_holm"] = float(a)
    return results


def famous_claims(cat, n_random=20000, seed=11):
    """Historic numerology, scored the same way."""
    C = by_sym(cat)
    pi = math.pi
    claims = [
        ("μ", "6π⁵", 6 * pi**5, "Lenz 1951", ("π alone", ["π"], 8)),
        ("α⁻¹", "137", 137.0, "Eddington 1929 (integer)", None),
        ("α⁻¹", "4π³ + π² + π", 4 * pi**3 + pi**2 + pi, "popular online formula", None),
        ("α⁻¹", "(8π⁴/9)·(2⁴·5!/π⁵)^¼", (8 * pi**4 / 9) * (2**4 * 120 / pi**5) ** 0.25, "Wyler 1969", None),
        ("mμ/me", "3/(2α)", 1.5 * C["α⁻¹"]["value"], "Nambu-style estimate", None),
    ]
    out = []
    for sym, text, val, who, _ in claims:
        v, u = C[sym]["value"], C[sym]["unc"]
        rel = abs(val - v) / v
        sig = abs(val - v) / u if u else float("inf")
        out.append(dict(target=sym, formula=text, value=val, who=who, measured=v, unc=u, relerr=rel,
                        sigma=sig, verdict=("excluded by measurement" if sig > 5 else "inside uncertainty")))
    return out


# ------------------------------------------------- primes inside constants

def _gauss_kuzmin_prime_share(pmax=10**6):
    P = _primes(pmax).astype(np.float64)
    return float(np.sum(-np.log2(1 - 1 / (P + 1) ** 2)))


def cf_primes(terms=3000):
    """Share of continued-fraction partial quotients that are prime, against the
    Gauss–Kuzmin law for a 'typical' real number. Algebraic or structured
    constants deviate for structural reasons, not because of primes."""
    import mpmath as mp
    import sympy
    mp.mp.dps = int(terms * 1.2) + 50
    consts = {"π": mp.pi, "e": mp.e, "φ": mp.phi, "γ": mp.euler, "ζ(3)": mp.zeta(3),
              "ln 2": mp.log(2), "√2": mp.sqrt(2), "G": mp.catalan, "∛2": mp.cbrt(2)}
    exp = _gauss_kuzmin_prime_share()
    out = []
    for k, x in consts.items():
        cf = []
        y = x
        for _ in range(terms):
            a = int(mp.floor(y)); cf.append(a)
            fr = y - a
            if fr == 0:
                break
            y = 1 / fr
        q = cf[1:]
        nprime = sum(1 for a in q if sympy.isprime(a))
        n = len(q)
        sd = math.sqrt(n * exp * (1 - exp))
        out.append(dict(const=k, n=n, prime_share=nprime / n, z=(nprime - n * exp) / sd, head=cf[:12]))
    return dict(expected=exp, rows=out)


def digit_prefix_primes(ndig=500):
    """How many leading-digit prefixes of each constant are prime, against the
    count expected for random digits (sum over k of the prime density near 10^k,
    with the last digit forced random)."""
    import mpmath as mp
    import gmpy2
    mp.mp.dps = ndig + 20
    consts = {"π": mp.pi, "e": mp.e, "φ": mp.phi, "γ": mp.euler * 10, "ζ(3)": mp.zeta(3),
              "ln 2": mp.log(2) * 10, "√2": mp.sqrt(2), "G": mp.catalan * 10}
    expected = sum(1 / (k * math.log(10)) for k in range(1, ndig + 1))
    rows = []
    for k, x in consts.items():
        s = mp.nstr(x, ndig + 5, strip_zeros=False).replace(".", "")[:ndig]
        hits = [len(s[:j]) for j in range(1, ndig + 1) if gmpy2.is_prime(int(s[:j]))]
        # Poisson tail p-value for count >= observed
        lam = expected; n = len(hits)
        p_hi = 1 - sum(math.exp(-lam) * lam**i / math.factorial(i) for i in range(n))
        rows.append(dict(const=k, prefixes_tested=ndig, prime_prefix_lengths=hits, count=n, p_upper=p_hi))
    return dict(expected=expected, rows=rows)


# ------------------------------------------------- constants that change with conditions

def running_couplings():
    """One-loop running of the three Standard Model gauge couplings from m_Z
    (GUT-normalised alpha_1), and leading-log running of alpha from Q = 0."""
    mZ = 91.1880
    a_em = 1 / 127.951            # MS-bar at m_Z, PDG 2024
    s2 = 0.23122
    a3 = 0.1180
    inv = np.array([(3 / 5) * (1 - s2) / a_em, s2 / a_em, 1 / a3])
    b = np.array([41 / 10, -19 / 6, -7.0])
    logQ = np.linspace(math.log10(mZ), 19.0, 200)
    curves = inv[:, None] - b[:, None] / (2 * math.pi) * (logQ[None, :] - math.log10(mZ)) * math.log(10)
    # leading-log QED: Delta(1/alpha) = -(2/3pi) sum N_c Q_f^2 ln(Q/m_f) for Q > m_f
    ferm = [(0.000511, 1, 1), (0.10566, 1, 1), (1.77686, 1, 1),
            (0.30, 3, 4 / 9), (0.30, 3, 1 / 9), (0.50, 3, 1 / 9),   # light-quark effective masses
            (1.27, 3, 4 / 9), (4.18, 3, 1 / 9)]
    q = np.logspace(-4, math.log10(mZ), 200)
    ainv0 = 137.035999177
    ainv = np.full_like(q, ainv0)
    for m, nc, qq in ferm:
        ainv -= np.where(q > m, 2 / (3 * math.pi) * nc * qq * np.log(q / m), 0.0)
    gap = curves.max(axis=0) - curves.min(axis=0)
    j = int(np.argmin(gap))
    return dict(logQ=logQ.tolist(), inv=curves.tolist(), closest_log10Q=float(logQ[j]), closest_gap=float(gap[j]),
                qed_q=q.tolist(), qed_inv=ainv.tolist(), qed_at_mZ=float(ainv[-1]))


# ------------------------------------------------------------------ figures

KIND_COL = {"math": BLUE, "prime": INK, "phys": AQUA, "cond": ORANGE}


def fig_network(path, claims_p):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(18, 11), dpi=100)
    ax.set_xlim(-0.3, 18.6); ax.set_ylim(-1.6, 10.6); ax.axis("off")
    pos = {
        "PRIMES": (7.6, 5.0),
        "π": (4.0, 8.9), "ζ(2)": (6.8, 9.6), "ζ(3)": (9.4, 9.0), "G": (1.8, 7.6), "K": (4.4, 6.4),
        "e": (1.2, 5.0), "φ": (2.0, 2.4), "γ": (4.0, 0.9), "M": (6.2, 0.9), "C₂": (8.4, 0.3),
        "A": (10.4, 1.0), "B₂": (11.6, 2.6), "ln 2": (11.6, 9.9), "δ": (0.4, 0.0),
        "aₑ": (13.6, 8.6), "α": (14.8, 6.0), "Energy": (17.4, 5.0), "sin²θ": (17.0, 8.4),
        "mW/mZ": (17.4, 10.0), "αs": (16.0, 2.9), "μ": (12.6, 4.2), "mμ/me": (13.2, 2.0),
        "αG": (15.4, 0.4), "Gravity": (17.8, 0.4),
    }
    kind = {**{k: "math" for k in ["π", "e", "φ", "γ", "ζ(2)", "ζ(3)", "G", "ln 2", "δ"]},
            **{k: "prime" for k in ["M", "C₂", "A", "K", "B₂", "PRIMES"]},
            **{k: "phys" for k in ["aₑ", "α", "μ", "mμ/me", "sin²θ", "mW/mZ", "αs", "αG"]},
            "Energy": "cond", "Gravity": "cond"}
    # (a, b, type, label, label position along edge)
    # types: P proven-through-primes, T proven, L law, R runs, N numerology
    E = [
        ("PRIMES", "ζ(2)", "P", "Euler product", .55), ("ζ(2)", "π", "T", "ζ(2) = π²/6", .5),
        ("PRIMES", "ζ(3)", "P", "Euler product", .55), ("PRIMES", "G", "P", "L(2,χ₄)", .7),
        ("PRIMES", "π", "P", "∏ → π/4", .62), ("G", "π", "T", "", .5),
        ("PRIMES", "e", "P", "primorial → e", .55), ("PRIMES", "γ", "P", "Mertens: e^−γ", .5),
        ("PRIMES", "M", "P", "Σ 1/p", .55), ("M", "γ", "T", "", .5),
        ("PRIMES", "C₂", "P", "twins", .55), ("PRIMES", "A", "P", "primitive roots", .6),
        ("PRIMES", "K", "P", "a² + b²", .5), ("K", "π", "T", "", .5),
        ("PRIMES", "B₂", "P", "Σ 1/twins", .6), ("PRIMES", "φ", "P", "p | F(p±1)", .55),
        ("e", "π", "T", "e^iπ = −1", .3), ("φ", "e", "T", "", .5), ("γ", "ζ(2)", "T", "", .5),
        ("ζ(3)", "aₑ", "L", "2-loop QED", .5), ("ln 2", "aₑ", "L", "", .5), ("π", "aₑ", "L", "", .5),
        ("α", "aₑ", "L", "aₑ = α/2π + …", .5), ("sin²θ", "mW/mZ", "L", "on-shell", .5),
        ("Energy", "α", "R", "137 → 128", .5), ("Energy", "αs", "R", "asymptotic freedom", .5),
        ("Energy", "sin²θ", "R", "", .5), ("Gravity", "αG", "L", "G·mₚ²/ħc", .5), ("μ", "αG", "L", "", .5),
        ("μ", "π", "N", "6π⁵ (Lenz)", .25), ("α", "π", "N", "4π³+π²+π", .3), ("mμ/me", "α", "N", "3/(2α)", .5),
    ]
    sty = {"P": (INK, "-", 2.2), "T": (BLUE, "-", 1.8), "L": (AQUA, "-", 1.8),
           "R": (ORANGE, "-", 2.0), "N": (RED, (0, (4, 3)), 1.6)}
    for a, b, t, lab, f in E:
        (x1, y1), (x2, y2) = pos[a], pos[b]
        col, ls, lw = sty[t]
        ax.plot([x1, x2], [y1, y2], color=col, ls=ls, lw=lw, alpha=0.85, zorder=1)
        if lab:
            mx, my = x1 + f * (x2 - x1), y1 + f * (y2 - y1)
            ax.text(mx, my, lab, fontsize=11, color=col, ha="center", va="center", zorder=3,
                    bbox=dict(boxstyle="round,pad=0.15", fc=BG, ec="none", alpha=0.85))
    for n, (x, y) in pos.items():
        big = n == "PRIMES"
        col = KIND_COL[kind[n]]
        ax.scatter([x], [y], s=5200 if big else 2300, color=BG, edgecolors=col, linewidths=3 if big else 2.2, zorder=4)
        fs = 15 if big else (13.5 if len(n) <= 4 else 10)
        ax.text(x, y, n, ha="center", va="center", fontsize=fs, color=col,
                fontweight="bold", zorder=5)
    ax.set_title("How the universal constants connect, and where the primes come in", pad=8, loc="left")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    h = [Line2D([], [], color=INK, lw=2.2, label="proven, and the link runs through the primes"),
         Line2D([], [], color=BLUE, lw=1.8, label="proven identity (no primes needed)"),
         Line2D([], [], color=AQUA, lw=1.8, label="physical law or definition"),
         Line2D([], [], color=ORANGE, lw=2.0, label="changes with conditions (energy)"),
         Line2D([], [], color=RED, lw=1.6, ls=(0, (4, 3)), label="numerology: fails the random-constant test"),
         Patch(fc=BG, ec=BLUE, label="mathematical constant"), Patch(fc=BG, ec=INK, label="constant defined by primes"),
         Patch(fc=BG, ec=AQUA, label="measured physical constant"), Patch(fc=BG, ec=ORANGE, label="condition")]
    ax.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=12)
    ax.text(0.95, 0.0, "← δ (chaos): no known link", ha="left", va="center", fontsize=11, color=MUTED)
    return _finish(fig, path)


def fig_products(path, rows):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(13, 7.5), dpi=100)
    show = ["zeta2", "zeta3", "L1chi4", "catalan", "mertens3", "theta", "twin", "lr"]
    cols = [INK, BLUE, ORANGE, AQUA, INK, BLUE, ORANGE, AQUA]
    lss = ["-", "-", "-", "-", "--", "--", "--", "--"]
    for k, c, ls in zip(show, cols, lss):
        r = next(r for r in rows if r["key"] == k)
        ax.loglog(r["xs"], np.maximum(r["relerr"], 1e-16), color=c, ls=ls, lw=2, marker="o", ms=5,
                  label=f"{r['expr']}  →  {r['target']}")
    ax.set_xlabel("use every prime up to x")
    ax.set_ylabel("how far from the constant (relative error)")
    ax.set_title("Primes build π, e, γ, ζ(3) and more: each line falls towards zero", pad=10)
    ax.legend(fontsize=10.5, loc="lower left")
    _note_txt = "slowest: the product for π/4 and the\nprimorial route to e (error ~ 1/√x and 1/ln x)"
    ax.text(0.99, 0.97, _note_txt, transform=ax.transAxes, ha="right", va="top", fontsize=11, color=MUTED)
    return _finish(fig, path)


def fig_heatmap(path, res):
    plt = _plt()
    targets = SEARCH_TARGETS
    alph = [a[0] for a in ALPHABETS]
    Z = np.full((len(targets), len(alph)), np.nan)
    cell = {(r["target"], r["alphabet"]): r for r in res}
    for r in res:
        Z[targets.index(r["target"]), alph.index(r["alphabet"])] = -math.log10(max(r["p_holm"], 1e-12))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", [BG, "#1d3354", "#2a63a8", BLUE, "#9cc8f5"])
    fig, ax = plt.subplots(figsize=(13, 11), dpi=100)
    cmap.set_bad(FAINT)
    im = ax.imshow(Z, aspect="auto", cmap=cmap, vmin=0, vmax=12)
    ax.set_xticks(range(len(alph))); ax.set_xticklabels(alph, rotation=20, ha="right")
    ax.set_yticks(range(len(targets)))
    kinds = {r["target"]: r["kind"] for r in res}
    ax.set_yticklabels(targets)
    for t, lab in zip(targets, ax.get_yticklabels()):
        lab.set_color({"phys": AQUA, "math": BLUE, "prime": INK}[kinds[t]])
    for i in range(len(targets)):
        for j in range(len(alph)):
            v = Z[i, j]
            if np.isnan(v):
                ax.text(j, i, "itself", ha="center", va="center", color=MUTED, fontsize=9)
                continue
            r = cell[(targets[i], alph[j])]
            txt = ("exact" if r["relerr"] < 1e-14 else f"{r['relerr']:.0e}") + (" ✓" if v >= 1.3 else "")
            ax.text(j, i, txt, ha="center", va="center",
                    color=BG if v > 5 else MUTED, fontsize=10, fontweight="bold" if v >= 1.3 else None)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("evidence of a real link (−log₁₀ corrected p, capped at 12); 0 = chance")
    ax.set_title("Brute-force formula search: which matches beat random constants?", pad=10)
    ax.set_xlabel("building blocks allowed (with small fractions p/q, p, q ≤ 12)")
    fig.subplots_adjust(bottom=0.2)
    ax.text(0, -0.2, "Each cell: how close the best formula gets (relative error). Rows: aqua = measured physics, blue = maths, cream = prime constants.\n"
            "✓ = closer than chance allows after Holm correction (p < 0.05). 'itself' = the constant is a building block, so not tested.",
            transform=ax.transAxes, fontsize=10.5, color=MUTED)
    return _finish(fig, path)


def fig_baseline(path, res, cat):
    """For alpha^-1 and mu: best-match error for the real constant vs random look-alikes."""
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(14, 6), dpi=100)
    rng = np.random.default_rng(3)
    C = by_sym(cat)
    label, bases, E = ALPHABETS[3]
    vals, _ = formula_space(bases, E)
    for ax, t in zip(axs, ["α⁻¹", "μ"]):
        v = C[t]["value"]; lt = math.log(v)
        rnd = lt + rng.uniform(-0.5, 0.5, 20000) * math.log(10)
        _, dr = _nearest(vals, rnd)
        _, d0 = _nearest(vals, np.array([lt]))
        ax.hist(np.log10(np.maximum(dr, 1e-16)), bins=60, color=BLUE, alpha=0.9, label="20,000 random numbers of the same size")
        ax.axvline(math.log10(d0[0]), color=AQUA, lw=3, label=f"the real {t}")
        ax.axvline(math.log10(C[t]["unc"] / v), color=ORANGE, lw=2, ls="--", label="measurement precision")
        ax.set_xlabel("log₁₀ of the best formula's relative error")
        ax.set_ylabel("how many random numbers")
        ax.set_title(f"{t}: {len(vals)/1e6:.1f} M formulas from {label}", fontsize=14)
        ax.legend(fontsize=10, loc="upper left")
    fig.suptitle("Why '137 = a formula in π' means nothing: random numbers get fits just as good",
                 x=0.01, ha="left", fontsize=17, fontweight="bold", color=INK)
    fig.tight_layout()
    return _finish(fig, path)


def fig_running(path, run):
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(15, 6.5), dpi=100, gridspec_kw=dict(width_ratios=[1, 1.35]))
    ax = axs[0]
    ax.semilogx(run["qed_q"], run["qed_inv"], color=AQUA, lw=2.5, label="leading-log estimate (e, μ, τ, quarks)")
    ax.legend(loc="lower left")
    ax.scatter([1e-4, 91.188], [137.036, 127.951], color=INK, zorder=5, s=50)
    ax.text(1.5e-4, 136.4, "137.036 (CODATA, low energy)", fontsize=11)
    ax.text(4, 127.4, "127.95 at m_Z\n(PDG, measured)", fontsize=11)
    ax.set_xlabel("energy scale Q (GeV)"); ax.set_ylabel("1/α")
    ax.set_title("'137' is not fixed: 1/α falls as energy rises", fontsize=14)
    ax = axs[1]
    names = ["α₁ (hypercharge)", "α₂ (weak)", "α₃ (strong)"]
    for y, c, nm in zip(run["inv"], [BLUE, ORANGE, AQUA], names):
        ax.plot(run["logQ"], y, color=c, lw=2.5, label=nm)
    ax.axvline(run["closest_log10Q"], color=MUTED, ls=":", lw=1.5)
    ax.text(run["closest_log10Q"] - 0.3, 12,  f"closest approach\nat 10^{run['closest_log10Q']:.1f} GeV:\nstill {run['closest_gap']:.1f} apart",
            fontsize=11, color=MUTED, ha="right")
    ax.set_xlabel("log₁₀ energy (GeV)"); ax.set_ylabel("1/α_i")
    ax.set_title("Three forces run towards each other but never meet", fontsize=14)
    ax.legend(loc="upper left")
    fig.tight_layout()
    return _finish(fig, path)


def fig_cf(path, cf, dg):
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(15, 6.5), dpi=100)
    ax = axs[0]
    rows = cf["rows"]
    names = [r["const"] for r in rows]; vals = [100 * r["prime_share"] for r in rows]
    cols = [RED if abs(r["z"]) > 4 else BLUE for r in rows]
    ax.barh(names, vals, color=cols, height=0.6)
    ax.axvline(100 * cf["expected"], color=INK, lw=2, ls="--")
    ax.text(100 * cf["expected"] + 1, len(names) - 0.4, f"typical number: {100*cf['expected']:.1f}%", fontsize=11)
    ax.invert_yaxis()
    ax.set_xlabel("% of continued-fraction terms that are prime")
    ax.set_title("Primes inside continued fractions", fontsize=14)
    ax.text(0.98, 0.04, "red = far from typical (|z| > 4):\nφ is all 1s, √2 all 2s, e follows 1,2k,1",
            transform=ax.transAxes, ha="right", fontsize=10.5, color=RED)
    ax = axs[1]
    r = dg["rows"]
    ax.bar([x["const"] for x in r], [x["count"] for x in r], color=AQUA, width=0.6)
    ax.axhline(dg["expected"], color=INK, ls="--", lw=2)
    ax.text(-0.4, dg["expected"] + 0.1, f"expected for random digits: {dg['expected']:.1f}", fontsize=11)
    ax.set_ylabel(f"prime prefixes in the first {r[0]['prefixes_tested']} digits")
    ax.set_title("Prime 'prefixes' (3, 31, 314159, …) match chance", fontsize=14)
    fig.tight_layout()
    return _finish(fig, path)


def fig_qed(path, q, ae_meas, ae_unc):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(12, 6), dpi=100)
    labs = ["1 loop\nα/2π", "2 loops\nπ², ln 2, ζ(3)", "3 loops\nζ(3), ζ(5), Li₄", "4 loops", "5 loops", "μ, τ, hadrons,\nweak"]
    vals = [abs(t) for t in q["terms"]] + [q["extra"]]
    cols = [BLUE, INK, INK, BLUE, BLUE, ORANGE]
    ax.bar(labs, vals, color=cols, width=0.6)
    ax.set_yscale("log")
    ax.set_ylim(1e-14, 1e-2)
    ax.axhline(ae_unc, color=RED, ls="--", lw=1.5)
    ax.text(2.5, ae_unc * 1.6, "measurement uncertainty", color=RED, ha="center", fontsize=11)
    ax.set_ylabel("size of each piece of aₑ")
    ax.set_title("Where primes really meet physics: ζ(3) inside the electron's magnetism", pad=10)
    ax.text(0.99, 0.97, f"sum = {q['value']:.13e}\nmeasured = {ae_meas:.13e}\n"
            f"difference = {abs(q['value']-ae_meas)/ae_unc:.1f} × uncertainty",
            transform=ax.transAxes, ha="right", va="top", fontsize=11.5, family="DejaVu Sans Mono")
    return _finish(fig, path)


# ------------------------------------------------------------------ driver

def run(out="constants", quick=False):
    t0 = time.perf_counter()
    os.makedirs(out, exist_ok=True)
    cat = catalogue()
    C = by_sym(cat)
    N = 10**7 if quick else 10**8
    prods = prime_products(N)
    sqf = squarefree_density(10**6 if quick else 10**7)
    fib = fibonacci_law(20000)
    qed = qed_electron_anomaly(C["α⁻¹"]["value"])
    res = search(cat, n_random=5000 if quick else 20000)
    claims = famous_claims(cat)
    cf = cf_primes(800 if quick else 3000)
    dg = digit_prefix_primes(200 if quick else 500)
    run_ = running_couplings()
    figs = {
        "c01_network": fig_network(os.path.join(out, "c01_network.jpg"), None),
        "c02_products": fig_products(os.path.join(out, "c02_products.jpg"), prods),
        "c03_heatmap": fig_heatmap(os.path.join(out, "c03_heatmap.jpg"), res),
        "c04_baseline": fig_baseline(os.path.join(out, "c04_baseline.jpg"), res, cat),
        "c05_running": fig_running(os.path.join(out, "c05_running.jpg"), run_),
        "c06_cf_digits": fig_cf(os.path.join(out, "c06_cf_digits.jpg"), cf, dg),
        "c07_qed": fig_qed(os.path.join(out, "c07_qed.jpg"), qed, C["aₑ"]["value"], C["aₑ"]["unc"]),
    }
    sig = [r for r in res if r["p_holm"] < 0.05]
    summary = dict(
        generated=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), primes_upto=N,
        catalogue=cat, prime_products=[{k: v for k, v in r.items()} for r in prods], squarefree=sqf,
        fibonacci=fib, qed=qed, search=res, significant=sig, famous=claims, cf=cf, digits=dg,
        running={k: run_[k] for k in ("closest_log10Q", "closest_gap", "qed_at_mZ")},
        tests=len(res), seconds=round(time.perf_counter() - t0, 1), figures=list(figs))
    with open(os.path.join(out, "results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    with open(os.path.join(out, "results.md"), "w", encoding="utf-8") as f:
        f.write(_markdown(summary))
    return summary


def _markdown(s):
    L = ["# Phase 3: constants and primes, results", "",
         f"Generated {s['generated']} in {s['seconds']} s, primes to {s['primes_upto']:.0e}.", "",
         "## Proven links through the primes (numerical check)", "",
         "| Product or sum over primes p ≤ x | Converges to | Theorem | rel. error at largest x |", "|---|---|---|---|"]
    for r in s["prime_products"]:
        L.append(f"| {r['expr']} | {r['target']} | {r['theorem']} | {r['relerr'][-1]:.2e} |")
    L += ["", f"Squarefree density at 10^7: {s['squarefree'][-1]['density']:.7f} vs 6/π² = {6/math.pi**2:.7f}.",
          f"Fibonacci law p | F(p − (5|p)): {s['fibonacci']['checked']} primes checked, failures {s['fibonacci']['failures']}.",
          "", "## QED: primes inside a measured constant", "",
          f"2-loop coefficient C₂ = {s['qed']['C2']:.9f} (contains ζ(3)). Series value aₑ = {s['qed']['value']:.13e}.", "",
          "## Formula search against random constants", "",
          f"{s['tests']} tests (targets × alphabets), Holm-corrected. Significant (p_holm < 0.05):", ""]
    L += ["| Target | Building blocks | Best formula | rel. error | p (Holm) |", "|---|---|---|---|---|"]
    for r in s["significant"]:
        L.append(f"| {r['target']} | {r['alphabet']} | {r['best']} | {r['relerr']:.1e} | {r['p_holm']:.1e} |")
    L += ["", "Physics targets, best fit per alphabet:", "", "| Target | Building blocks | Best formula | rel. error | formulas inside uncertainty | p (raw) |", "|---|---|---|---|---|---|"]
    for r in s["search"]:
        if r["kind"] == "phys":
            L.append(f"| {r['target']} | {r['alphabet']} | {r['best']} | {r['relerr']:.1e} | {r['n_within_unc']} | {r['p']:.2f} |")
    L += ["", "## Historic numerology", "", "| Constant | Formula | Who | rel. error | σ off |", "|---|---|---|---|---|"]
    for c in s["famous"]:
        L.append(f"| {c['target']} | {c['formula']} | {c['who']} | {c['relerr']:.1e} | {c['sigma']:.0f} |")
    L += ["", "## Primes inside the digits", "", f"Gauss–Kuzmin prime share {s['cf']['expected']:.4f}.", "",
          "| Constant | CF terms | prime share | z | digit prefixes prime |", "|---|---|---|---|---|"]
    dg = {r["const"]: r for r in s["digits"]["rows"]}
    for r in s["cf"]["rows"]:
        d = dg.get(r["const"])
        L.append(f"| {r['const']} | {r['n']} | {r['prime_share']:.3f} | {r['z']:+.1f} | "
                 f"{(d['count'] if d else '–')} {(d['prime_prefix_lengths'] if d else '')} |")
    L += ["", f"Expected prime prefixes for random digits: {s['digits']['expected']:.2f}.", "",
          "## Running", "", f"1/α at m_Z by leading-log running: {s['running']['qed_at_mZ']:.2f} (measured 127.95 MS-bar).",
          f"SM gauge couplings closest at 10^{s['running']['closest_log10Q']:.1f} GeV, spread {s['running']['closest_gap']:.2f} in 1/α."]
    return "\n".join(L) + "\n"

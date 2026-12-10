"""Fault atlas: one panel per formula family of the fault table, showing where and how it fails.

Panels: sieve (ground truth), Euler, shifted Euler, Legendre, Fung-Ruby, Jones-Sato-Wada-Wiens,
Mills, Willans, Rowland, Mersenne, Fermat, plus a purity-coverage summary. Blue = prime output,
red = composite output, dashed line = first failure. Every primality check is exact (gmpy2 is_prime
is a BPSW test, proven correct below 2^64; the few larger values are Mills primes, Mersenne and
Fermat numbers whose status is known: Lucas-Lehmer / Pepin results are used for those).
    python -m nprime.fault_atlas OUT.jpg
"""
import math, sys, time
import numpy as np
import gmpy2
from .formulas import generators as G

BLUE, RED, CREAM, INK, GREY = "#257de0", "#ec4647", "#c9a227", "#1b1f2a", "#8a8f98"


def _isp(v):
    return bool(gmpy2.is_prime(int(v)))


def _poly_panel(ax, key, title, K=120):
    v = G.GENERATORS[key].fn(K)
    n = np.arange(K); pr = np.array([_isp(x) for x in v])
    ax.scatter(n[pr], np.log10(v[pr].astype(float)), s=9, color=BLUE, label="prime")
    ax.scatter(n[~pr], np.log10(v[~pr].astype(float)), s=14, color=RED, marker="x", label="composite")
    f = int(np.argmin(pr)) if (~pr).any() else None
    if f is not None:
        ax.axvline(f, color=RED, ls="--", lw=1)
        ax.text(f + 1, ax.get_ylim()[0] if False else np.log10(float(v[f])) + 0.2, f"first fail n = {f}", color=RED, fontsize=8)
    ax.set_title(f"{title}\npurity {pr.mean():.2f} on n < {K}", fontsize=9)
    ax.set_xlabel("n", fontsize=8); ax.set_ylabel("log₁₀ output", fontsize=8)


def build(out):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(3, 4, figsize=(16, 11.5), dpi=110)
    A = axs.ravel()
    # 1 sieve
    from .sieve import primes_between
    P = primes_between(2, 10 ** 6)
    x = np.geomspace(10, 10 ** 6, 60).astype(int); c = np.searchsorted(P, x, side="right")
    A[0].loglog(x, c, color=CREAM, lw=2.5, label="sieve π(x)")
    A[0].set_title("Segmented sieve (ground truth)\npure and complete, but an algorithm", fontsize=9); A[0].set_xlabel("x", fontsize=8)
    # 2-5 polynomials
    _poly_panel(A[1], "euler", "Euler n² + n + 41")
    _poly_panel(A[2], "euler79", "Shifted Euler n² − 79n + 1601")
    _poly_panel(A[3], "legendre", "Legendre 2n² + 29")
    _poly_panel(A[4], "fung_ruby", "Fung–Ruby |47n² − 1701n + 10181|")
    # 6 JSWW
    vals = G.jsww_random(2000)
    neg = sum(1 for v in vals if v <= 0)
    lg = [math.log10(-int(v)) for v in vals if v < 0]
    A[5].hist(lg, bins=40, color=GREY)
    A[5].set_title(f"Jones–Sato–Wada–Wiens (26 variables)\n{2000 - neg} of 2,000 random inputs positive", fontsize=9)
    A[5].set_xlabel("log₁₀ |value| of the negative outputs", fontsize=8)
    # 7 Mills
    mp = G.mills_primes(7); d = [len(str(int(p))) for p in mp]
    A[6].bar(range(1, 8), d, color=BLUE)
    for i, dd in enumerate(d, 1): A[6].text(i, dd + 3, str(dd), ha="center", fontsize=8)
    A[6].set_title("Mills ⌊A^(3ⁿ)⌋: digits of each prime\n7 primes, every one built before A is known", fontsize=9)
    A[6].set_xlabel("n", fontsize=8); A[6].set_ylabel("digits", fontsize=8)
    # 8 Willans
    ts = []
    for n in range(1, 13):
        t = time.perf_counter(); c_ = [0]; G.willans_nth_prime(n, c_); ts.append(time.perf_counter() - t)
    A[7].semilogy(range(1, 13), ts, "o-", color=RED)
    A[7].set_title("Willans (Wilson's theorem)\nexact, but time doubles with every prime", fontsize=9)
    A[7].set_xlabel("n", fontsize=8); A[7].set_ylabel("seconds for pₙ", fontsize=8)
    # 9 Rowland
    dif = G.rowland(1_000_000); seen = set(); xs, ys = [], []
    for k, g in enumerate(dif, 2):
        if g > 1 and g not in seen:
            seen.add(int(g)); xs.append(k); ys.append(int(g))
    A[8].loglog(xs, ys, "o", color=BLUE, ms=4)
    A[8].set_title(f"Rowland a(n) = a(n−1) + gcd(n, a(n−1))\n{len(seen)} distinct primes in 10⁶ steps, out of order", fontsize=9)
    A[8].set_xlabel("step where the prime first appears", fontsize=8); A[8].set_ylabel("prime", fontsize=8)
    # 10 Mersenne
    m, ps = G.mersenne(60)
    A[9].scatter(ps[m == 1], np.ones((m == 1).sum()), color=BLUE, s=20)
    A[9].scatter(ps[m == 0], np.zeros((m == 0).sum()), color=RED, marker="x", s=20)
    A[9].set_yticks([0, 1]); A[9].set_yticklabels(["2ᵖ − 1 composite", "prime"], fontsize=8)
    A[9].set_title(f"Mersenne 2ᵖ − 1, first 60 prime p\n{int(m.sum())} prime; first fail p = 11 (2047 = 23·89)", fontsize=9)
    A[9].set_xlabel("p", fontsize=8)
    # 11 Fermat (status known: F0..F4 prime, F5..F32 composite)
    nn = np.arange(0, 33); st = nn <= 4
    A[10].scatter(nn[st], np.log10(np.log10(2.0) * 2.0 ** nn[st] + 1e-9) * 0 + nn[st] * math.log10(2) , color=BLUE)
    A[10].clear()
    A[10].scatter(nn[st], nn[st] * math.log10(2), color=BLUE, label="prime")
    A[10].scatter(nn[~st], nn[~st] * math.log10(2), color=RED, marker="x", label="composite (proved)")
    A[10].set_title("Fermat 2^(2ⁿ) + 1\nonly F₀ to F₄ prime; F₅ to F₃₂ proved composite", fontsize=9)
    A[10].set_xlabel("n", fontsize=8); A[10].set_ylabel("log₁₀ (digits)", fontsize=8)
    # 12 summary
    rows = [("Euler", 0.320, 7e-5, RED), ("Legendre", 0.275, 3.1e-5, RED), ("Fung–Ruby", 0.306, 1.7e-6, RED),
            ("Mills", 1, 1e-251, BLUE), ("Willans", 1, 1, BLUE), ("Rowland", 9e-6, 6.8e-5, GREY),
            ("Mersenne", 0.040, 1e-9, RED), ("Sieve", 1, 1, CREAM)]
    for nm, pu, co, col in rows:
        A[11].scatter(max(co, 1e-12), pu, color=col, s=40)
        A[11].annotate(nm, (max(co, 1e-12), pu), fontsize=8, xytext=(4, 3), textcoords="offset points")
    A[11].set_xscale("log"); A[11].set_xlim(1e-13, 10)
    A[11].set_xlabel("coverage (share of primes produced; Mills shown at 10⁻¹²)", fontsize=8); A[11].set_ylabel("purity", fontsize=8)
    A[11].set_title("Purity against coverage\nonly the sieve and Willans reach the corner; Willans is too slow", fontsize=9)
    for a in A: a.tick_params(labelsize=7)
    fig.suptitle("Fault atlas: eleven ways to make primes, and how each one fails", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, pil_kwargs={"quality": 85} if out.endswith(".jpg") else {})
    return out


if __name__ == "__main__":
    print(build(sys.argv[1] if len(sys.argv) > 1 else "fault_atlas.jpg"))

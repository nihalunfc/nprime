"""Spot checks at large n with an own Miller-Rabin test (40 random bases + bases 2..37) cross-checked
by sympy.isprime.  Does not import nprime.
(a) 300 random n in [10^9, 10^16]: delta+(n), delta-(n); Legendre and Oppermann hold; residue
    exclusions (q = n^2 + delta+ is not divisible by any p <= 1000); delta- not a square.
(b) the worst n of each block in Table T4 and the D1 extremes: recompute delta+ (resp. delta-).
(c) share of delta+ = 1 mod 3 and mean u on n in [10^9, 10^9 + 2*10^5) (first fifth of block D2 at 1e9)."""
import random, math, json, sympy
random.seed(20261208)
SB = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37]
SMALLP = [p for p in range(3, 1000) if all(p % d for d in range(2, int(p**.5) + 1))]
def mr(n, extra=8):
    if n < 2: return False
    for p in SMALLP + [2]:
        if n % p == 0: return n == p
    d, s = n - 1, 0
    while d % 2 == 0: d //= 2; s += 1
    for a in SB + [random.randrange(2, n - 1) for _ in range(extra)]:
        x = pow(a, d, n)
        if x in (1, n - 1): continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1: break
        else: return False
    return True
def nxt(n):
    s = n * n; j = 1 if n % 2 == 0 else 2
    while not mr(s + j, 0): j += 2
    assert mr(s + j, 40) and sympy.isprime(s + j)
    return j
def prv(n):
    s = n * n; i = 1 if n % 2 == 0 else 2
    while not mr(s - i, 0): i += 2
    assert mr(s - i, 40) and sympy.isprime(s - i)
    return i
bad = 0; worst = 0
for t in range(300):
    e = random.uniform(9, 16); n = int(10 ** e)
    j, i = nxt(n), prv(n)
    ok = j < n and i < n and j < 2 * n + 1 and math.isqrt(i) ** 2 != i
    ok &= all((n * n + j) % p for p in SMALLP + [2])
    bad += not ok; worst = max(worst, j / (2 * math.log(n)) ** 2)
print("(a) 300 random n in [1e9,1e16]: violations", bad, "; largest w among them", round(worst, 3))
A = json.load(open("/home/claude/nprime/docs/paper/legendre/analysis.json"))["T4"]
for t in A[6:]:
    j = nxt(t["obs_n"]); print(f"(b) n={t['obs_n']}: delta+ own {j}, table {t['obs_dp']}, {'MATCH' if j == t['obs_dp'] else 'DIFFER'}")
R = json.load(open("/home/claude/nprime/docs/results/L1_legendre.json"))["D1"]
print("(b) D1 max delta+", R["max_dp"], "own", nxt(R["max_dp"][0]), "; D1 max delta-", R["max_dm"], "own", prv(R["max_dm"][0]),
      "; D1 max w", R["max_w"][:2], "own", nxt(R["max_w"][0]))
c1 = 0; su = 0; N = 200000
for n in range(10**9, 10**9 + N):
    j = nxt(n) if False else None
    s = n * n; j = 1 if n % 2 == 0 else 2
    while not mr(s + j, 0): j += 2
    c1 += j % 3 == 1; su += j / (2 * math.log(n))
print(f"(c) n in [1e9, 1e9+2e5): share delta+=1 mod 3 {c1/N:.4f}, mean u {su/N:.4f}")

"""Independent Bateman-Horn constants C(k) = prod_{p odd, p !| k} (1 - (-k|p)/(p-1)) for n^2 + k,
and prime counts #{n <= N : n^2 + k prime} by an own polynomial sieve.  Does not import nprime.
(a) C(k) via L(1,chi_D) from Dirichlet's finite sum L(1,chi_D) = -pi |D|^{-3/2} sum_{a<|D|} a chi_D(a)
    (no class-number enumeration) times an absolutely convergent Euler product to 10^7;
(b) C(k) by the plain Euler product (Legendre symbol by Euler's criterion) to P = 2*10^8,
    smoothed by averaging the partial products over p in [P/2, P];
(c) counts for every k <= 100 at N = 10^6 and for selected k at N = 10^8, compared with
    C(k) sum_{n<=N} 1/log(n^2+k) and with the committed counts in docs/results/L1_legendre.json.
Usage: python bh_constants.py [k1,k2,...  for the N=1e8 counts]"""
import sys, math, json, time
import numpy as np

t0 = time.time()
def sieve(m):
    s = np.ones(m // 2 + 1, bool); s[0] = False   # s[i] -> 2i+1
    for i in range(1, (int(m ** 0.5) - 1) // 2 + 1):
        if s[i]:
            p = 2 * i + 1; s[(p * p) // 2::p] = False
    P = 2 * np.flatnonzero(s) + 1
    return np.concatenate([[2], P[P <= m]]).astype(np.int64)

def kronecker(D, n):   # (D/n) Kronecker symbol, n > 0
    if n == 1: return 1
    if n == 0: return 0   # index 0 of the periodic table (|D| > 1)
    r = 1
    while n % 2 == 0:
        n //= 2
        if D % 2 == 0: return 0
        r *= 1 if D % 8 in (1, 7) else -1
    # Jacobi (D/n) for odd n
    a = D % n; j = 1
    while a:
        while a % 2 == 0:
            a //= 2
            if n % 8 in (3, 5): j = -j
        a, n = n, a
        if a % 4 == 3 and n % 4 == 3: j = -j
        a %= n
    return r * j if n == 1 else 0

def fund_disc(k):
    m = k; f = 2
    while f * f <= m:
        while m % (f * f) == 0: m //= f * f
        f += 1
    return -m if (-m) % 4 == 1 else -4 * m

PRIMES = sieve(2 * 10 ** 8)
P7 = PRIMES[PRIMES <= 10 ** 7]

def C_via_L(k):
    D = fund_disc(k); aD = -D
    L1 = -math.pi / aD ** 1.5 * sum(a * kronecker(D, a) for a in range(1, aD))
    chi_tab = np.array([kronecker(D, a) for a in range(aD)], np.float64)
    bad = [p for p in range(2, 2 * k + 1) if (2 * k) % p == 0 and all(p % q for q in range(2, p))]
    corr_bad = 1.0
    for p in bad: corr_bad *= 1 - kronecker(D, p) / p
    p = P7[(2 * k) % P7 != 0].astype(np.float64)
    c = chi_tab[(P7[(2 * k) % P7 != 0] % aD)]
    prod_abs = np.exp(np.sum(np.log1p(-c / (p - 1)) - np.log1p(-c / p)))
    return prod_abs / (L1 * corr_bad), D, L1

def C_plain(k):
    D = fund_disc(k); aD = -D
    chi_tab = np.array([kronecker(D, a) for a in range(aD)], np.float64)
    sel = PRIMES[(PRIMES > 2) & (k % PRIMES != 0)]
    c = chi_tab[sel % aD]
    lg = np.cumsum(np.log1p(-c / (sel - 1.0)))
    half = sel >= PRIMES[-1] // 2
    return float(np.exp(lg[-1])), float(np.exp(lg[half].mean()))

def count_poly(N, k, primes):
    """#{1 <= n <= N : n^2 + k prime}; sieve by roots of x^2 = -k mod p, p <= sqrt(N^2 + k)."""
    ok = np.ones(N + 1, bool); ok[0] = False
    lim = math.isqrt(N * N + k)
    for p in primes:
        p = int(p)
        if p > lim: break
        a = (-k) % p
        if p == 2:
            roots = [a % 2]
        elif a == 0:
            roots = [0]
        else:
            if pow(a, (p - 1) // 2, p) != 1: continue
            r = sqrt_mod(a, p); roots = [r, p - r] if r else [0]
        for r in set(roots):
            st = r if r > 0 else p
            # n = st, st+p, ...; skip n where n^2 + k == p (the prime itself)
            ok[st::p] = False
            m = math.isqrt(max(p - k, 0))
            if m >= 1 and m * m + k == p and m % p == r % p: ok[m] = True
    # n^2+k==1 impossible for k>=1; done
    return int(ok.sum())

def sqrt_mod(a, p):   # Tonelli-Shanks
    if p % 4 == 3: return pow(a, (p + 1) // 4, p)
    q, s = p - 1, 0
    while q % 2 == 0: q //= 2; s += 1
    z = 2
    while pow(z, (p - 1) // 2, p) != p - 1: z += 1
    m, c, t, r = s, pow(z, q, p), pow(a, q, p), pow(a, (q + 1) // 2, p)
    while t != 1:
        i, t2 = 0, t
        while t2 != 1: t2 = t2 * t2 % p; i += 1
        b = pow(c, 1 << (m - i - 1), p)
        m, c, t, r = i, b * b % p, t * b * b % p, r * b % p
    return r

def suminvlog(N, k):
    n = np.arange(1, N + 1, dtype=np.float64)
    return float(np.sum(1.0 / np.log(n * n + k)))

R = json.load(open("/home/claude/nprime/docs/results/L1_legendre.json"))
rows = {r["k"]: r for r in R["D3"]}
print("k  C_study            C_viaL             C_plain(2e8)  C_plain_smoothed  |diff viaL|")
maxd = 0; maxd_plain = 0
Cmine = {}
for k in range(1, 101):
    C1, D, L1 = C_via_L(k)
    Cmine[k] = C1
    d = abs(C1 - rows[k]["C"]); maxd = max(maxd, d)
    if k <= 12 or k in (58, 89):
        cp, cs = C_plain(k); maxd_plain = max(maxd_plain, abs(cs - C1))
        print(f"{k:3d} {rows[k]['C']:.12f} {C1:.12f} {cp:.7f} {cs:.7f} {d:.1e}")
print("max |C_viaL - C_study| over k<=100:", f"{maxd:.2e}", "; max |smoothed plain - viaL| (k shown):", f"{maxd_plain:.1e}")
print("C(1) =", f"{Cmine[1]:.11f}", "(Hardy-Littlewood/Shanks 1.3728134628...)")
print("min C", min((v, k) for k, v in Cmine.items()), "max C", max((v, k) for k, v in Cmine.items()))
# counts at N = 1e6
N = 10 ** 6
rel = []; zs = []
for k in range(1, 101):
    obs = count_poly(N, k, PRIMES); pred = Cmine[k] * suminvlog(N, k)
    rel.append(obs / pred - 1); zs.append((obs - pred) / math.sqrt(pred))
rel = np.array(rel); zs = np.array(zs)
print(f"N=1e6, k<=100: rms rel {100*np.sqrt(np.mean(rel**2)):.3f}%  rms z {np.sqrt(np.mean(zs**2)):.2f}  max|z| {np.max(np.abs(zs)):.2f}  (Poisson expectation of rms rel ~ {100*np.sqrt(np.mean([1/(Cmine[k]*suminvlog(N,k)) for k in range(1,101)])):.3f}%)")
# selected k at N = 1e8, exact comparison with the study's counts
ks = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else [1, 2]
for k in ks:
    obs = count_poly(10 ** 8, k, PRIMES)
    pred = Cmine[k] * (suminvlog(10 ** 6, k) + sum(float(np.sum(0.5 / np.log(np.arange(a, min(a + 10**7, 10**8 + 1), dtype=np.float64)))) for a in range(10**6 + 1, 10**8 + 1, 10**7)))
    print(f"N=1e8 k={k}: own count {obs}, study {rows[k]['obs']}, {'MATCH' if obs == rows[k]['obs'] else 'DIFFER'}; pred {pred:.1f} (study {rows[k]['pred']:.1f}), z {(obs-pred)/math.sqrt(pred):.2f} (study {rows[k]['z']:.2f})")
print("seconds", round(time.time() - t0))

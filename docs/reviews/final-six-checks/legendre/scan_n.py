"""delta+(n), delta-(n) for every 2 <= n <= N (default 10^7) by direct search with gmpy2.is_prime
(BPSW; exact below 2^64).  Own loop, does not import nprime.  Reports Legendre/Oppermann failures,
max delta+, max delta-, max w = delta+/log^2(n^2) per decade, mean u, share delta+ = 1 mod 3.
Usage: python scan_n.py [N]"""
import sys, math, time
import gmpy2
N = int(float(sys.argv[1])) if len(sys.argv) > 1 else 10**7
isp = gmpy2.is_prime
t0 = time.time()
failL = failOr = failOl = 0
maxdp = (0, 0); maxdm = (0, 0); dec = {}
su = 0.0; one3 = 0; cnt = 0
for n in range(2, N + 1):
    s = n * n
    j = 1 if n % 2 == 0 else 2
    while not isp(s + j): j += 2
    i = 1 if n % 2 == 0 else 2
    while not isp(s - i): i += 2
    if n == 2: i = 1  # 4 - 3
    if j >= 2 * n + 1: failL += 1
    if j >= n: failOr += 1
    if i >= n: failOl += 1
    if j > maxdp[1]: maxdp = (n, j)
    if i > maxdm[1]: maxdm = (n, i)
    L = 2 * math.log(n); w = j / (L * L)
    e = len(str(n))
    if w > dec.get(e, (0, 0, 0))[2]: dec[e] = (n, j, w)
    su += j / L; one3 += (j % 3 == 1); cnt += 1
print("N", N, "fail L", failL, "fail O right", failOr, "fail O left", failOl)
print("max delta+", maxdp, "max delta-", maxdm)
for e in sorted(dec): print(f"  n with {e} digits: max w {dec[e][2]:.4f} at n {dec[e][0]} delta+ {dec[e][1]}")
print("overall max w", max(dec.values(), key=lambda t: t[2]))
print("mean u", round(su / cnt, 4), "share delta+=1 mod 3", round(one3 / cnt, 4), "seconds", round(time.time() - t0))

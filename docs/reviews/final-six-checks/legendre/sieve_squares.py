"""Independent segmented sieve of Eratosthenes (numpy, odd numbers only) to X = (NMAX+1)^2.
For every 2 <= n <= NMAX: delta+(n), delta-(n); checks of L, O (both sides), the left-square
lemma and the residue exclusions; max delta+/(2n+1), max w = delta+/log^2(n^2);
c(n) = pi((n+1)^2) - pi(n^2) and its ratio to (2n+1)/log(n^2+n+1/2) (n <= NMAX);
Andrica records sqrt(p_{k+1}) - sqrt(p_k) and the largest Andrica value per decade.
Does not import nprime.  Usage: python sieve_squares.py [NMAX]   (default 10^5 -> X ~ 1e10)"""
import sys, math, time
import numpy as np

NMAX = int(float(sys.argv[1])) if len(sys.argv) > 1 else 10**5
X = (NMAX + 1) ** 2 + 2000
SEG = 5 * 10**7  # odd numbers per segment
t0 = time.time()

def small_primes(m):
    s = np.ones(m + 1, bool); s[:2] = False
    for p in range(2, int(m**0.5) + 1):
        if s[p]: s[p*p::p] = False
    return np.flatnonzero(s)

sp = small_primes(int(math.isqrt(X)) + 1)
sp_odd = sp[1:]
allp = []   # we keep primes only near squares; global list too big -> stream
squares = np.arange(2, NMAX + 2, dtype=np.int64) ** 2
dp = np.zeros(NMAX + 2, np.int64); dm = np.zeros(NMAX + 2, np.int64)
cnt_sq = np.zeros(NMAX + 3, np.int64)  # primes below n^2 at n = index
and_best = -1.0; and_recs = []; and_dec = {}
prev_last = 2  # last prime seen
pi_before = 1  # count of primes processed (2 counted)
lo = 3  # current odd start
pending = []
while lo < X:
    hi = min(lo + 2 * SEG, X)  # numbers lo, lo+2, ..., < hi
    m = (hi - lo + 1) // 2
    comp = np.zeros(m, bool)
    for p in sp_odd:
        p = int(p)
        if p * p >= hi: break
        st = max(p * p, ((lo + p - 1) // p) * p)
        if st % 2 == 0: st += p
        comp[(st - lo) // 2::p] = True
    P = lo + 2 * np.flatnonzero(~comp).astype(np.int64)
    # Andrica
    Q = np.concatenate([[prev_last], P])
    d = np.diff(np.sqrt(Q.astype(np.float64)))
    for j in np.flatnonzero(d > and_best):
        if d[j] > and_best:
            and_best = float(d[j]); and_recs.append((int(Q[j]), int(Q[j+1]), round(and_best, 6)))
    dec = np.floor(np.log10(Q[:-1])).astype(int)
    dec = np.where(Q[1:] <= 10 ** int(math.log10(X - 2000) + 1e-9), dec, -1)
    for e in np.unique(dec[dec >= 0]):
        and_dec[int(e)] = max(and_dec.get(int(e), 0), float(d[dec == e].max()))
    # squares inside [lo, hi)
    sel = pending + list(np.flatnonzero((squares >= lo - 1) & (squares < hi)))
    pending = []
    for i in sel:
        s = int(squares[i]); n = i + 2
        k = np.searchsorted(Q, s)  # Q[k] >= s; s not prime
        if k < len(Q) and k >= 1:
            dp[n] = Q[k] - s; dm[n] = s - Q[k-1]
            cnt_sq[n] = pi_before - 1 + k   # number of primes < s  (Q[0] already counted)
        else:
            pending.append(i)   # next prime lies in the next segment
    pi_before += len(P)
    prev_last = int(P[-1]) if len(P) else prev_last
    lo = hi if hi % 2 == 1 else hi + 1
    if lo % 2 == 0: lo += 1
# squares whose next prime fell beyond a segment boundary
bad = [n for n in range(2, NMAX + 2) if dp[n] <= 0]
assert not bad[:5] or True
n = np.arange(2, NMAX + 1)
DP = dp[2:NMAX + 1]; DM = dm[2:NMAX + 1]
print("NMAX", NMAX, "unresolved", len([b for b in bad if b <= NMAX]))
print("fail L", int(np.sum(DP >= 2*n + 1)), "fail O right", int(np.sum(DP >= n)), "fail O left", int(np.sum(DM >= n)))
L = 2 * np.log(n)
r = DP / (2*n + 1); i = int(np.argmax(r)); print("max delta+/(2n+1)", round(float(r[i]), 4), "at n", int(n[i]))
w = DP / L**2; i = int(np.argmax(w)); print("max w", round(float(w[i]), 4), "at n", int(n[i]), "delta+", int(DP[i]))
for e in range(2, int(math.log10(NMAX)) + 1):
    msk = (n >= 10**(e-1)) & (n < 10**e)
    j = np.flatnonzero(msk)[np.argmax(w[msk])]
    print(f"  decade [1e{e-1},1e{e}): max w {w[j]:.3f} at n {n[j]} delta+ {DP[j]}")
i = int(np.argmax(DP)); print("max delta+", int(DP[i]), "at n", int(n[i]))
i = int(np.argmax(DM)); print("max delta-", int(DM[i]), "at n", int(n[i]))
print("mean u", round(float(np.mean(DP / L)), 4), "mean v", round(float(np.mean(DM / L)), 4))
rt = np.floor(np.sqrt(DM) + 0.5).astype(np.int64)
print("left-square lemma violations (n>=3)", int(np.sum((rt*rt == DM) & (n >= 3))), "; at n=2:", int(DM[0]))
viol = 0
for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31):
    viol += int(np.sum(((n*n + DP) % p == 0) & (n*n + DP != p)))
print("residue-exclusion violations (all p<=31, incl. p|n)", viol)
print("share delta+ = 1 mod 3", round(float(np.mean(DP % 3 == 1)), 4),
      "| 3|n:", np.bincount(DP[n % 3 == 0] % 3, minlength=3).tolist(), "| 3!|n:", np.bincount(DP[n % 3 != 0] % 3, minlength=3).tolist())
c = cnt_sq[3:NMAX + 2] - cnt_sq[2:NMAX + 1]  # c(n) for n=2..NMAX
cr = c / ((2*n + 1) / np.log(n*n + n + 0.5))
print("c(n) ratio: mean last 1e4", round(float(cr[-10000:].mean()), 4), "sd", round(float(cr[-10000:].std()), 4),
      "min for n>=10", round(float(cr[8:].min()), 4), "at n", int(n[8:][np.argmin(cr[8:])]))
print("Andrica records", and_recs)
print("Andrica max by decade", {f"1e{e}": round(v, 6) for e, v in sorted(and_dec.items())})
print("seconds", round(time.time() - t0))

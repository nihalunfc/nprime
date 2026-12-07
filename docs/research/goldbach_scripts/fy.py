import json, math, numpy as np, scipy.fft as sf, sys
from nprime.goldbach import singular_factor_window, C2, _odd_chunk
from nprime.sieve import simple_sieve
X = int(float(sys.argv[1])); W = 1 << 20
base = simple_sieve(math.isqrt(X + 2 * W) + 2)
S = singular_factor_window(X // 2, W)
two_n = X + 2.0 * np.arange(W)
res = []
YMAX = float(sys.argv[2]) if len(sys.argv) > 2 else X / 2
for y in np.geomspace(1e3, YMAX, 14):
    y = int(y)
    ky = (y - 1) // 2 + 1                 # odd numbers 1..y -> k < ky
    A = _odd_chunk(0, ky, base)
    # q = 2n - p, with 2n in [X, X+2W), p = 2k+1 <= y  -> q odd in (X - y - 2, X + 2W)
    # index of q: (q-1)/2 = n - 1 - k, n = X/2 + j
    s0 = X // 2 - 1 - (ky - 1)
    Bv = _odd_chunk(s0, W + ky - 1, base)
    nfft = sf.next_fast_len(W + 2 * ky, real=True)
    c = sf.irfft(sf.rfft(A, nfft) * sf.rfft(Bv, nfft), nfft)
    # out[j] = sum_k A[k] B[j + ky - 1 - k] = conv[j + ky - 1]
    G = np.rint(c[ky - 1: ky - 1 + W])
    # expected: C2 * S * 2 * int_3^y dt/(ln t ln(2n - t))  (density of odd primes ~ 2/ln per odd, ordered p<=y)
    t = np.linspace(3, y, 4000); 
    I = np.array([np.trapezoid(1 / (np.log(t) * np.log(m - t)), t) for m in two_n[::4096]])
    I = np.interp(two_n, two_n[::4096], I)
    mu0 = 2 * C2 * S * I / 2 * 2 / 2  # = C2*S*I
    mu0 = C2 * S * I
    idx = np.arange(W); r = G / mu0
    Fs = []
    for b in range(8):
        sl = slice(b * W // 8, (b + 1) * W // 8)
        cc = np.polyfit(idx[sl], r[sl], 1); mu = np.polyval(cc, idx[sl]) * mu0[sl]
        Fs.append(float(np.var((G[sl] - mu) / np.sqrt(mu))))
    res.append({"y": y, "mean_count": float(G.mean()), "mean_ratio": float(r.mean()),
                "F": float(np.mean(Fs)), "F_se": float(np.std(Fs) / math.sqrt(8))})
    print(res[-1], flush=True)
json.dump(res, open(f"gb_fy_{sys.argv[1]}.json", "w"), indent=1)

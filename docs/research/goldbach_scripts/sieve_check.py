import sys, json, math, numpy as np, scipy.fft as sf, time

from nprime.goldbach import singular_factor_window, _odd_chunk
from nprime.sieve import simple_sieve, primes_between

X = int(float(sys.argv[1])); W = 1 << int(sys.argv[2]) if len(sys.argv)>2 else 1<<20
ZS = [int(float(z)) for z in sys.argv[3].split(',')] if len(sys.argv)>3 else [13, 1000]
YS = [int(y) for y in np.geomspace(1e3, float(sys.argv[4]) if len(sys.argv)>4 else 1e7, 9)]
base = simple_sieve(math.isqrt(X + 2*W) + 2)
idx = np.arange(W)

def estim(G, S, nb=8):
    """F with the paper's estimator (per-block linear trend of G/S) and with a single global scale."""
    r = G / S
    Fs = []
    for b in range(nb):
        sl = slice(b*W//nb, (b+1)*W//nb)
        cc = np.polyfit(idx[sl], r[sl], 1); mu = np.polyval(cc, idx[sl]) * S[sl]
        Fs.append(np.var((G[sl]-mu)/np.sqrt(mu)))
    mu = r.mean() * S
    return float(np.mean(Fs)), float(np.mean((G-mu)**2/mu))

def conv(A, B, ky):
    nfft = sf.next_fast_len(W + 2*ky, real=True)
    c = sf.irfft(sf.rfft(A, nfft, workers=-1)*sf.rfft(B, nfft, workers=-1), nfft, workers=-1)
    return c[ky-1: ky-1+W]

ymax = max(YS); kmax = (ymax-1)//2 + 1
s0 = X//2 - 1 - (kmax-1)
Bv_real = _odd_chunk(s0, W + kmax - 1, base)
m = 2.0*(s0 + np.arange(W + kmax - 1)) + 1      # the odd numbers q
S_real = singular_factor_window(X//2, W)
rng = np.random.default_rng(1)
models = {}
n_half = X//2 + idx   # n
for z in ZS:
    ells = primes_between(3, z+1)
    w = 2.0/np.log(m)
    for l in ells:
        w *= l/(l-1.0)
        w[(m % l) == 0] = 0.0
    assert w.max() < 1
    Sz = np.ones(W)
    for l in ells:
        Sz[(n_half % l) == 0] *= (l-1.0)/(l-2.0)
    models[z] = (w, Sz)
out = []
for y in YS:
    ky = (y-1)//2 + 1
    A = _odd_chunk(0, ky, base)          # real primes p <= y (and 1? index 0 = number 1, not prime)
    sh = kmax - ky
    G = np.rint(conv(A, Bv_real[sh:], ky))
    row = {"y": y, "real": estim(G, S_real)}
    for z,(w,Sz) in models.items():
        E = conv(A, w[sh:], ky)
        draw = (rng.random(w.size) < w).astype(np.float64)
        Gz = np.rint(conv(A, draw[sh:], ky))
        row[f"z{z}"] = estim(Gz, Sz)
        # oracle: exact conditional mean
        row[f"z{z}_oracle"] = float(np.mean((Gz-E)**2/E))
    print(json.dumps(row), flush=True); out.append(row)
json.dump(out, open(f"exp1_{sys.argv[1]}.json","w"))

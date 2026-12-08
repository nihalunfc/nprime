import sys, json, math, numpy as np, scipy.fft as sf

from nprime.goldbach import singular_factor_window, _odd_chunk
from nprime.sieve import simple_sieve
from nprime.goldbach_theory import predicted_fano_sieved as F_model
X = int(float(sys.argv[1])); W = 1 << int(sys.argv[2])
YS = [int(float(v)) for v in sys.argv[3].split(',')]
base = simple_sieve(math.isqrt(X + 2*W) + 2)
S = singular_factor_window(X//2, W)
kmax = (max(YS)-1)//2 + 1; s0 = X//2 - 1 - (kmax-1)
Bv = _odd_chunk(s0, W + kmax - 1, base)
for y in YS:
    ky = (y-1)//2 + 1; sh = kmax - ky
    A = _odd_chunk(0, ky, base)
    nfft = sf.next_fast_len(W + 2*ky, real=True)
    G = np.rint(sf.irfft(sf.rfft(A, nfft, workers=-1)*sf.rfft(Bv[sh:], nfft, workers=-1), nfft, workers=-1)[ky-1:ky-1+W])
    r = G/S; res = {}
    for NB in (1, 2, 4, 16, 64):
        Fg=[]
        for b in range(NB):
            sl = slice(b*W//NB, (b+1)*W//NB); mu = r[sl].mean()*S[sl]; Fg.append(np.mean((G[sl]-mu)**2/mu))
        res[NB] = round(float(np.mean(Fg)), 4)
    print(y, res, 'HL', round(F_model(X, y), 4), flush=True)

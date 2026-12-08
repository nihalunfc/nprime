"""GB1 v1.2: parity-corrected HL prediction vs exact partial Goldbach counts, single global block (no trend removal)."""
import sys, json, math, numpy as np, scipy.fft as sf

from nprime.goldbach import singular_factor_window, _odd_chunk
from nprime.sieve import simple_sieve
from nprime.goldbach_theory import predicted_fano
from nprime.goldbach_theory import predicted_fano_sieved as F_model
W = 1 << 23; NC = 16
YS = [int(y) for y in np.geomspace(1e3, 1e6, 10)]
out = []
for Xs in sys.argv[1].split(','):
    X = int(float(Xs))
    base = simple_sieve(math.isqrt(X + 2*W) + 2)
    S = singular_factor_window(X//2, W)
    kmax = (max(YS)-1)//2 + 1; s0 = X//2 - 1 - (kmax-1)
    Bv = _odd_chunk(s0, W + kmax - 1, base)
    for y in YS:
        ky = (y-1)//2 + 1; sh = kmax - ky
        A = _odd_chunk(0, ky, base)
        nfft = sf.next_fast_len(W + 2*ky, real=True)
        G = np.rint(sf.irfft(sf.rfft(A, nfft, workers=-1)*sf.rfft(Bv[sh:], nfft, workers=-1), nfft, workers=-1)[ky-1:ky-1+W])
        r = G/S; mu = r.mean()*S; z2 = (G-mu)**2/mu
        ch = z2.reshape(NC, -1).mean(1)
        old = predicted_fano(float(X), y, parity=False)
        Aa, Bb, Pp = old['A'], old['B'], old['P']
        row = dict(X=X, y=y, u=math.log(y)/math.log(X), F_meas=float(z2.mean()), se=float(ch.std(ddof=1)/math.sqrt(NC)),
                   F_HL_parity=F_model(X, y), F_HL_v11=old['F_pred'],
                   F_alt_doubleP=1 + (2*Pp - 2*Aa*Bb + Aa*Aa)/Aa)
        # second-order check: replace 1/ln q by 1/ln X (drop the variation of the log)
        print(json.dumps(row), flush=True); out.append(row)
json.dump(out, open("final_"+sys.argv[1].replace(',','_')+".json","w"), indent=1)

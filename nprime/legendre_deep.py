"""Legendre study, route 2: does a deeper sieve remove the M2 mean-offset residual?
Exact expected first-prime offset after n^2 under the square-aware model (sieve to z, survivors
prime with probability prod(1-1/p)^-1 / log n^2), paired with the true offset (gmpy2.next_prime)
on 40,000 random n per block. Output docs/results/L2_legendre_deeper_sieve.json."""
import numpy as np, math, time, sys, json

from nprime.legendre import _sieve_mask, _small_primes
import gmpy2
rng=np.random.default_rng(7); out=[]
for lo in (10**4, 10**6, 10**8):
    ns=np.unique(rng.integers(lo,10*lo,size=40000))
    sq=[int(v)*int(v) for v in ns]
    d=np.array([int(gmpy2.next_prime(s)-s) for s in sq]); L=2*np.log(ns.astype(float))
    row=dict(block=lo, n=len(ns), data_mean=float((d/L).mean()), data_se=float((d/L).std()/math.sqrt(len(ns))))
    J=int(12*L.max()**1)  # mean offset ~L; tail beyond 12L negligible for the mean
    J=max(J,600)
    for z in (100, 1000, 3000):
        t=time.time(); small=_small_primes(z); boost=1.0
        for p in small: boost/=1-1/p
        q=np.minimum(boost/L,1.0); S=np.cumsum(~_sieve_mask(sq,J,small),axis=1)
        # E[d] = sum_{K>=0} P(d>K) = 1 + sum_{K=1..J} (1-q)^{S(n,K)}
        Ed=1+np.exp(S*np.log1p(-q)[:,None]).sum(1)
        m=(Ed/L)
        diff=m-d/L
        row[f"z{z}"]=dict(model_mean=float(m.mean()), paired_diff=float(diff.mean()), paired_se=float(diff.std()/math.sqrt(len(ns))), seconds=round(time.time()-t,1))
        print(lo, z, row[f"z{z}"], row['data_mean'], flush=True)
    out.append(row)
json.dump(out, open('docs/results/L2_legendre_deeper_sieve.json','w'), indent=1)

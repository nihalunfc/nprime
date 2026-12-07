"""Clock-sieve decorrelation test for the primes-in-nature paper (Section 4).

Re-runs the drifting clock sieve of nprime.nature.x2_clocks (same model, same seed)
for sigma in {0.03, 0.01, 0.003} up to 10^6 and compares the share of wrong calls in
logarithmic bins with the independence prediction b + rho - 2 b rho. Pure NumPy.
"""
import math, json
import numpy as np

# rows: (bin centre n, error share, born density b, prime density rho, both density, b+rho-2*b*rho, b*ln n)


N=10**6
def clocks_born(N,s,seed=7):
    rng=np.random.default_rng(seed); covered=np.zeros(N+2,bool); born=np.zeros(N+1,bool)
    for n in range(2,N+1):
        if covered[n]: continue
        born[n]=True; k=N//n
        if k<2: continue
        t=n+np.cumsum(n*(1+s*rng.standard_normal(k)))
        t=np.rint(t[t<N+.5]).astype(np.int64); t=t[(t>n)&(t<=N)]; covered[t]=True
    return born
truth=np.ones(N+1,bool); truth[:2]=False
for i in range(2,int(N**.5)+1):
    if truth[i]: truth[i*i::i]=False
res={}
edges=np.unique(np.round(np.logspace(2,6,17)).astype(int))
for s in [0.03,0.01,0.003]:
    born=clocks_born(N,s)
    rows=[]
    for lo,hi in zip(edges[:-1],edges[1:]):
        b=born[lo:hi]; p=truth[lo:hi]
        err=np.mean(b!=p); db=b.mean(); dp=p.mean(); both=np.mean(b&p)
        indep=db+dp-2*db*dp
        rows.append((int(math.sqrt(lo*hi)),float(err),float(db),float(dp),float(both),float(indep), float(db*math.log(math.sqrt(lo*hi)))))
    res[str(s)]=rows
    print(s); [print('%7d err %.3f born %.3f prime %.3f both %.4f indep-pred %.3f born*ln %.2f'%r) for r in rows[-8:]]
json.dump(res,open('plateau.json','w'))

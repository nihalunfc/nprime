"""Collatz follow-up: highway tail exponent (Hill) at N = 1e9, M = 1e7. Usage: python -m nprime.collatz_highway_big 1e9 1e7"""
import sys, json, math, time

import numpy as np
from nprime.collatz import tree_visits
N=int(float(sys.argv[1])); M=int(float(sys.argv[2]))
t=time.time(); S=tree_visits(N,M); print('tree',time.time()-t,flush=True)
m=np.arange(1,M); W=S[1:]*m/N
rows=[]
lo=1000
while lo*10<=M//10*10 and lo<M:
    hi=lo*10
    if hi>M: break
    for r in (1,2):
        sel=(m>=lo)&(m<hi)&(m%3==r)
        w=np.sort(W[sel])[::-1]
        out={}
        for nm,frac in (('hill_1pct',0.01),('hill_02pct',0.002)):
            k=max(10,int(frac*len(w)))
            out[nm]=float(1.0/np.mean(np.log(w[:k]/w[k])))
        rows.append(dict(lo=lo,hi=hi,res=r,mean=float(w.mean()),**out))
    lo=hi
json.dump(dict(N=N,M=M,rows=rows),open(f'docs/results/collatz/highway_{sys.argv[1]}_{sys.argv[2]}.json','w'),indent=1)
for x in rows: print(x)

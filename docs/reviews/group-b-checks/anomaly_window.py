import gmpy2, numpy as np, time
from nprime.anomaly import window_counts
H=10**18; W=2*10**7
t=time.time(); r=window_counts(H,W,blk=10**7); print('their keys',list(r.keys())[:8], time.time()-t)
# independent
small=[p for p in range(3,2000) if gmpy2.is_prime(p)]
isp=np.ones(W+3,bool)
for p in small:
    s=(-H)%p; isp[s::p]=False
cnt=0; prev=False; pr=[]
for i in range(1,W+3,2):
    if isp[i] and gmpy2.is_prime(H+i): pr.append(i)
pr=np.array(pr); tw=np.sum(np.diff(pr)==2) ; print('independent primes',len(pr[pr<W]),'twins',int(np.sum((np.diff(pr)==2)&(pr[:-1]<W))))
import json; print({k:(v if np.ndim(v)==0 else np.asarray(v).ravel()[:3].tolist()) for k,v in r.items()} if isinstance(r,dict) else r)
P=np.asarray(r['pairs']); print(P.shape, P[:,0].sum())
m=(np.diff(pr)==2)&(pr[:-1]<W)
print('mine by block', int(np.sum(m&(pr[:-1]<10**7))), int(np.sum(m&(pr[:-1]>=10**7))))

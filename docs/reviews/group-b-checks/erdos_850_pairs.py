import numpy as np
N=2*10**6
rad=np.ones(N+3,np.int64)
for p in range(2,N+3):
    if rad[p]==1:
        rad[p::p]*=p
d={}
for x in range(1,N+1):
    d.setdefault((int(rad[x]),int(rad[x+1])),[]).append(x)
pairs=[tuple(v) for v in d.values() if len(v)>1]
print(sorted(pairs))
tri=[v for v in pairs if any(rad[a+2]==rad[b+2] for a in v for b in v if a<b)]
print('triples',tri)

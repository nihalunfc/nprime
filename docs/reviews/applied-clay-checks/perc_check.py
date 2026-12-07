import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
def giant(N,c,rng):
    M=rng.poisson(c*N/2); u=rng.integers(0,N,M); v=rng.integers(0,N,M)
    A=coo_matrix((np.ones(M),(u,v)),shape=(N,N))
    _,lab=connected_components(A,directed=False); return np.bincount(lab).max()/N
rng=np.random.default_rng(3)
Ns=np.unique(np.logspace(2,6.3,24).astype(int))
for eps in (0.2,0.1,0.05,0.03):
    prev=None
    for N in Ns:
        T=max(8,int(4e6/N))
        hi=np.mean([giant(N,1+eps,rng) for _ in range(T)]); lo=np.mean([giant(N,1-eps,rng) for _ in range(T)])
        if hi>=4*lo: print(eps,"N*~",N,flush=True); break
    else: print(eps,"not reached")

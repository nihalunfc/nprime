import numpy as np, sys
def rank_gf2(rows, n):
    # rows: list of python ints (bitmasks)
    piv={}
    r=0
    for v in rows:
        while v:
            h=v.bit_length()-1
            if h in piv: v^=piv[h]
            else: piv[h]=v; r+=1; break
    return r
def sat(N,M,rng):
    vs=np.array([rng.choice(N,3,replace=False) for _ in range(M)])
    b=rng.integers(0,2,M)
    # augmented: sat iff rank(A)==rank([A|b])
    rowsA=[(1<<int(a))|(1<<int(c))|(1<<int(d)) for a,c,d in vs]
    rowsAb=[r|(int(bb)<<N) for r,bb in zip(rowsA,b)]
    return rank_gf2(rowsA,N)==rank_gf2(rowsAb,N+1)
rng=np.random.default_rng(1)
alphas=np.linspace(0.86,0.97,23)
res={}
for N in (250,500,1000,2000,4000):
    T=200 if N<=1000 else 100
    P=[np.mean([sat(N,int(a*N),rng) for _ in range(T)]) for a in alphas]
    P=np.array(P)
    # interpolate crossing
    def cross(level):
        i=np.where(P<level)[0][0]; return alphas[i-1]+(alphas[i]-alphas[i-1])*(P[i-1]-level)/(P[i-1]-P[i])
    W=cross(0.25)-cross(0.75); res[N]=W
    print(N, "a50=%.4f W=%.4f"%(cross(0.5),W), flush=True)
Ns=np.array(list(res)); Ws=np.array(list(res.values()))
print("slope", np.polyfit(np.log(Ns),np.log(Ws),1)[0])

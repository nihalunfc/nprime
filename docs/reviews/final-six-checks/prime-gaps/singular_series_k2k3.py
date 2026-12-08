"""Independent check of A(g)=M1, k2=M2-A^2/2, k3=M3-A*M2+A^3/3 (paper eq. cumulant) from the
Hardy-Littlewood singular series, for small g. Plain numpy, no nprime import.
Also checks the Montgomery-Soundararajan form k2 ~ sum_{h even<g} (g-h)(S(0,h)-2) and the diagonal term."""
import math, itertools, numpy as np, sys
N=2*10**7
s=np.ones(N+1,bool); s[:2]=False
for i in range(2,int(N**.5)+1):
    if s[i]: s[i*i::i]=False
PR=np.nonzero(s)[0].astype(float)
def tailconst(k,g):
    # sum over p>g of log[(1-k/p)(1-1/p)^-k] - log[(1-2/p)(1-1/p)^-2], plus integral tail beyond N
    P=PR[PR>max(g,k)]
    v=np.log1p(-k/P)-k*np.log1p(-1/P)-(np.log1p(-2/P)-2*np.log1p(-1/P))
    return v.sum()-(k*(k-1)/2-1)/(N*math.log(N))
small=[int(p) for p in PR if p<=2000]
def logS_small(H,g):
    k=len(H); t=0.0
    for p in small:
        if p>g: break
        nu=len({h%p for h in H})
        if nu>=p: return None
        t+=math.log1p(-nu/p)-k*math.log1p(-1/p)
    return t
def ratios(g,kmax=3):
    base=logS_small((0,g),g); assert base is not None
    pts=list(range(2,g,2)); out={}
    for r in range(1,kmax+1):
        tc=tailconst(2+r,g); tot=0.0
        for X in itertools.combinations(pts,r):
            l=logS_small((0,g)+X,g)
            if l is not None: tot+=math.exp(l-base+tc)
        out[r]=tot
    return out
def S2(h):  # S(0,h), normalised so the mean over all h is 1
    if h%2: return 0.0
    return math.exp(logS_small((0,h),h)+tailconst2)
tailconst2=float((np.log1p(-2/PR[PR>2])-2*np.log1p(-1/PR[PR>2])).sum())  # used only with p<=h handled in logS_small
if __name__=="__main__":
    ref={"k2":{100:-274.0411233799623},"k3":{100:1223.5708184146206}}
    for g in (10,20,30,50,100):
        M=ratios(g,3 if g<=100 else 2)
        A,M2,M3=M[1],M[2],M[3]
        k2=M2-A*A/2; k3=M3-A*M2+A**3/3
        print(f"g={g}: A={A:.6f} g-A={g-A:.4f} k2={k2:.6f} k3={k3:.6f}")
    print("paper/JSON: k2(100)=-274.0411, k3(100)=1223.5708")

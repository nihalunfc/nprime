"""k2(g) for g=400 exactly (pairs), and the Montgomery-Soundararajan approximation
k2 ~ sum_{h even<g} (g-h)(S(0,h)-2)  [ = sum_{h<=g}(g-h)(S0(h)) + O(g), S0 = S - 1 over all h ]
and the exact decomposition 2 k2 = sum_{a!=b}(r_ab - r_a r_b) - sum_a r_a^2. Independent of nprime."""
import sys, math, itertools, numpy as np
sys.path.insert(0, __file__.rsplit('/',1)[0])
from singular_series_k2k3 import logS_small, tailconst
def exact(g):
    base=logS_small((0,g),g); pts=list(range(2,g,2))
    t3=tailconst(3,g); t4=tailconst(4,g)
    r1={}
    for a in pts:
        l=logS_small((0,g,a),g); r1[a]=0.0 if l is None else math.exp(l-base+t3)
    A=sum(r1.values()); M2=0.0; cov=0.0
    for a,b in itertools.combinations(pts,2):
        l=logS_small((0,g,a,b),g)
        rab=0.0 if l is None else math.exp(l-base+t4)
        M2+=rab; cov+=2*(rab-r1[a]*r1[b])
    diag=sum(v*v for v in r1.values())
    return A, M2-A*A/2, cov, diag
def S2(h):
    t=0.0
    # S(0,h) = 2 C2 prod_{p|h,p>2} (p-1)/(p-2)
    C2=0.6601618158468696; s=2*C2; m=h
    p=3
    while m%2==0: m//=2
    while p*p<=m:
        if m%p==0:
            s*=(p-1)/(p-2)
            while m%p==0: m//=p
        p+=2
    if m>1: s*=(m-1)/(m-2)
    return s
def ms(g): return sum((g-h)*(S2(h)-2) for h in range(2,g,2))
if __name__=="__main__":
    for g in (100,400):
        A,k2,cov,diag=exact(g)
        print(f"g={g}: k2={k2:.4f}  (cov-diag)/2={(cov-diag)/2:.4f}  cov/2={cov/2:.2f} diag/2={diag/2:.2f}  MS sum={ms(g):.2f}  -1/2 g ln g={-0.5*g*math.log(g):.2f}")
    for g in (1000,2400,10**4,10**5):
        print(f"g={g}: MS sum/g={ms(g)/g:.4f}, -1/2 ln g={-0.5*math.log(g):.4f}, diff={ms(g)/g+0.5*math.log(g):.4f}")
    print("JSON: k2(400)=-1444.914, k2(1000)=-4113.140, k2(2400)=-10988.823; paper fit k2/g=-0.49 ln g-0.84")
    for g,v in ((1000,-4113.140019670536),(1550,-6742.00696641556),(2400,-10988.822991594207)):
        print(g, "k2/g", v/g, "fit", -0.49*math.log(g)-0.84, "MS/g", ms(g)/g)

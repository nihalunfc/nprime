"""A(g) for g up to 2400 (single sums) vs the paper's g-A = 1.004 ln g + 2.38, and exact k2 at g=600,1000 vs JSON."""
import sys, math, numpy as np
sys.path.insert(0, __file__.rsplit('/',1)[0])
from singular_series_k2k3 import logS_small, tailconst
from k2_ms_check import exact
def A(g):
    base=logS_small((0,g),g); t3=tailconst(3,g); s=0.0
    for a in range(2,g,2):
        l=logS_small((0,g,a),g)
        if l is not None: s+=math.exp(l-base+t3)
    return s
gs=list(range(200,2401,100)); r=np.array([g-A(g) for g in gs])
c=np.polyfit(np.log(gs),r,1); print("g-A fit on 200..2400 (step 100): slope %.4f intercept %.3f; max resid %.3f"%(c[0],c[1],np.abs(np.polyval(c,np.log(gs))-r).max()))
for g in (600,1000):
    a,k2,_,_=exact(g); print(f"g={g}: k2={k2:.3f}, k2/g={k2/g:.4f}, paper fit -0.49ln g-0.84={-0.49*math.log(g)-0.84:.4f}")
print("JSON k2(1000)=-4113.140")
